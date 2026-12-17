import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import WineDescriptionGenerator from "@/components/cellar/WineDescriptionGenerator";
import { generateWineDescription } from "@/lib/api";
import type { DescriptionResponse } from "@/lib/types";

const { refresh } = vi.hoisted(() => ({ refresh: vi.fn() }));
vi.mock("next/navigation", () => ({ useRouter: () => ({ refresh }) }));
vi.mock("@/lib/api", () => ({ generateWineDescription: vi.fn() }));
beforeEach(() => vi.clearAllMocks());

const generated: DescriptionResponse = {
  success: true,
  description: "A supported wine description.",
  drink_from_year: null,
  drink_to_year: null,
};

describe("wine detail description controls", () => {
  it("shows a named icon action for cached text without generating on load", () => {
    render(<WineDescriptionGenerator wineId={1079} initialDescription="Previously cached description." />);
    expect(screen.getAllByText("Previously cached description.")).toHaveLength(2);
    expect(screen.getByText("Read full description").closest("details")).not.toHaveAttribute("open");
    const button = screen.getByRole("button", { name: "Regenerate wine description" });
    expect(button).toBeEnabled();
    expect(button).toHaveTextContent("");
    expect(generateWineDescription).not.toHaveBeenCalled();
  });

  it("generates from a missing state and keeps the action for regeneration", async () => {
    vi.mocked(generateWineDescription).mockResolvedValue(generated);
    const view = render(<WineDescriptionGenerator wineId={1079} initialDescription={null} />);
    fireEvent.click(screen.getByRole("button", { name: "Generate wine description" }));
    expect(await screen.findAllByText(generated.description!)).toHaveLength(2);
    expect(screen.getByText("Hide full description").closest("details")).toHaveAttribute("open");
    expect(screen.getByRole("button", { name: "Regenerate wine description" })).toBeEnabled();
    expect(generateWineDescription).toHaveBeenCalledExactlyOnceWith(1079);
    expect(refresh).toHaveBeenCalledOnce();

    view.rerender(<WineDescriptionGenerator wineId={1079} initialDescription={generated.description} />);
    expect(screen.getByText("Hide full description").closest("details")).toHaveAttribute("open");
  });

  it("expands a cached description after successful regeneration", async () => {
    vi.mocked(generateWineDescription).mockResolvedValue(generated);
    render(<WineDescriptionGenerator wineId={1079} initialDescription="Previously cached description." />);
    expect(screen.getByText("Read full description").closest("details")).not.toHaveAttribute("open");

    fireEvent.click(screen.getByRole("button", { name: "Regenerate wine description" }));

    expect(await screen.findAllByText(generated.description!)).toHaveLength(2);
    expect(screen.getByText("Hide full description").closest("details")).toHaveAttribute("open");
  });

  it("disables a pending action and retains previous text on failure and retry", async () => {
    let reject!: (error: Error) => void;
    vi.mocked(generateWineDescription)
      .mockReturnValueOnce(new Promise((_, fail) => { reject = fail; }))
      .mockResolvedValueOnce(generated);
    render(<WineDescriptionGenerator wineId={1079} initialDescription="Previously cached description." />);
    const button = screen.getByRole("button", { name: "Regenerate wine description" });
    fireEvent.click(button);
    fireEvent.click(button);
    expect(screen.getByRole("button", { name: "Generating wine description" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Generating wine description" })).toHaveAttribute("aria-busy", "true");
    expect(generateWineDescription).toHaveBeenCalledTimes(1);
    await act(async () => reject(new Error("unavailable")));
    expect(screen.getByRole("alert")).toHaveTextContent("Please retry");
    expect(screen.getAllByText("Previously cached description.")).toHaveLength(2);
    fireEvent.click(screen.getByRole("button", { name: "Regenerate wine description" }));
    await waitFor(() => expect(screen.getAllByText(generated.description!)).toHaveLength(2));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("keeps cached text with a neutral unavailable message", async () => {
    vi.mocked(generateWineDescription).mockResolvedValue({ ...generated, success: false, description: null, error: "insufficient_context" });
    render(<WineDescriptionGenerator wineId={1079} initialDescription="Previously cached description." />);
    fireEvent.click(screen.getByRole("button", { name: "Regenerate wine description" }));
    expect(await screen.findByRole("status")).toHaveTextContent("Not enough information");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getAllByText("Previously cached description.")).toHaveLength(2);
    expect(refresh).not.toHaveBeenCalled();
  });
});
