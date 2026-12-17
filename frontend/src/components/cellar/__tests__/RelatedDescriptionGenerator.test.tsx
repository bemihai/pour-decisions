import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import ProducerDescriptionGenerator from "@/components/cellar/ProducerDescriptionGenerator";
import RegionDescriptionGenerator from "@/components/cellar/RegionDescriptionGenerator";
import { generateProducerDescription, generateRegionDescription } from "@/lib/api";
import type { DescriptionResponse } from "@/lib/types";

const { refresh } = vi.hoisted(() => ({ refresh: vi.fn() }));
vi.mock("next/navigation", () => ({ useRouter: () => ({ refresh }) }));
vi.mock("@/lib/api", () => ({ generateProducerDescription: vi.fn(), generateRegionDescription: vi.fn() }));
beforeEach(() => vi.clearAllMocks());

const generated: DescriptionResponse = {
  success: true, description: "New shared description.", drink_from_year: null, drink_to_year: null,
};

const cases = [
  {
    name: "producer",
    render: (description: string | null) => <ProducerDescriptionGenerator wineId={14} producerName="Producer" initialDescription={description} />,
    generate: generateProducerDescription,
    id: 14,
  },
  {
    name: "region",
    render: (description: string | null) => <RegionDescriptionGenerator regionId={4} regionName="Puglia" initialDescription={description} />,
    generate: generateRegionDescription,
    id: 4,
  },
];

describe.each(cases)("$name description controls", ({ name, render: renderControl, generate, id }) => {
  it("shows a named icon beside the disclosure and does not generate on open", () => {
    render(renderControl("Stored description."));
    const button = screen.getByRole("button", { name: `Regenerate ${name} description` });
    expect(button).toBeEnabled();
    expect(button).toHaveTextContent("");
    expect(screen.getByText(/About/).closest("details")).not.toHaveAttribute("open");
    fireEvent.click(screen.getByText(/About/));
    expect(screen.getByText("Stored description.")).toBeInTheDocument();
    expect(generate).not.toHaveBeenCalled();
  });

  it("generates missing text, updates it, and offers regeneration", async () => {
    vi.mocked(generate).mockResolvedValue(generated);
    const view = render(renderControl(null));
    fireEvent.click(screen.getByRole("button", { name: `Generate ${name} description` }));
    expect(await screen.findByRole("button", { name: `Regenerate ${name} description` })).toBeEnabled();
    expect(screen.getByText(generated.description!)).toBeInTheDocument();
    expect(screen.getByText(/About/).closest("details")).toHaveAttribute("open");
    expect(generate).toHaveBeenCalledExactlyOnceWith(id);
    expect(refresh).toHaveBeenCalledOnce();

    view.rerender(renderControl(generated.description));
    expect(screen.getByText(/About/).closest("details")).toHaveAttribute("open");
  });

  it("expands cached text after successful regeneration", async () => {
    vi.mocked(generate).mockResolvedValue(generated);
    render(renderControl("Stored description."));
    expect(screen.getByText(/About/).closest("details")).not.toHaveAttribute("open");

    fireEvent.click(screen.getByRole("button", { name: `Regenerate ${name} description` }));

    expect(await screen.findByText(generated.description!)).toBeInTheDocument();
    expect(screen.getByText(/About/).closest("details")).toHaveAttribute("open");
  });

  it("disables while pending and retains cached text after a retryable failure", async () => {
    let reject!: (error: Error) => void;
    vi.mocked(generate).mockReturnValueOnce(new Promise((_, fail) => { reject = fail; })).mockResolvedValueOnce(generated);
    render(renderControl("Stored description."));
    fireEvent.click(screen.getByText(/About/));
    fireEvent.click(screen.getByRole("button", { name: `Regenerate ${name} description` }));
    expect(screen.getByRole("button", { name: `Generating ${name} description` })).toBeDisabled();
    await act(async () => reject(new Error("unavailable")));
    expect(screen.getByRole("alert")).toHaveTextContent("Please retry");
    expect(screen.getByText("Stored description.")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: `Regenerate ${name} description` }));
    await waitFor(() => expect(screen.getByText(generated.description!)).toBeInTheDocument());
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("shows a neutral unavailable state and keeps cached text", async () => {
    vi.mocked(generate).mockResolvedValue({ ...generated, success: false, description: null, error: "insufficient_context" });
    render(renderControl("Stored description."));
    fireEvent.click(screen.getByRole("button", { name: `Regenerate ${name} description` }));
    expect(await screen.findByRole("status")).toHaveTextContent("Not enough information");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByText("Stored description.")).toBeInTheDocument();
    expect(refresh).not.toHaveBeenCalled();
  });
});
