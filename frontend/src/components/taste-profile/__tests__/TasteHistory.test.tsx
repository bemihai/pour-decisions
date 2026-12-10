import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import TasteHistory from "@/components/taste-profile/TasteHistory";
import type { ConsumedWineItem } from "@/lib/types";

const queryState = vi.hoisted(() => ({
  result: {
    data: undefined as unknown,
    isLoading: false,
    isError: false,
  },
}));

vi.mock("@tanstack/react-query", () => ({
  useQuery: () => queryState.result,
}));
vi.mock("next/image", () => ({ default: () => null }));

const filterOptions = {
  wine_types: ["Red"],
  countries: ["France"],
  producers: ["Chateau Example"],
  min_vintage: 2018,
  max_vintage: 2018,
};

const consumedWine = {
  wine_id: 1,
  wine_name: "Estate Rouge",
  producer_name: "Chateau Example",
  vintage: 2018,
  wine_type: "Red",
  country: "France",
  region_name: "Bordeaux",
  varietal: "Cabernet Sauvignon",
  consumed_date: "2026-10-12",
  personal_rating: 92,
  tasting_notes: "Structured and balanced.",
} as ConsumedWineItem;

function setQueryResult(items: ConsumedWineItem[] = []): void {
  queryState.result = {
    data: {
      items,
      filter_options: filterOptions,
    },
    isLoading: false,
    isError: false,
  };
}

afterEach(() => {
  cleanup();
  setQueryResult();
});

describe("TasteHistory toolbar", () => {
  it("renders filters and view selection in one toolbar with logical keyboard order", () => {
    setQueryResult();
    const { container } = render(<TasteHistory initialFilterOptions={filterOptions} />);

    const toolbar = container.querySelector<HTMLElement>('[data-layout="history-toolbar"]');
    expect(toolbar).not.toBeNull();
    const controls = Array.from(toolbar!.querySelectorAll<HTMLInputElement | HTMLButtonElement>("input, button"));
    expect(controls[0]).toHaveAccessibleName("Search tasting history");
    expect(controls.slice(-2).map((control) => control.getAttribute("aria-label"))).toEqual([
      "Card view",
      "Timeline view",
    ]);
    expect(screen.getByRole("button", { name: "Card view" })).toHaveAttribute("aria-pressed", "true");
  });

  it("switches between card and timeline views without changing the result", async () => {
    const user = userEvent.setup();
    setQueryResult([consumedWine]);
    render(<TasteHistory initialFilterOptions={filterOptions} />);

    expect(screen.getByText("Estate Rouge")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Timeline view" }));
    expect(screen.getByRole("button", { name: "Timeline view" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText("Estate Rouge")).toBeInTheDocument();
  });

  it("keeps empty, loading, and error states intact", () => {
    setQueryResult();
    const view = render(<TasteHistory initialFilterOptions={filterOptions} />);
    expect(screen.getByText("No tasting history yet")).toBeInTheDocument();

    queryState.result = { data: undefined, isLoading: true, isError: false };
    view.rerender(<TasteHistory initialFilterOptions={filterOptions} />);
    expect(screen.queryByText("No tasting history yet")).not.toBeInTheDocument();

    queryState.result = { data: undefined, isLoading: false, isError: true };
    view.rerender(<TasteHistory initialFilterOptions={filterOptions} />);
    expect(screen.getByText("Failed to load consumed wines. Please try again.")).toBeInTheDocument();
  });
});
