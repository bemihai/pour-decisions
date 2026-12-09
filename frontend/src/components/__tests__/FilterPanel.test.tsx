import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import FilterPanel from "@/components/FilterPanel";

const options = {
  wine_types: ["Red", "White"],
  countries: ["France", "Italy"],
  producers: ["Producer One"],
  locations: [],
  min_vintage: 2000,
  max_vintage: 2020,
};

const sortOptions = [
  { label: "Consumed Date (Recent)", value: "consumed_date_desc" },
  { label: "Rating (High to Low)", value: "rating_desc" },
];

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe("FilterPanel history toolbar", () => {
  it("keeps search first and appends view actions after the filter controls", () => {
    const { container } = render(
      <FilterPanel
        options={options}
        onChange={vi.fn()}
        showLocation={false}
        sortOptions={sortOptions}
        defaultSort="consumed_date_desc"
        variant="history-toolbar"
        toolbarActions={
          <>
            <button type="button" aria-label="Card view" />
            <button type="button" aria-label="Timeline view" />
          </>
        }
      />,
    );

    const toolbar = container.querySelector<HTMLElement>('[data-layout="history-toolbar"]');
    expect(toolbar).not.toBeNull();
    expect(toolbar).toHaveClass("flex-wrap", "items-center");

    const controls = Array.from(toolbar!.querySelectorAll<HTMLInputElement | HTMLButtonElement>("input, button"));
    expect(controls[0]).toHaveAccessibleName("Search tasting history");
    expect(controls.slice(-2).map((control) => control.getAttribute("aria-label"))).toEqual([
      "Card view",
      "Timeline view",
    ]);
    expect(controls.every((control) => control.closest('[data-layout="history-toolbar"]') === toolbar)).toBe(true);
  });

  it("preserves debounced search and clear-all behavior", () => {
    vi.useFakeTimers();
    const onChange = vi.fn();
    render(
      <FilterPanel
        options={options}
        onChange={onChange}
        defaultFilters={{ search: "Bordeaux", sort_by: "consumed_date_desc" }}
        showLocation={false}
        sortOptions={sortOptions}
        defaultSort="consumed_date_desc"
        variant="history-toolbar"
      />,
    );

    act(() => vi.runOnlyPendingTimers());
    onChange.mockClear();

    fireEvent.change(screen.getByRole("searchbox", { name: "Search tasting history" }), {
      target: { value: "Barolo" },
    });
    act(() => vi.advanceTimersByTime(299));
    expect(onChange).not.toHaveBeenCalled();
    act(() => vi.advanceTimersByTime(1));
    expect(onChange).toHaveBeenLastCalledWith({ search: "Barolo", sort_by: "consumed_date_desc" });

    fireEvent.click(screen.getByRole("button", { name: "Clear all" }));
    expect(onChange).toHaveBeenLastCalledWith({ sort_by: "consumed_date_desc" });
    expect(screen.getByRole("searchbox", { name: "Search tasting history" })).toHaveValue("");
  });

  it("keeps select and sort updates immediate", () => {
    const onChange = vi.fn();
    render(
      <FilterPanel
        options={options}
        onChange={onChange}
        showLocation={false}
        sortOptions={sortOptions}
        defaultSort="consumed_date_desc"
        variant="history-toolbar"
      />,
    );

    const selects = screen.getAllByRole("combobox");
    fireEvent.keyDown(selects[0], { key: "ArrowDown" });
    fireEvent.click(screen.getByRole("option", { name: "Red" }));
    expect(onChange).toHaveBeenLastCalledWith({ sort_by: "consumed_date_desc", wine_type: "Red" });

    fireEvent.keyDown(screen.getAllByRole("combobox").at(-1)!, { key: "ArrowDown" });
    fireEvent.click(screen.getByRole("option", { name: "Rating (High to Low)" }));
    expect(onChange).toHaveBeenLastCalledWith({ sort_by: "rating_desc", wine_type: "Red" });
  });
});
