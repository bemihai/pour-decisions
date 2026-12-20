import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import WineDetailPage from "@/app/cellar/[wineId]/page";
import {
  ApiError,
  generateGrapeDescription,
  generateProducerDescription,
  generateRegionDescription,
  generateWineDescription,
  getWine,
} from "@/lib/api";
import type { WineDetailResponse } from "@/lib/types";

const { notFound, refresh } = vi.hoisted(() => ({
  notFound: vi.fn(() => { throw new Error("NEXT_NOT_FOUND"); }),
  refresh: vi.fn(),
}));
vi.mock("next/navigation", () => ({ notFound, useRouter: () => ({ refresh }) }));
vi.mock("@/lib/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/api")>(),
  generateGrapeDescription: vi.fn(),
  generateProducerDescription: vi.fn(),
  generateRegionDescription: vi.fn(),
  generateWineDescription: vi.fn(),
  getWine: vi.fn(),
}));

beforeEach(() => vi.clearAllMocks());

const ownedWine = {
  id: 14,
  source: "cellar_tracker",
  external_id: "fixture-14",
  wine_name: "A Representative Cellar Wine",
  vintage: 2016,
  wine_type: "Red",
  varietal: "Red Blend",
  designation: "Reserve",
  appellation: null,
  vineyard: null,
  bottle_size: "750ml",
  drink_from_year: 2023,
  drink_to_year: 2029,
  drink_index: 100,
  drink_status: "ready",
  drink_window_source: "cellar_tracker",
  description: "A concise wine description.",
  producer_description: "Producer background.",
  grapes: [],
  producer_id: 9,
  producer_name: "Representative Producer",
  region_id: 4,
  region_name: "Representative Region",
  region_description: "Region background.",
  country: "Romania",
  personal_rating: 94,
  community_rating: 91,
  do_like: true,
  is_defective: false,
  tasting_notes: "[2026-08-17] Balanced and ready to drink.",
  last_tasted_date: "2026-08-17",
  vintage_experiences: [
    {
      wine_id: 14,
      vintage: 2016,
      personal_rating: 94,
      do_like: true,
      is_defective: false,
      tasting_notes: "[2026-08-17] Balanced and ready to drink.",
      last_tasted_date: "2026-08-17",
    },
  ],
  q_purchased: 16,
  q_quantity: 12,
  q_consumed: 4,
  bottles: [
    {
      id: 1,
      quantity: 1,
      status: "in_cellar",
      location: "Cellar",
      bin: "1.3",
      purchase_date: "2025-01-02",
      purchase_price: 100,
      valuation_price: 110,
      currency: "RON",
      store_name: "Local retailer",
      consumed_date: null,
      bottle_note: null,
    },
    {
      id: 2,
      quantity: 1,
      status: "consumed",
      location: "Cellar",
      bin: "1.3",
      purchase_date: "2025-01-02",
      purchase_price: 100,
      valuation_price: 100,
      currency: "RON",
      store_name: "Local retailer",
      consumed_date: "2026-08-17",
      bottle_note: null,
    },
  ],
  owned_quantity: 1,
  created_at: "2025-01-02T00:00:00Z",
  updated_at: "2026-08-17T00:00:00Z",
} satisfies WineDetailResponse;

describe("wine detail error handling", () => {
  it("shows not found when the API confirms the wine is missing", async () => {
    vi.mocked(getWine).mockRejectedValue(new ApiError(404, "Wine not found"));
    await expect(WineDetailPage({ params: Promise.resolve({ wineId: "1078" }) })).rejects.toThrow("NEXT_NOT_FOUND");
    expect(notFound).toHaveBeenCalledOnce();
  });

  it.each([
    new ApiError(500, "Internal Server Error"),
    new TypeError("fetch failed"),
  ])("preserves operational errors for the error boundary: %s", async (error) => {
    vi.mocked(getWine).mockRejectedValue(error);
    await expect(WineDetailPage({ params: Promise.resolve({ wineId: "1078" }) })).rejects.toBe(error);
    expect(notFound).not.toHaveBeenCalled();
  });
});

describe("wine detail presentation", () => {
  it("prioritizes identity, personal experience, and practical cellar information", async () => {
    vi.mocked(getWine).mockResolvedValue(ownedWine);

    render(await WineDetailPage({ params: Promise.resolve({ wineId: "14" }) }));

    expect(screen.getByRole("heading", { level: 1, name: /A Representative Cellar Wine/ })).toBeInTheDocument();
    expect(screen.getAllByText("94/100")).toHaveLength(2);
    expect(screen.getByText("91/100")).toBeInTheDocument();
    expect(screen.getByText("Ready to Drink")).toBeInTheDocument();
    expect(screen.getAllByText("Cellar · Bin 1.3").length).toBeGreaterThan(0);
    expect(screen.getByText("2 records · 2 bottles")).toBeInTheDocument();

    const about = screen.getByText("About this wine");
    const experience = screen.getByText("Your experience");
    const background = screen.getByText("Explore the wine");
    expect(about.compareDocumentPosition(experience) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(experience.compareDocumentPosition(background) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("shows intentional missing and unowned states", async () => {
    vi.mocked(getWine).mockResolvedValue({
      ...ownedWine,
      personal_rating: null,
      community_rating: null,
      do_like: null,
      tasting_notes: null,
      last_tasted_date: null,
      vintage_experiences: [],
      description: null,
      producer_id: null,
      producer_name: null,
      producer_description: null,
      region_description: null,
      drink_from_year: null,
      drink_to_year: null,
      drink_window_source: null,
      bottles: [{ ...ownedWine.bottles[1], id: 3 }],
      owned_quantity: 0,
    });

    render(await WineDetailPage({ params: Promise.resolve({ wineId: "15" }) }));

    expect(screen.getByText("Not rated for this vintage")).toBeInTheDocument();
    expect(screen.getByText("Not rated")).toBeInTheDocument();
    expect(screen.getByText("No longer in cellar")).toBeInTheDocument();
    expect(screen.getByText("No bottles owned")).toBeInTheDocument();
    expect(
      screen.getByText(
        "You have no personal rating, preference, tasting note, or tasting date for any vintage of this wine.",
      ),
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Generate wine description" })).toBeEnabled();
  });

  it("combines conflicting vintage experiences without losing attribution", async () => {
    vi.mocked(getWine).mockResolvedValue({
      ...ownedWine,
      vintage: 2021,
      personal_rating: null,
      do_like: null,
      tasting_notes: null,
      last_tasted_date: null,
      vintage_experiences: [
        {
          wine_id: 12,
          vintage: 2019,
          personal_rating: 92,
          do_like: true,
          is_defective: false,
          tasting_notes: "Dark fruit, spice, and balanced tannins.",
          last_tasted_date: "2026-05-24",
        },
        {
          wine_id: 10,
          vintage: 2017,
          personal_rating: 86,
          do_like: false,
          is_defective: true,
          tasting_notes: "Too developed for my preference.",
          last_tasted_date: "2025-03-12",
        },
      ],
    });

    render(await WineDetailPage({ params: Promise.resolve({ wineId: "14" }) }));

    expect(screen.getByText("Not rated for this vintage")).toBeInTheDocument();
    const recent = screen.getByRole("article", { name: "Experience for 2019" });
    const older = screen.getByRole("article", { name: "Experience for 2017" });
    expect(recent).toHaveTextContent("92/100");
    expect(recent).toHaveTextContent("Liked this vintage");
    expect(recent).toHaveTextContent("Dark fruit, spice, and balanced tannins.");
    expect(older).toHaveTextContent("86/100");
    expect(older).toHaveTextContent("Did not like this vintage");
    expect(older).toHaveTextContent("Defective bottle · 2017");
    expect(recent.compareDocumentPosition(older) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("treats a rating without a note or preference as personal experience", async () => {
    vi.mocked(getWine).mockResolvedValue({
      ...ownedWine,
      tasting_notes: null,
      do_like: null,
      last_tasted_date: null,
      vintage_experiences: [
        {
          wine_id: 14,
          vintage: 2016,
          personal_rating: 94,
          do_like: null,
          is_defective: false,
          tasting_notes: null,
          last_tasted_date: null,
        },
      ],
    });

    render(await WineDetailPage({ params: Promise.resolve({ wineId: "14" }) }));

    expect(screen.getByRole("article", { name: "Experience for 2016" })).toHaveTextContent("94/100");
    expect(screen.queryByText(/You have no personal rating/)).not.toBeInTheDocument();
  });

  it("retains a long wine identity without truncating its accessible name", async () => {
    const longName = "A Very Long Wine Name That Must Remain Fully Available in the Detail Overview";
    vi.mocked(getWine).mockResolvedValue({ ...ownedWine, wine_name: longName });

    render(await WineDetailPage({ params: Promise.resolve({ wineId: "16" }) }));

    const heading = screen.getByRole("heading", { level: 1 });
    expect(heading).toHaveTextContent(longName);
    expect(heading).toHaveClass("line-clamp-2");
    expect(heading).toHaveAttribute("title", `${longName} 2016`);
  });

  it("reveals existing reference content without triggering generation", async () => {
    vi.mocked(getWine).mockResolvedValue({
      ...ownedWine,
      producer_description: null,
      grapes: [{ id: 1, name: "cabernet franc", description: null }],
    });

    render(await WineDetailPage({ params: Promise.resolve({ wineId: "17" }) }));

    fireEvent.click(screen.getByText("Read full description"));
    fireEvent.click(screen.getByText("About Representative Producer"));
    fireEvent.click(screen.getByText("About Representative Region"));
    fireEvent.click(screen.getByText("About cabernet franc"));
    fireEvent.click(screen.getByText("Technical details"));

    expect(screen.getAllByText("A concise wine description.")).toHaveLength(2);
    expect(screen.getByRole("button", { name: "Regenerate wine description" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Generate producer description" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Regenerate region description" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Generate cabernet franc description" })).toBeEnabled();
    expect(screen.queryByText("Grapes")).not.toBeInTheDocument();
    expect(generateWineDescription).not.toHaveBeenCalled();
    expect(generateProducerDescription).not.toHaveBeenCalled();
    expect(generateRegionDescription).not.toHaveBeenCalled();
    expect(generateGrapeDescription).not.toHaveBeenCalled();
  });

  it("offers all four missing-description actions without generating on load", async () => {
    vi.mocked(getWine).mockResolvedValue({
      ...ownedWine,
      description: null,
      producer_description: null,
      region_description: null,
      grapes: [{ id: 1, name: "syrah", description: null }],
    });

    render(await WineDetailPage({ params: Promise.resolve({ wineId: "19" }) }));

    expect(screen.getByRole("button", { name: "Generate wine description" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Generate producer description" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Generate region description" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Generate syrah description" })).toBeEnabled();
    expect(generateWineDescription).not.toHaveBeenCalled();
    expect(generateProducerDescription).not.toHaveBeenCalled();
    expect(generateRegionDescription).not.toHaveBeenCalled();
    expect(generateGrapeDescription).not.toHaveBeenCalled();
  });

  it("separates current holdings from expandable historical records", async () => {
    vi.mocked(getWine).mockResolvedValue(ownedWine);

    render(await WineDetailPage({ params: Promise.resolve({ wineId: "18" }) }));

    expect(screen.getByText("Current holdings · 1 record · 1 bottle")).toBeInTheDocument();
    expect(screen.getByText("Historical records · 1 record · 1 bottle")).toBeInTheDocument();
    expect(screen.getAllByRole("columnheader", { name: "Quantity" })).toHaveLength(2);
    expect(screen.getByText("Record counts and bottle quantities are shown separately.")).toBeInTheDocument();
  });
});
