import { render, screen } from "@testing-library/react";
import type { ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";

import CellarStatistics from "@/components/cellar/CellarStatistics";
import TasteAnalytics from "@/components/taste-profile/TasteAnalytics";
import type { ChartDataResponse } from "@/lib/types";

vi.mock("recharts", () => {
  const mockComponent = (name: string) =>
    function MockChartComponent({ children, layout }: { children?: ReactNode; layout?: string }) {
      return (
        <div data-testid={name} data-layout={layout}>
          {children}
        </div>
      );
    };

  return {
    Area: mockComponent("Area"),
    AreaChart: mockComponent("AreaChart"),
    Bar: mockComponent("Bar"),
    BarChart: mockComponent("BarChart"),
    CartesianGrid: mockComponent("CartesianGrid"),
    Cell: mockComponent("Cell"),
    ComposedChart: mockComponent("ComposedChart"),
    Legend: mockComponent("Legend"),
    Line: mockComponent("Line"),
    Pie: mockComponent("Pie"),
    PieChart: mockComponent("PieChart"),
    ResponsiveContainer: mockComponent("ResponsiveContainer"),
    Tooltip: mockComponent("Tooltip"),
    XAxis: mockComponent("XAxis"),
    YAxis: mockComponent("YAxis"),
  };
});

const cellarData: ChartDataResponse = {
  wine_type_distribution: [{ wine_type: "Red", bottles: 3, unique_wines: 2 }],
  country_distribution: [{ country: "France", bottles: 3 }],
  varietal_distribution: [{ varietal: "Syrah", bottles: 3 }],
  region_distribution: [{ region: "Rhône", country: "France", bottles: 3 }],
  drinking_window_wines: {
    ready_now: [{ bottles: 1 }],
    drink_soon: [{ bottles: 1 }],
    for_aging: [{ bottles: 1 }],
  },
  cellar_size_over_time: [{ month: "2026-01", month_display: "Jan 2026", cumulative_bottles: 3 }],
  top_rated: [],
  vintage_distribution: [{ vintage: 2020, bottles: 3 }],
  rating_distribution: [{ tier: "90–94", wines: 2 }],
  wine_age_distribution: [{ range: "5–9 years", bottles: 3 }],
};

function ChartSurfaces({ theme }: { theme: "light" | "dark" }) {
  return (
    <div className={theme === "dark" ? "dark" : undefined} data-testid={`${theme}-theme`}>
      <CellarStatistics data={cellarData} />
      <TasteAnalytics
        ratingDistribution={{ buckets: [{ range: "90–94", count: 2 }], total: 2 }}
        wineTypes={{
          types: [
            {
              wine_type: "Red",
              wines_tasted: 2,
              avg_rating: 92,
              highest_rating: 94,
              most_recent_date: "2026-01-15",
            },
          ],
        }}
        varietals={{ varietals: [{ varietal: "Syrah", wines_tasted: 2, avg_rating: 92, highest_rating: 94 }] }}
        ratingTrends={{
          points: [
            { month: "2026-01", avg_rating: 91, wines_count: 1 },
            { month: "2026-02", avg_rating: 92, wines_count: 1 },
          ],
          trend: "stable",
        }}
      />
    </div>
  );
}

describe.each(["light", "dark"] as const)("chart surfaces in %s theme", (theme) => {
  it("renders donut, bar, composed-line, area, and horizontal-bar charts", () => {
    render(<ChartSurfaces theme={theme} />);

    expect(screen.getByTestId(`${theme}-theme`)).toBeInTheDocument();
    expect(screen.getAllByTestId("PieChart")).not.toHaveLength(0);
    expect(screen.getAllByTestId("BarChart")).not.toHaveLength(0);
    expect(screen.getByTestId("ComposedChart")).toBeInTheDocument();
    expect(screen.getByTestId("Line")).toBeInTheDocument();
    expect(screen.getByTestId("AreaChart")).toBeInTheDocument();
    expect(screen.getAllByTestId("BarChart").some((chart) => chart.dataset.layout === "vertical")).toBe(true);
  });
});
