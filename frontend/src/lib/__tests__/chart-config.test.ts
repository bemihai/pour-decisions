import { describe, expect, it } from "vitest";

import {
  CHART_ACCENT,
  DRINKING_WINDOW_COLORS,
  ratingBucketColor,
  RECHARTS_THEME,
  wineTypeRgba,
} from "@/lib/chart-config";
import { WINE_TYPE_COLOR_MAP } from "@/lib/design-tokens";

describe("shared chart configuration", () => {
  it("uses theme-aware CSS roles for supporting marks and accents", () => {
    expect(RECHARTS_THEME).toMatchObject({
      grid: "var(--border)",
      tick: { fill: "var(--muted-foreground)" },
      smallTick: { fill: "var(--muted-foreground)" },
      legend: { color: "var(--muted-foreground)" },
      tooltipMarkerFallback: "var(--muted-foreground)",
    });
    expect(Object.values(CHART_ACCENT)).toEqual([
      "var(--chart-1)",
      "var(--chart-2)",
      "var(--chart-3)",
      "var(--chart-4)",
      "var(--chart-5)",
    ]);
  });

  it("preserves wine type and drinking-window semantic colors", () => {
    expect(wineTypeRgba("Red")).toBe(WINE_TYPE_COLOR_MAP.Red.rgba);
    expect(wineTypeRgba("White")).toBe(WINE_TYPE_COLOR_MAP.White.rgba);
    expect(DRINKING_WINDOW_COLORS).toEqual({
      readyNow: "rgba(67,160,71,0.85)",
      drinkSoon: "rgba(255,167,38,0.85)",
      forAging: "rgba(139,26,26,0.85)",
    });
  });

  it("keeps rating buckets ordered from low-quality red to high-quality green", () => {
    const colors = Array.from({ length: 7 }, (_, index) => ratingBucketColor(index, 7));

    expect(colors[0]).toBe("rgb(244, 67, 54)");
    expect(colors.at(-1)).toBe("rgb(76, 175, 80)");
    expect(new Set(colors)).toHaveLength(colors.length);
  });
});
