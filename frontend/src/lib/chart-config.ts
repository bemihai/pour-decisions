/**
 * Chart configuration — shared constants for all chart components.
 *
 * Centralises dimensions, margins, font settings, and color palettes so that
 * CellarStatistics and TasteAnalytics (and future Recharts migrations) all
 * render consistently. Import from here instead of defining local constants.
 *
 * Color values are sourced from lib/design-tokens.ts, which mirrors the CSS
 * custom properties in app/globals.css.
 */

import {
  BRAND_COLORS,
  CHART_PALETTE,
  RATING_TIER_COLORS,
  WINE_TYPE_COLOR_DEFAULT,
  WINE_TYPE_COLOR_MAP,
} from "./design-tokens";

// ---------------------------------------------------------------------------
// Dimensions
// ---------------------------------------------------------------------------

/** Standard chart heights in pixels. Use CHART_HEIGHT.default for most charts. */
export const CHART_HEIGHT = {
  compact: 240,
  default: 300,
  tall: 360,
} as const;

// ---------------------------------------------------------------------------
// Margins
// ---------------------------------------------------------------------------

/** Plotly margin objects. */
export const CHART_MARGIN = {
  /** Tight margins for charts with no visible axes. */
  tight: { t: 10, b: 10, l: 10, r: 10 },
  /** Comfortable margins when axis labels are shown. */
  withAxes: { t: 10, b: 40, l: 50, r: 10 },
} as const;

/** Recharts margin objects (used in <BarChart margin={...}> etc.). */
export const RECHARTS_MARGIN = {
  tight: { top: 8, right: 8, bottom: 8, left: 8 },
  withAxes: { top: 8, right: 16, bottom: 32, left: 48 },
} as const;

// ---------------------------------------------------------------------------
// Typography
// ---------------------------------------------------------------------------

/** Shared font settings for Plotly layout.font. */
export const CHART_FONT = {
  family: "'Poppins', sans-serif",
  size: 11,
  /** Approximates --muted-foreground in light mode. */
  color: "#8a7f77",
} as const;

// ---------------------------------------------------------------------------
// Recharts responsive container defaults
// ---------------------------------------------------------------------------

export const RECHARTS_CONTAINER = {
  width: "100%",
  /** Default aspect ratio (width / height). Override per chart as needed. */
  aspect: 1.5,
} as const;

/**
 * Theme-aware supporting styles shared by every Recharts surface.
 * CSS variables keep axes, grids, legends, and fallback markers readable in
 * both light and dark themes without JavaScript theme branching.
 */
export const RECHARTS_THEME = {
  grid: "var(--border)",
  tick: { fontSize: 11, fill: "var(--muted-foreground)" },
  smallTick: { fontSize: 10, fill: "var(--muted-foreground)" },
  legend: { fontSize: 11, color: "var(--muted-foreground)" },
  tooltipMarkerFallback: "var(--muted-foreground)",
} as const;

// ---------------------------------------------------------------------------
// Plotly base layout
// ---------------------------------------------------------------------------

/**
 * Base Plotly layout object shared across all charts. Spread this first, then
 * override per-chart fields (title, xaxis, yaxis, height, etc.).
 *
 * @example
 * const layout: Partial<PlotlyLayout> = {
 *   ...PLOTLY_LAYOUT_BASE,
 *   height: CHART_HEIGHT.tall,
 *   xaxis: { title: "Vintage" },
 * };
 */
export const PLOTLY_LAYOUT_BASE = {
  paper_bgcolor: "transparent",
  plot_bgcolor: "transparent",
  font: CHART_FONT,
  showlegend: false,
  margin: CHART_MARGIN.tight,
} as const;

// ---------------------------------------------------------------------------
// Named chart accent colors
// ---------------------------------------------------------------------------

/**
 * Named accent colors for charts that use a single series color.
 * Replaces local PURPLE / GREEN / BROWN constants in CellarStatistics and
 * TasteAnalytics.
 */
export const CHART_ACCENT = {
  primary: "var(--chart-1)",
  secondary: "var(--chart-2)",
  tertiary: "var(--chart-3)",
  rose: "var(--chart-4)",
  green: "var(--chart-5)",
} as const;

// ---------------------------------------------------------------------------
// Semantic chart colors
// ---------------------------------------------------------------------------

/** Colors encode drinking readiness and must not follow the decorative theme palette. */
export const DRINKING_WINDOW_COLORS = {
  readyNow: "rgba(67,160,71,0.85)",
  drinkSoon: "rgba(255,167,38,0.85)",
  forAging: "rgba(139,26,26,0.85)",
} as const;

/** Ordered young-to-old color scale used by the cellar age breakdown. */
export const WINE_AGE_COLORS: readonly string[] = [
  "rgba(255,183,77,0.9)",
  "rgba(255,152,0,0.9)",
  "rgba(245,124,0,0.9)",
  "rgba(239,83,80,0.9)",
  "rgba(191,54,12,0.9)",
];

/** Red → yellow → green scale for ordered rating buckets. */
export function ratingBucketColor(index: number, total: number): string {
  const ratio = total > 1 ? index / (total - 1) : 0;
  if (ratio < 0.33) {
    return `rgb(244, ${Math.round(67 + (193 - 67) * (ratio / 0.33))}, ${Math.round(54 + (7 - 54) * (ratio / 0.33))})`;
  }
  if (ratio < 0.67) {
    const progress = (ratio - 0.33) / 0.34;
    return `rgb(${Math.round(255 - (255 - 139) * progress)}, ${Math.round(193 + (195 - 193) * progress)}, ${Math.round(7 + (74 - 7) * progress)})`;
  }
  const progress = (ratio - 0.67) / 0.33;
  return `rgb(${Math.round(139 - 63 * progress)}, ${Math.round(195 - 20 * progress)}, ${Math.round(74 + 6 * progress)})`;
}

// ---------------------------------------------------------------------------
// Helper: wine type → chart rgba color
// ---------------------------------------------------------------------------

/**
 * Returns the rgba color string for a given wine type, suitable for use in
 * Plotly `marker.color` arrays or Recharts `fill` props.
 *
 * @example
 * const colors = typeLabels.map(wineTypeRgba);
 */
export function wineTypeRgba(wineType: string): string {
  return WINE_TYPE_COLOR_MAP[wineType]?.rgba ?? WINE_TYPE_COLOR_DEFAULT.rgba;
}

// ---------------------------------------------------------------------------
// Re-exports from design-tokens for chart consumers
// ---------------------------------------------------------------------------

export { CHART_PALETTE, RATING_TIER_COLORS, BRAND_COLORS };

