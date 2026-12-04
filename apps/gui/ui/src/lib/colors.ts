// Chart colors. Categorical slots in a fixed, colorblind-validated order (never cycled); slot 1
// and 2 double as the blue and orange teams. Single series that aren't a team use ink.

const LIGHT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"];
const DARK = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"];

export const MAX_SERIES = 8;

function isLight() {
  return document.documentElement.dataset.theme === "light";
}

/** Categorical slot i (0-based) */
export function slot(i: number): string {
  return (isLight() ? LIGHT : DARK)[i] ?? "#888";
}

export function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export const team = {
  blue: () => cssVar("--blue"),
  orange: () => cssVar("--orange"),
};

export const ink = () => cssVar("--ink-2");
