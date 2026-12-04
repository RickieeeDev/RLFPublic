<script lang="ts" module>
  export type XKind = "steps" | "iteration" | "hours";

  export interface SeriesDef {
    label: string;
    values: (number | null)[];
    /** A color, or a function so the theme can change it */
    color: string | (() => string);
    /** Drawn thin and faint (the raw series behind a smoothed one) */
    faint?: boolean;
    /** Hidden from the legend */
    quiet?: boolean;
  }
</script>

<script lang="ts">
  import uPlot from "uplot";
  import { onDestroy, onMount } from "svelte";
  import { cssVar } from "../lib/colors";
  import { si, num, hms } from "../lib/format";
  import { app } from "../lib/state.svelte";

  interface Props {
    title?: string;
    x: number[];
    xKind: XKind;
    series: SeriesDef[];
    height?: number;
    yFormat?: (v: number) => string;
    /** Charts with the same key share the cursor */
    sync?: string;
    /** Fixed y range, e.g. [0, 1] */
    yRange?: [number, number];
    note?: string;
  }

  let { title, x, xKind, series, height = 190, yFormat = (v) => num(v), sync = "run", yRange, note }: Props = $props();

  let el: HTMLDivElement;
  let plot: uPlot | null = null;
  let width = 0;
  let shape = "";

  function xFormat(v: number): string {
    if (xKind === "steps") return si(v);
    if (xKind === "hours") return hms(v * 3600);
    return String(Math.round(v));
  }

  function resolve(c: SeriesDef["color"]) {
    return typeof c === "function" ? c() : c;
  }

  function options(): uPlot.Options {
    const grid = cssVar("--line");
    const axisInk = cssVar("--muted");
    const font = `12px Barlow, system-ui, sans-serif`;
    const axis = (fmt: (v: number) => string): uPlot.Axis => ({
      stroke: axisInk,
      font,
      grid: { stroke: grid, width: 1 },
      ticks: { stroke: grid, width: 1, size: 4 },
      values: (_u, splits) => splits.map((v) => (v == null ? "" : fmt(v))),
    });
    return {
      width: Math.max(width, 200),
      height,
      // The legend doubles as the hover readout (values under the cursor)
      legend: { show: true, live: true },
      cursor: { sync: { key: sync }, drag: { x: true, y: false, setScale: true }, points: { size: 7 } },
      scales: { x: { time: false }, y: yRange ? { range: () => yRange } : { auto: true } },
      axes: [axis(xFormat), { ...axis(yFormat), size: 56 }],
      series: [
        { label: xKind === "steps" ? "steps" : xKind === "hours" ? "time" : "iteration", value: (_u, v, _si, idx) => (idx == null ? (x.length ? xFormat(x[x.length - 1]) : "–") : v == null ? "–" : xFormat(v)) },
        ...series.map((s) => ({
          label: s.label,
          stroke: s.faint ? withAlpha(resolve(s.color), 0.28) : resolve(s.color),
          width: s.faint ? 1 : 2,
          spanGaps: true,
          points: { show: false },
          // Under the cursor: that point; otherwise the latest value
          value: (_u: uPlot, v: number | null, _si: number, idx: number | null) => {
            if (idx == null) v = lastValue(s.values);
            return v == null ? "–" : yFormat(v);
          },
          show: true,
          ...(s.quiet ? { label: "" } : {}),
        })),
      ],
    };
  }

  function lastValue(values: (number | null)[]): number | null {
    for (let i = values.length - 1; i >= 0; i--) if (values[i] != null) return values[i];
    return null;
  }

  function withAlpha(color: string, a: number) {
    if (color.startsWith("#") && color.length === 7) {
      const n = parseInt(color.slice(1), 16);
      return `rgba(${n >> 16}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
    }
    return color;
  }

  function data(): uPlot.AlignedData {
    return [x, ...series.map((s) => s.values)] as uPlot.AlignedData;
  }

  function build() {
    plot?.destroy();
    plot = new uPlot(options(), data(), el);
    // Hide the legend rows of quiet series (raw lines behind smoothed ones)
    series.forEach((s, i) => {
      if (s.quiet) {
        const row = plot!.root.querySelectorAll(".u-legend .u-series")[i + 1] as HTMLElement | undefined;
        if (row) row.style.display = "none";
      }
    });
  }

  // Rebuild when the series set, theme or x kind changes; otherwise just update the data
  $effect(() => {
    const s = series.map((d) => d.label + (d.faint ? "~" : "")).join("|") + "#" + xKind + "#" + height + "#" + (yRange?.join(",") ?? "");
    const theme = app.theme;
    void theme;
    if (!el || !width) return;
    if (!plot || s !== shape) {
      shape = s;
      build();
    } else {
      plot.setData(data(), plot.scales.x.min == null);
    }
  });

  onMount(() => {
    const ro = new ResizeObserver((entries) => {
      const w = Math.floor(entries[0].contentRect.width);
      if (w === width) return;
      width = w;
      if (plot) plot.setSize({ width: Math.max(w, 200), height });
      else if (w) {
        shape = "";
        build();
        shape = series.map((d) => d.label + (d.faint ? "~" : "")).join("|") + "#" + xKind + "#" + height + "#" + (yRange?.join(",") ?? "");
      }
    });
    ro.observe(el);
    // Theme switches change the CSS colors the chart was drawn with
    const mo = new MutationObserver(() => plot && build());
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => {
      ro.disconnect();
      mo.disconnect();
    };
  });

  onDestroy(() => plot?.destroy());

  function resetZoom() {
    if (!plot || !x.length) return;
    plot.setScale("x", { min: x[0], max: x[x.length - 1] });
  }
</script>

<figure class="chart">
  {#if title}
    <figcaption>
      <span class="title">{title}</span>
      {#if note}<span class="note">{note}</span>{/if}
    </figcaption>
  {/if}
  <!-- svelte-ignore a11y_no_static_element_interactions -->
  <div class="plot" bind:this={el} ondblclick={resetZoom} title="Drag to zoom, double-click to reset"></div>
  {#if !x.length}<div class="empty">No data yet</div>{/if}
</figure>

<style>
  .chart {
    margin: 0;
    position: relative;
    min-width: 0;
  }
  figcaption {
    display: flex;
    align-items: baseline;
    gap: 0.6rem;
    margin: 0 0 0.35rem 0.2rem;
  }
  .title {
    font-family: var(--display);
    font-weight: 600;
    font-size: 0.98rem;
  }
  .note {
    color: var(--faint);
    font-size: 0.82rem;
  }
  .plot {
    width: 100%;
    min-height: 40px;
  }
  .empty {
    position: absolute;
    inset: 2rem 0 0 0;
    display: grid;
    place-items: center;
    color: var(--faint);
    font-size: 0.9rem;
    pointer-events: none;
  }
  .plot :global(.u-legend) {
    text-align: left;
    padding-left: 56px;
  }
  .plot :global(.u-legend th) {
    color: var(--ink-2);
    font-weight: 500;
    padding: 0 0.3rem 0 0;
    border: none;
  }
  .plot :global(.u-legend td) {
    border: none;
    padding: 0 0.8rem 0 0;
    font-family: var(--display);
    font-variant-numeric: tabular-nums;
    color: var(--ink);
  }
</style>
