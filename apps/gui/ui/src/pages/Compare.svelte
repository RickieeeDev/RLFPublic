<script lang="ts">
  import { onDestroy, onMount } from "svelte";
  import { api, type RunSummary } from "../lib/api";
  import { app } from "../lib/state.svelte";
  import { HistoryFeed, smooth } from "../lib/history";
  import { COMPARABLE, metric } from "../lib/metrics";
  import { MAX_SERIES, slot } from "../lib/colors";
  import { num, si } from "../lib/format";
  import PageHeader from "../components/PageHeader.svelte";
  import Chart, { type SeriesDef, type XKind } from "../components/Chart.svelte";
  import ChartControls from "../components/ChartControls.svelte";

  let { initial }: { initial?: string[] } = $props();

  let runs = $state<RunSummary[]>([]);
  // Selection order sets each run's color, so a run keeps its color while others come and go
  let chosen = $state<string[]>((initial ?? []).slice(0, MAX_SERIES));
  let colors = $state<Record<string, number>>({});
  let feeds = new Map<string, HistoryFeed>();
  let version = $state(0);
  let xKind = $state<XKind>("steps");
  let smoothing = $state(0.8);
  let range = $state(0);
  let extra = $state("reward/goal");

  for (const d of chosen) assignColor(d);

  function assignColor(dir: string) {
    if (dir in colors) return;
    const used = new Set(Object.entries(colors).filter(([d]) => chosen.includes(d)).map(([, i]) => i));
    let i = 0;
    while (used.has(i)) i++;
    colors[dir] = i;
  }

  async function refresh() {
    let changed = false;
    for (const d of chosen) {
      if (!feeds.has(d)) feeds.set(d, new HistoryFeed(d, api.runHistory));
      if (await feeds.get(d)!.poll().catch(() => false)) changed = true;
    }
    if (changed) version++;
  }

  let timer: ReturnType<typeof setInterval>;
  onMount(async () => {
    runs = ((await app.try(() => api.listRuns())) ?? []).filter((r) => r.has_history);
    await refresh();
    timer = setInterval(refresh, 4000);
  });
  onDestroy(() => clearInterval(timer));

  function toggle(dir: string) {
    if (chosen.includes(dir)) chosen = chosen.filter((d) => d !== dir);
    else if (chosen.length < MAX_SERIES) {
      chosen = [...chosen, dir];
      assignColor(dir);
      refresh();
    }
  }

  const name = (d: string) => runs.find((r) => r.dir === d)?.name ?? d;

  function series(key: string): SeriesDef[] {
    void version;
    return chosen
      .filter((d) => feeds.get(d)?.history.length)
      .map((d) => {
        const h = feeds.get(d)!.history;
        const from = range > 0 ? Math.max(0, h.length - range) : 0;
        return { label: name(d), values: smooth(h.col(key).slice(from), smoothing), color: () => slot(colors[d] ?? 0), xs: (xKind === "steps" ? h.steps : xKind === "hours" ? h.hours : h.iteration).slice(from) } as SeriesDef & { xs: number[] };
      });
  }

  /** Runs have different x values: merge them onto one sorted x axis with gaps */
  function aligned(key: string): { x: number[]; series: SeriesDef[] } {
    const per = series(key) as (SeriesDef & { xs: number[] })[];
    const all = new Set<number>();
    for (const s of per) for (const v of s.xs) all.add(v);
    const x = [...all].sort((a, b) => a - b);
    const index = new Map(x.map((v, i) => [v, i]));
    return {
      x,
      series: per.map((s) => {
        const vals: (number | null)[] = new Array(x.length).fill(null);
        s.xs.forEach((xv, i) => (vals[index.get(xv)!] = s.values[i]));
        return { label: s.label, values: vals, color: s.color };
      }),
    };
  }

  const extraData = $derived.by(() => {
    void [version, chosen, xKind, smoothing, range];
    return aligned(extra);
  });

  const GRID = ["game/blue_return", "game/episode_length_s", "learn/entropy", "learn/explained_variance", "learn/approx_kl", "speed/sps"];

  const rewardKeys = $derived.by(() => {
    void version;
    const keys = new Set<string>();
    for (const d of chosen) for (const k of feeds.get(d)?.history.keys("reward/") ?? []) keys.add(k);
    return [...keys].sort();
  });
</script>

<PageHeader title="Compare runs" sub="Up to {MAX_SERIES} runs on shared axes." back={{ label: "Runs", go: () => app.go({ page: "runs" }) }} />

<div class="layout">
  <aside>
    <h3>Runs</h3>
    {#if !runs.length}<p class="muted small">No runs with a history yet.</p>{/if}
    <ul>
      {#each runs as r (r.dir)}
        {@const on = chosen.includes(r.dir)}
        <li>
          <label class="row pick" class:on>
            <input type="checkbox" checked={on} onchange={() => toggle(r.dir)} disabled={!on && chosen.length >= MAX_SERIES} />
            <span class="swatch" style:background={on ? slot(colors[r.dir] ?? 0) : "transparent"}></span>
            <span class="grow">{r.name}</span>
          </label>
        </li>
      {/each}
    </ul>
  </aside>

  <div class="main">
    <div class="row controls">
      <ChartControls bind:xKind bind:smoothing bind:range />
    </div>
    {#if chosen.length === 0}
      <p class="muted">Choose runs on the left.</p>
    {:else}
      <table class="summary">
        <thead>
          <tr><th>Run</th><th class="r">Steps</th><th class="r">Blue return</th><th class="r">Episode length</th><th class="r">Entropy</th><th class="r">Steps/s</th></tr>
        </thead>
        <tbody>
          {#each chosen as d (d)}
            {@const h = (void version, feeds.get(d)?.history.clone())}
            <tr>
              <td><span class="row"><span class="swatch" style:background={slot(colors[d] ?? 0)}></span>{name(d)}</span></td>
              <td class="r num">{si(h?.steps.at(-1))}</td>
              <td class="r num">{num(h?.recent("game/blue_return", 20), { sign: true })}</td>
              <td class="r num">{h?.recent("game/episode_length_s", 20)?.toFixed(1) ?? "–"} s</td>
              <td class="r num">{num(h?.recent("learn/entropy", 20))}</td>
              <td class="r num">{si(h?.recent("speed/sps", 20))}</td>
            </tr>
          {/each}
        </tbody>
      </table>
      <p class="muted small caption">Means over each run's last 20 iterations.</p>

      <div class="grid">
        {#each GRID as k (k)}
          {@const a = aligned(k)}
          <Chart title={metric(k).title} note={metric(k).note} x={a.x} {xKind} series={a.series} yFormat={metric(k).fmt} sync="compare" />
        {/each}
        <div>
          <select class="pick-metric" bind:value={extra} aria-label="Metric to compare">
            <optgroup label="Metrics">
              {#each COMPARABLE as k}<option value={k}>{metric(k).title}</option>{/each}
            </optgroup>
            <optgroup label="Rewards">
              {#each rewardKeys as k}<option value={k}>Reward: {metric(k).title}</option>{/each}
            </optgroup>
          </select>
          <Chart x={extraData.x} {xKind} series={extraData.series} yFormat={metric(extra).fmt} sync="compare" />
        </div>
      </div>
    {/if}
  </div>
</div>

<style>
  .layout {
    display: grid;
    grid-template-columns: 15rem 1fr;
    gap: 1.6rem;
    padding: 0 2rem 2rem;
  }
  aside ul {
    list-style: none;
    padding: 0;
    margin: 0.6rem 0 0;
  }
  .pick {
    padding: 0.3rem 0.2rem;
    cursor: pointer;
    color: var(--ink-2);
  }
  .pick.on {
    color: var(--ink);
  }
  .swatch {
    width: 12px;
    height: 3px;
    border-radius: 2px;
    flex: none;
  }
  .controls {
    margin-bottom: 1rem;
  }
  .summary {
    max-width: 60rem;
  }
  .caption {
    margin: 0.5rem 0 1.4rem;
  }
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(min(100%, 30rem), 1fr));
    gap: 1.6rem 1.8rem;
  }
  .pick-metric {
    margin-bottom: 0.35rem;
    font-family: var(--display);
    font-weight: 600;
  }
</style>
