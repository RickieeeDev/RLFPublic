<script lang="ts">
  import { onDestroy, onMount } from "svelte";
  import { ask } from "@tauri-apps/plugin-dialog";
  import { api, type RunSummary } from "../lib/api";
  import { app } from "../lib/state.svelte";
  import { ago, num, si, STATUS_TEXT } from "../lib/format";
  import PageHeader from "../components/PageHeader.svelte";
  import StartTraining from "../components/StartTraining.svelte";

  let runs = $state<RunSummary[] | null>(null);
  let starting = $state(false);
  let selected = $state<string[]>([]);
  let timer: ReturnType<typeof setInterval>;

  async function load() {
    const r = await app.try(() => api.listRuns());
    if (r) {
      // Live runs first, then by last activity
      const live = (s: RunSummary) => (["running", "starting", "stopping"].includes(s.status) ? 1 : 0);
      runs = r.sort((a, b) => live(b) - live(a) || (b.updated ?? 0) - (a.updated ?? 0));
    }
  }

  onMount(() => {
    load();
    timer = setInterval(load, 3000);
  });
  onDestroy(() => clearInterval(timer));

  function toggle(dir: string) {
    selected = selected.includes(dir) ? selected.filter((d) => d !== dir) : [...selected, dir];
  }

  const val = (r: RunSummary, k: string) => (r.last?.[k] as number | undefined) ?? null;
  const LIVE = ["running", "starting", "stopping"];
  const picked = $derived((runs ?? []).filter((r) => selected.includes(r.dir)));
  const comparable = $derived(picked.length > 1 && picked.every((r) => r.has_history));
  const deletable = $derived(picked.length > 0 && picked.every((r) => !LIVE.includes(r.status)));

  async function remove() {
    const dirs = picked.map((r) => r.dir);
    const what = dirs.length === 1 ? dirs[0] : `these ${dirs.length} runs`;
    if (!(await ask(`Delete ${what} with all snapshots, history and console output? This can't be undone.`, { title: "Delete runs", kind: "warning", okLabel: "Delete", cancelLabel: "Cancel" }))) return;
    let n = 0;
    for (const d of dirs) if ((await app.try(() => api.deleteRun(d))) !== undefined) n++;
    if (n) app.toast(n === 1 ? `Deleted ${dirs.length === 1 ? dirs[0] : "1 run"}` : `Deleted ${n} runs`);
    selected = [];
    load();
  }
</script>

<PageHeader title="Runs" sub="Every checkpoint folder, whether it was started here or from a terminal.">
  {#snippet actions()}
    <button class="danger" disabled={!deletable} onclick={remove} title={picked.some((r) => LIVE.includes(r.status)) ? "Stop training first" : "Delete the selected runs"}>Delete {picked.length || ""}</button>
    <button disabled={!comparable} onclick={() => app.go({ page: "compare", dirs: selected })}>Compare {selected.length > 1 ? selected.length : ""}</button>
    <button class="primary" onclick={() => (starting = true)}>Start training</button>
  {/snippet}
</PageHeader>

<div class="body">
  {#if runs && !runs.length}
    <div class="empty">
      <h2>No runs yet</h2>
      <p class="muted">A run appears here as soon as training writes to its checkpoint folder.</p>
      <button class="primary" onclick={() => (starting = true)}>Start training</button>
    </div>
  {:else if runs}
    <table>
      <thead>
        <tr>
          <th class="check"></th>
          <th>Run</th>
          <th>Status</th>
          <th class="r">Iteration</th>
          <th class="r">Steps</th>
          <th class="r">Steps/s</th>
          <th class="r">Blue return</th>
          <th class="r">Entropy</th>
          <th class="r">Last activity</th>
        </tr>
      </thead>
      <tbody>
        {#each runs as r (r.dir)}
          <tr class="run" onclick={() => app.go({ page: "run", dir: r.dir })}>
            <td class="check" onclick={(e) => e.stopPropagation()}>
              <input type="checkbox" checked={selected.includes(r.dir)} onchange={() => toggle(r.dir)} aria-label="Select {r.name}" />
            </td>
            <td>
              <div class="name">{r.name}</div>
              <div class="faint small meta"><span>{r.dir}</span>{#if r.start?.arenas}<span>{r.start.arenas}</span>{/if}</div>
            </td>
            <td><span class="row status"><span class="dot {r.status}"></span>{STATUS_TEXT[r.status]}</span></td>
            <td class="r num">{val(r, "iteration") ?? r.snapshots[0]?.iteration ?? "–"}</td>
            <td class="r num">{si(val(r, "total_steps"))}</td>
            <td class="r num">{r.status === "running" ? si(val(r, "speed/sps")) : "–"}</td>
            <td class="r num">{num(val(r, "game/blue_return"), { sign: true })}</td>
            <td class="r num">{num(val(r, "learn/entropy"))}</td>
            <td class="r muted">{ago(r.updated ?? r.snapshots[0]?.modified)}</td>
          </tr>
        {/each}
      </tbody>
    </table>
  {/if}
</div>

{#if starting}<StartTraining onclose={() => (starting = false)} />{/if}

<style>
  .body {
    padding: 0 2rem 2rem;
  }
  .run {
    cursor: pointer;
  }
  .run:hover td {
    background: var(--surface);
  }
  .name {
    font-weight: 600;
    font-size: 1.02rem;
  }
  .meta {
    display: flex;
    gap: 1rem;
  }
  .status {
    gap: 0.5rem;
    white-space: nowrap;
  }
  td.num {
    font-size: 1.02rem;
  }
  .check {
    width: 2rem;
    padding-right: 0;
  }
  .empty {
    padding: 4rem 0;
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 0.7rem;
  }
</style>
