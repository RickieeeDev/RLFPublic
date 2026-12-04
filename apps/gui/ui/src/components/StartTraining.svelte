<script lang="ts">
  // Picks a config and starts training with it
  import { onMount } from "svelte";
  import { api, type ConfigEntry, type RunSummary } from "../lib/api";
  import { app } from "../lib/state.svelte";
  import { si } from "../lib/format";
  import Modal from "./Modal.svelte";

  let { onclose, config: initial }: { onclose: () => void; config?: string } = $props();

  let configs = $state<ConfigEntry[]>([]);
  let runs = $state<RunSummary[]>([]);
  let chosen = $state(initial ?? "");
  let busy = $state(false);

  onMount(async () => {
    configs = (await app.try(() => api.listConfigs())) ?? [];
    runs = (await app.try(() => api.listRuns())) ?? [];
    if (!chosen && configs.length) chosen = configs[0].path;
  });

  const entry = $derived(configs.find((c) => c.path === chosen));
  const norm = (p: string | null | undefined) => (p ?? "").replace(/\\/g, "/").replace(/\/$/, "");
  const existing = $derived(runs.find((r) => norm(r.dir) === norm(entry?.checkpoint_dir)));
  const resumeAt = $derived(existing?.snapshots[0]?.iteration ?? (existing?.last?.iteration as number | undefined));
  const busyRun = $derived(existing && ["running", "starting", "stopping"].includes(existing.status));

  async function start() {
    busy = true;
    const dir = await app.try(() => api.startTraining(chosen), "Training started");
    busy = false;
    if (dir) {
      onclose();
      app.go({ page: "run", dir, tab: "console" });
    }
  }
</script>

<Modal title="Start training" {onclose}>
  {#if !configs.length}
    <p class="muted">There are no configs in configs/ yet. Create one on the Configs page.</p>
  {:else}
    <label class="col">
      <span class="muted small">Config</span>
      <select bind:value={chosen}>
        {#each configs as c}<option value={c.path}>{c.name}</option>{/each}
      </select>
    </label>
    {#if entry}
      {#if entry.error}
        <p class="err">This config doesn't parse: {entry.error}</p>
      {:else}
        <dl>
          <dt>Checkpoints</dt>
          <dd><code>{entry.checkpoint_dir ?? "not set"}</code></dd>
          <dt>Arenas</dt>
          <dd>{entry.arenas.map((a) => `${a.count}× ${a.mode} ${a.blue}v${a.orange}`).join(", ") || "none"}</dd>
          <dt>Starts</dt>
          <dd>
            {#if busyRun}
              <span class="err">This folder is already training.</span>
            {:else if existing && existing.snapshots.length}
              From the checkpoint at iteration {resumeAt ?? "?"}{existing.last ? ` (${si(existing.last.total_steps as number)} steps)` : ""}, if the config resumes.
            {:else}
              A new run.
            {/if}
          </dd>
        </dl>
      {/if}
    {/if}
  {/if}
  {#snippet actions()}
    <button class="ghost" onclick={onclose}>Cancel</button>
    <button class="primary" onclick={start} disabled={busy || !entry || !!entry.error || !entry.checkpoint_dir || busyRun}>Start training</button>
  {/snippet}
</Modal>

<style>
  dl {
    display: grid;
    grid-template-columns: 6.5rem 1fr;
    gap: 0.4rem 0.8rem;
    margin: 0;
  }
  dt {
    color: var(--muted);
  }
  dd {
    margin: 0;
  }
  .err {
    color: var(--red);
  }
</style>
