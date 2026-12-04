<script lang="ts">
  import { onMount } from "svelte";
  import { api, type Binary } from "../lib/api";
  import { app } from "../lib/state.svelte";
  import { ago } from "../lib/format";
  import PageHeader from "../components/PageHeader.svelte";
  import Console from "../components/Console.svelte";
  import JobStatus from "../components/JobStatus.svelte";

  const ABOUT: Record<string, string> = {
    train: "Trains a policy (needs CUDA)",
    play: "Watches a checkpoint in the viewer",
    eval: "Plays checkpoints against each other (needs CUDA)",
    bench: "Benchmarks",
    bot: "Plays in real Rocket League through RLBot",
  };

  let bins = $state<Binary[]>([]);
  let chosen = $state<string[]>([]);
  let training = $state(0);

  async function load() {
    bins = (await app.try(() => api.binaries())) ?? [];
    if (!chosen.length) chosen = bins.filter((b) => b.app !== "bot" && (b.outdated || b.modified == null)).map((b) => b.app);
    const runs = (await api.listRuns().catch(() => [])) ?? [];
    training = runs.filter((r) => ["running", "starting", "stopping"].includes(r.status)).length;
  }
  onMount(load);

  const builds = $derived(app.jobs.filter((j) => j.kind === "build"));
  const latest = $derived(builds.at(-1));
  let reloadedFor = 0;
  $effect(() => {
    if (latest?.ended != null && reloadedFor !== latest.id) {
      reloadedFor = latest.id;
      load();
    }
  });

  async function build() {
    const id = await app.try(() => api.startBuild(chosen));
    if (id != null) app.started(id);
  }

  const env = $derived(app.settings?.settings);
</script>

<PageHeader title="Build">
  <p class="muted">Compiles the apps in release mode (<code>cargo build --release</code>), with the GPU settings from Settings.</p>
</PageHeader>

<div class="body">
  <table class="bins">
    <thead><tr><th></th><th>App</th><th></th><th>Built</th><th>State</th></tr></thead>
    <tbody>
      {#each bins as b (b.app)}
        <tr>
          <td class="check"><input type="checkbox" checked={chosen.includes(b.app)} onchange={() => (chosen = chosen.includes(b.app) ? chosen.filter((a) => a !== b.app) : [...chosen, b.app])} aria-label="Build {b.app}" /></td>
          <td class="name">{b.app}</td>
          <td class="muted">{ABOUT[b.app]}</td>
          <td class="muted">{b.modified ? ago(b.modified) : "–"}</td>
          <td>
            {#if b.modified == null}<span class="row"><span class="dot fail"></span>Not built</span>
            {:else if b.outdated}<span class="row"><span class="dot warn"></span>Older than the source</span>
            {:else}<span class="row"><span class="dot ok"></span>Up to date</span>{/if}
          </td>
        </tr>
      {/each}
    </tbody>
  </table>

  <p class="muted small env">
    GPU architecture {env?.cuda_arch || "120 (the default)"}, CUDA toolkit {#if env?.cuda_path}<code>{env.cuda_path}</code>{:else}found automatically{/if}. Change them in Settings.
  </p>
  {#if training && chosen.includes("train")}
    <p class="warn">A run is training. On Windows the running train.exe can't be replaced: stop it first, or leave train out of this build.</p>
  {/if}

  <div class="row">
    <button class="primary" onclick={build} disabled={!chosen.length || (latest != null && latest.ended == null)}>Build {chosen.join(", ")}</button>
    {#if latest && latest.ended == null}<button class="danger" onclick={() => app.killJob(latest.id)}>Stop</button>{/if}
  </div>

  {#if latest}
    <div class="row status"><JobStatus job={latest} text /><code class="faint small">{latest.command}</code></div>
    <Console lines={latest.lines} height="calc(100vh - 520px)" />
  {/if}
</div>

<style>
  .body {
    padding: 0 2rem 2rem;
    display: flex;
    flex-direction: column;
    gap: 1rem;
  }
  .bins {
    max-width: 60rem;
  }
  .check {
    width: 2rem;
  }
  .name {
    font-weight: 600;
    font-family: var(--mono);
    font-size: 0.92rem;
  }
  .row {
    gap: 0.5rem;
  }
  .warn {
    color: var(--amber);
  }
  .status {
    margin-top: 0.4rem;
  }
</style>
