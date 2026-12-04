<script lang="ts">
  import { onMount } from "svelte";
  import { api, type RunSummary } from "../lib/api";
  import { app } from "../lib/state.svelte";
  import { MODES } from "../lib/schema";
  import PageHeader from "../components/PageHeader.svelte";
  import Console from "../components/Console.svelte";
  import JobStatus from "../components/JobStatus.svelte";

  let { initial }: { initial?: string } = $props();

  let runs = $state<RunSummary[]>([]);
  let dir = $state(initial ?? "");
  let mode = $state("soccar");
  let blue = $state(1);
  let orange = $state(1);
  let greedy = $state(false);
  let speed = $state(1);
  let tickSkip = $state<number | null>(null);
  let episodeSecs = $state(300);
  let reloadSecs = $state(10);
  let camera = $state("follow1");
  let rewards = $state(true);

  onMount(async () => {
    runs = ((await app.try(() => api.listRuns())) ?? []).filter((r) => r.snapshots.length);
    if (!dir && runs.length) dir = runs[0].dir;
    applyRun();
  });

  /** Default the teams to the run's first arena group */
  function applyRun() {
    const r = runs.find((r) => r.dir === dir);
    const m = String(r?.start?.arenas ?? "").match(/(\w+) (\d)v(\d)/);
    if (m) {
      mode = m[1];
      blue = Number(m[2]);
      orange = Number(m[3]);
    }
  }

  const run = $derived(runs.find((r) => r.dir === dir));
  const playJobs = $derived(app.jobs.filter((j) => j.kind === "play"));
  const latest = $derived(playJobs.at(-1));

  async function launch() {
    const args = [dir, "--mode", mode, "--blue", String(blue), "--orange", String(orange), "--speed", String(speed), "--episode-secs", String(episodeSecs), "--reload-secs", String(reloadSecs), "--camera", camera];
    if (greedy) args.push("--greedy");
    if (tickSkip) args.push("--tick-skip", String(tickSkip));
    if (!rewards) args.push("--no-rewards");
    const id = await app.try(() => api.startApp("play", args, `Play ${run?.name ?? dir} (${mode} ${blue}v${orange})`));
    if (id != null) app.started(id);
  }
</script>

<PageHeader title="Play" sub="Watch a checkpoint play in the RocketSim viewer, live. It reloads whenever training saves, so you can watch a run improve." />

<div class="layout">
  <div class="form">
    <label class="col">
      <span class="lbl">Checkpoint</span>
      <select bind:value={dir} onchange={applyRun}>
        {#each runs as r}<option value={r.dir}>{r.name} (iteration {r.snapshots[0]?.iteration ?? "?"})</option>{/each}
      </select>
      {#if !runs.length}<span class="muted small">No saved checkpoints yet.</span>{/if}
    </label>
    <div class="row wrap gap">
      <label class="col">
        <span class="lbl">Mode</span>
        <select bind:value={mode}>{#each MODES as m}<option>{m}</option>{/each}</select>
      </label>
      <label class="col"><span class="lbl blue">Blue cars</span><input type="number" min="0" max="3" bind:value={blue} /></label>
      <label class="col"><span class="lbl orange">Orange cars</span><input type="number" min="0" max="3" bind:value={orange} /></label>
    </div>
    <div class="row wrap gap">
      <label class="col"><span class="lbl">Speed</span><input type="number" min="0.1" max="10" step="0.25" bind:value={speed} /></label>
      <label class="col"><span class="lbl">Tick skip</span><input type="number" min="1" placeholder="from run" value={tickSkip ?? ""} oninput={(e) => (tickSkip = Number((e.target as HTMLInputElement).value) || null)} /></label>
      <label class="col"><span class="lbl">Kickoff every</span><input type="number" min="5" bind:value={episodeSecs} /><span class="faint small">seconds</span></label>
      <label class="col"><span class="lbl">Reload check</span><input type="number" min="1" bind:value={reloadSecs} /><span class="faint small">seconds</span></label>
    </div>
    <label class="col">
      <span class="lbl">Camera</span>
      <select bind:value={camera}>
        <option value="follow1">Follow car 1</option>
        <option value="birds">Bird's eye</option>
        <option value="director">Director</option>
        <option value="auto1">Auto</option>
        <option value="free">Free</option>
      </select>
    </label>
    <label class="row"><input type="checkbox" bind:checked={greedy} />Always take the most likely action (otherwise sample, as in training)</label>
    <label class="row"><input type="checkbox" bind:checked={rewards} />Show each car's rewards in the viewer</label>
    <div class="row">
      <button class="primary" onclick={launch} disabled={!dir || blue + orange === 0}>Watch</button>
      {#if latest && latest.ended == null}<button class="danger" onclick={() => app.killJob(latest.id)}>Stop</button>{/if}
    </div>
    <div class="tips">
      <h3>In the viewer</h3>
      <p class="muted">Press any driving key while following a car to take it over; the policy takes it back 2 s after you let go. The viewer's actions reset to a kickoff, launch the ball up, or drop it onto your car.</p>
      <p class="muted">Tick skip comes from the run's config unless you set it here. It must match training.</p>
    </div>
  </div>

  <div class="output">
    {#if latest}
      <div class="row">
        <JobStatus job={latest} text />
        <span class="grow muted small">{latest.title}</span>
      </div>
      <Console lines={latest.lines} height="calc(100vh - 220px)" empty="Starting… goals and the score are printed here." />
    {:else}
      <div class="placeholder muted">Goals and the score show here while it plays.</div>
    {/if}
  </div>
</div>

<style>
  .layout {
    display: grid;
    grid-template-columns: minmax(22rem, 30rem) 1fr;
    gap: 2.2rem;
    padding: 0 2rem 2rem;
  }
  .form {
    display: flex;
    flex-direction: column;
    gap: 1rem;
  }
  .lbl {
    font-weight: 500;
    color: var(--ink-2);
    font-size: 0.92rem;
  }
  .gap {
    gap: 1rem;
    align-items: flex-start;
  }
  input[type="number"] {
    width: 6.5rem;
  }
  .tips {
    border-top: 1px solid var(--line);
    padding-top: 1rem;
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
  }
  .output {
    display: flex;
    flex-direction: column;
    gap: 0.6rem;
    min-width: 0;
  }
  .placeholder {
    border: 1px dashed var(--line-strong);
    border-radius: var(--r-m);
    padding: 3rem;
    text-align: center;
  }
</style>
