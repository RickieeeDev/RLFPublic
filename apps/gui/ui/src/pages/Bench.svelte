<script lang="ts">
  import { api } from "../lib/api";
  import { app } from "../lib/state.svelte";
  import { when } from "../lib/format";
  import PageHeader from "../components/PageHeader.svelte";
  import Console from "../components/Console.svelte";
  import JobStatus from "../components/JobStatus.svelte";

  interface Opt {
    key: string;
    label: string;
    default: string;
    choices?: string[];
    hint?: string;
  }
  interface Cmd {
    id: string;
    title: string;
    what: string;
    opts: Opt[];
  }

  // apps/bench: commands and their options (README, Benchmarks)
  const threads: Opt = { key: "threads", label: "Threads", default: "", hint: "empty = all cores" };
  const COMMANDS: Cmd[] = [
    { id: "sim", title: "Physics", what: "Raw RocketSim ticks per second with random controls.", opts: [{ key: "mode", label: "Mode", default: "soccar", choices: ["soccar", "void"] }, { key: "team-size", label: "Team size", default: "1" }, { key: "arenas", label: "Arenas", default: "256" }, { key: "tick-skip", label: "Tick skip", default: "8" }, { key: "seconds", label: "Seconds", default: "10" }, threads] },
    { id: "env", title: "Environment", what: "Full EnvPool steps per second: physics, observations, rewards and resets.", opts: [{ key: "mode", label: "Mode", default: "soccar", choices: ["soccar", "hoops", "heatseeker", "snowday", "dropshot"] }, { key: "team-size", label: "Team size", default: "1" }, { key: "arenas", label: "Arenas", default: "512" }, { key: "seconds", label: "Seconds", default: "6" }, threads] },
    { id: "nn", title: "CPU network", what: "CPU MLP forward, backward and Adam, in samples per second.", opts: [{ key: "batch", label: "Batch", default: "16384" }, { key: "seconds", label: "Seconds", default: "3" }, threads] },
    { id: "gpu", title: "GPU network", what: "GPU MLP forward, and forward + backward + Adam, in samples per second.", opts: [{ key: "batch", label: "Batch", default: "16384" }, { key: "seconds", label: "Seconds", default: "3" }] },
    { id: "contention", title: "Contention", what: "Inference latency while training runs on another stream.", opts: [] },
    { id: "kernels", title: "GEMM kernels", what: "GEMM throughput at the shapes a training minibatch runs.", opts: [{ key: "rows", label: "Rows", default: "32768" }, { key: "shapes", label: "Shapes", default: "", hint: "empty = the training shapes" }] },
    { id: "learner", title: "Learner", what: "Synthetic two-network minibatch replay, with and without per-kernel timing synchronization.", opts: [{ key: "rows", label: "Rows", default: "25600" }, { key: "width", label: "Width", default: "1024" }, { key: "depth", label: "Depth", default: "4" }, { key: "reps", label: "Repetitions", default: "6" }] },
    {
      id: "ppo",
      title: "PPO on CartPole",
      what: "The production trainer on seeded CartPole: interactions and time to the episode-length threshold.",
      opts: [
        { key: "seeds", label: "Seeds", default: "5" },
        { key: "iterations", label: "Iterations", default: "80" },
        { key: "shared", label: "Shared trunk", default: "0", choices: ["0", "1"] },
        { key: "shared-value-coef", label: "Shared value weight", default: "1" },
        { key: "continue-critic", label: "Continue critic", default: "0", choices: ["0", "1"] },
        { key: "fresh-gae", label: "Fresh GAE", default: "0", choices: ["0", "1"] },
        { key: "epochs", label: "Epochs", default: "8" },
        { key: "minibatch", label: "Minibatch", default: "2048" },
        { key: "agents", label: "Agents", default: "64" },
        { key: "steps", label: "Steps", default: "128" },
        { key: "width", label: "Width", default: "64" },
        { key: "depth", label: "Depth", default: "2" },
      ],
    },
    {
      id: "shared",
      title: "Shared vs separate",
      what: "Shared-trunk versus separate actor/critic under the same synchronous reference PPO loop. Not comparable with train's speeds.",
      opts: [
        { key: "shared", label: "Shared trunk", default: "0", choices: ["0", "1"] },
        { key: "env", label: "Environment", default: "cartpole", choices: ["cartpole", "soccar"] },
        { key: "seeds", label: "Seeds", default: "5" },
        { key: "iterations", label: "Iterations", default: "80" },
        { key: "width", label: "Width", default: "64" },
        { key: "depth", label: "Depth", default: "2" },
        { key: "value-coef", label: "Value weight", default: "1" },
        { key: "eval-steps", label: "Eval steps", default: "" },
        { key: "measure-only", label: "Measure only", default: "0", choices: ["0", "1"] },
        { key: "reps", label: "Repetitions", default: "20" },
      ],
    },
  ];

  let cmdId = $state("env");
  let values = $state<Record<string, Record<string, string>>>(Object.fromEntries(COMMANDS.map((c) => [c.id, Object.fromEntries(c.opts.map((o) => [o.key, o.default]))])));
  let shownJob = $state<number | null>(null);

  const cmd = $derived(COMMANDS.find((c) => c.id === cmdId)!);
  const args = $derived.by(() => {
    const a = [cmd.id];
    for (const o of cmd.opts) {
      const v = values[cmd.id][o.key].trim();
      if (v !== "" && v !== o.default) a.push("--" + o.key, v);
    }
    return a;
  });
  const benchJobs = $derived(app.jobs.filter((j) => j.kind === "bench").reverse());
  const shown = $derived(app.job(shownJob) ?? benchJobs[0]);

  async function run() {
    const id = await app.try(() => api.startApp("bench", args, `Bench ${cmd.title.toLowerCase()}`));
    if (id != null) {
      shownJob = id;
      app.started(id);
    }
  }
</script>

<PageHeader title="Benchmarks" sub="Measure each part of the pipeline on this machine. Results show below and stay until you remove them from Jobs." />

<div class="layout">
  <aside>
    <ul>
      {#each COMMANDS as c}
        <li><button class="item" class:sel={c.id === cmdId} onclick={() => (cmdId = c.id)}>{c.title}</button></li>
      {/each}
    </ul>
  </aside>

  <div class="main">
    <h2>{cmd.title}</h2>
    <p class="muted what">{cmd.what}</p>
    {#if cmd.opts.length}
      <div class="opts">
        {#each cmd.opts as o (o.key)}
          <label class="col">
            <span class="lbl">{o.label}</span>
            {#if o.choices}
              <select bind:value={values[cmd.id][o.key]}>{#each o.choices as ch}<option value={ch}>{o.choices.length === 2 && ch === "0" ? "off" : o.choices.length === 2 && ch === "1" ? "on" : ch}</option>{/each}</select>
            {:else}
              <input bind:value={values[cmd.id][o.key]} placeholder={o.default || o.hint || ""} />
            {/if}
          </label>
        {/each}
      </div>
    {/if}
    <div class="row run">
      <button class="primary" onclick={run}>Run benchmark</button>
      <code class="faint">bench {args.join(" ")}</code>
    </div>

    {#if benchJobs.length}
      <div class="row results-head">
        <h3>Results</h3>
        <span class="spacer"></span>
        <select value={shown?.id} onchange={(e) => (shownJob = Number((e.target as HTMLSelectElement).value))} aria-label="Benchmark run">
          {#each benchJobs as j}<option value={j.id}>{j.title}, {when(j.started)}</option>{/each}
        </select>
        {#if shown && shown.ended == null}<button class="danger small" onclick={() => app.killJob(shown.id)}>Stop</button>{/if}
      </div>
      {#if shown}
        <div class="row"><JobStatus job={shown} text /><code class="faint small">{shown.command}</code></div>
        <Console lines={shown.lines} height="calc(100vh - 470px)" />
      {/if}
    {/if}
  </div>
</div>

<style>
  .layout {
    display: grid;
    grid-template-columns: 13rem 1fr;
    gap: 2rem;
    padding: 0 2rem 2rem;
  }
  ul {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .item {
    width: 100%;
    border: none;
    justify-content: flex-start;
    color: var(--ink-2);
  }
  .item.sel {
    background: var(--raised);
    color: var(--ink);
    box-shadow: inset 2px 0 0 var(--ink);
  }
  .main {
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 0.8rem;
  }
  .what {
    max-width: 44rem;
    margin-top: -0.4rem;
  }
  .opts {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(10rem, 1fr));
    gap: 0.9rem 1.2rem;
    max-width: 60rem;
  }
  .lbl {
    font-weight: 500;
    color: var(--ink-2);
    font-size: 0.92rem;
  }
  .run {
    margin-top: 0.4rem;
  }
  .results-head {
    margin-top: 1rem;
  }
</style>
