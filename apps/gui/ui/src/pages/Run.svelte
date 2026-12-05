<script lang="ts">
  import { onDestroy, onMount } from "svelte";
  import { ask } from "@tauri-apps/plugin-dialog";
  import { api, type ConfigFile, type EvalReport, type RunSummary } from "../lib/api";
  import { app } from "../lib/state.svelte";
  import { HistoryFeed, rollingSum, smooth, type Col } from "../lib/history";
  import { metric } from "../lib/metrics";
  import { REWARDS } from "../lib/schema";
  import { ago, bytes, hms, num, pct, si, STATUS_TEXT, when } from "../lib/format";
  import { ink, slot, team } from "../lib/colors";
  import PageHeader from "../components/PageHeader.svelte";
  import Chart, { type SeriesDef, type XKind } from "../components/Chart.svelte";
  import ChartControls from "../components/ChartControls.svelte";
  import Console from "../components/Console.svelte";
  import Modal from "../components/Modal.svelte";

  let { dir, initialTab }: { dir: string; initialTab?: string } = $props();

  const TABS = [
    ["overview", "Overview"],
    ["learning", "Learning"],
    ["rewards", "Rewards"],
    ["speed", "Speed"],
    ["console", "Console"],
    ["checkpoints", "Checkpoints"],
    ["config", "Config"],
    ["notes", "Notes"],
  ] as const;

  let tab = $state<string>(initialTab ?? "overview");
  let run = $state<RunSummary | null>(null);
  let feed = new HistoryFeed(dir, api.runHistory);
  let version = $state(0);
  let logText = $state("");
  let logOffset: number | null = null;
  let config = $state<ConfigFile | null>(null);
  let evals = $state<EvalReport[]>([]);
  let confirmKill = $state(false);

  let xKind = $state<XKind>(loadPref("x", "steps") as XKind);
  let smoothing = $state(Number(loadPref("smooth", "0.85")));
  let range = $state(Number(loadPref("range", "0")));

  function loadPref(k: string, d: string) {
    try {
      return localStorage.getItem("rlf.chart." + k) ?? d;
    } catch {
      return d;
    }
  }
  $effect(() => {
    try {
      localStorage.setItem("rlf.chart.x", xKind);
      localStorage.setItem("rlf.chart.smooth", String(smoothing));
      localStorage.setItem("rlf.chart.range", String(range));
    } catch {}
  });

  const live = $derived(run != null && ["running", "starting", "stopping"].includes(run.status));

  async function refresh() {
    const r = await app.try(() => api.runSummary(dir));
    if (r) run = r;
    if (await feed.poll().catch(() => false)) {
      h = feed.history.clone();
      version++;
    }
    if (tab === "console") await pollLog();
  }

  async function pollLog() {
    const chunk = await api.runLog(dir, logOffset).catch(() => null);
    if (!chunk) return;
    logText = chunk.reset ? chunk.data : logText + chunk.data;
    if (logText.length > 4_000_000) logText = logText.slice(-3_000_000);
    logOffset = chunk.offset;
  }

  let timer: ReturnType<typeof setTimeout>;
  async function loop() {
    await refresh();
    timer = setTimeout(loop, live ? 1500 : 5000);
  }

  onMount(() => {
    loop();
    api.runConfig(dir).then((c) => (config = c)).catch(() => {});
    api.listEvals().then((e) => (evals = e.filter((r) => r.run === dir))).catch(() => {});
  });
  onDestroy(() => clearTimeout(timer));

  $effect(() => {
    if (tab === "console" && logOffset === null) pollLog();
  });

  // ---- chart data ----
  // Replaced (a cheap shallow copy) on every update, so everything reading it refreshes
  let h = $state.raw(feed.history);
  const start = $derived.by(() => {
    void version;
    return range > 0 ? Math.max(0, h.length - range) : 0;
  });
  const x = $derived.by(() => {
    void version;
    const src = xKind === "steps" ? h.steps : xKind === "hours" ? h.hours : h.iteration;
    return src.slice(start);
  });
  function col(key: string): Col {
    void version;
    return h.col(key).slice(start);
  }

  /** One metric, smoothed (with the raw values faint behind) */
  function single(key: string, color: SeriesDef["color"] = ink, label?: string): SeriesDef[] {
    const raw = col(key);
    const name = label ?? metric(key).title;
    if (smoothing <= 0) return [{ label: name, values: raw, color }];
    return [
      { label: name + " (raw)", values: raw, color, faint: true, quiet: true },
      { label: name, values: smooth(raw, smoothing), color },
    ];
  }

  function many(keys: string[], labels?: string[]): SeriesDef[] {
    return keys.map((k, i) => ({ label: labels?.[i] ?? metric(k).title, values: smooth(col(k), smoothing), color: () => slot(i + 2) }));
  }

  const goalWindow = 20;
  const goals = $derived.by((): SeriesDef[] => {
    void version;
    return [
      { label: "Blue", values: rollingSum(col("game/goals_blue"), goalWindow), color: team.blue },
      { label: "Orange", values: rollingSum(col("game/goals_orange"), goalWindow), color: team.orange },
    ];
  });

  const rewardKeys = $derived.by(() => {
    void version;
    const order = REWARDS.map((r) => "reward/" + r.key);
    return h.keys("reward/").sort((a, b) => (order.indexOf(a) + 1 || 99) - (order.indexOf(b) + 1 || 99));
  });
  const rewardLabel = (k: string) => REWARDS.find((r) => "reward/" + r.key === k)?.label ?? metric(k).title;

  // ---- scoreboard ----
  const SCORE_WINDOW = 100;
  const score = $derived.by(() => {
    void version;
    const n = Math.min(SCORE_WINDOW, h.length);
    const sum = (k: string) => h.col(k).slice(-n).reduce<number>((s, v) => s + (v ?? 0), 0);
    return { blue: sum("game/goals_blue"), orange: sum("game/goals_orange"), episodes: sum("game/episodes"), n };
  });
  const lastIter = $derived((run?.last?.iteration as number | undefined) ?? (h.length ? h.iteration[h.length - 1] : null));
  const lastSteps = $derived((run?.last?.total_steps as number | undefined) ?? (h.length ? h.steps[h.length - 1] : null));
  const trainHours = $derived.by(() => {
    void version;
    return h.length ? h.hours[h.length - 1] : 0;
  });
  const startInfo = $derived(run?.start ?? null);
  const configPath = $derived((startInfo?.config as string | undefined) ?? null);

  // ---- actions ----
  async function stop() {
    await app.try(() => api.stopTraining(dir), "Stopping: it saves after this iteration, then exits");
    refresh();
  }
  async function cancelStop() {
    await app.try(() => api.cancelStop(dir), "Stop cancelled");
    refresh();
  }
  async function saveNow() {
    await app.try(() => api.saveNow(dir), "Saving after this iteration");
  }
  async function kill() {
    confirmKill = false;
    await app.try(() => api.killTraining(dir), "Training process ended");
    refresh();
  }
  async function remove() {
    if (!(await ask(`Delete ${dir} with all its snapshots, history and console output? This can't be undone.`, { title: "Delete run", kind: "warning", okLabel: "Delete", cancelLabel: "Cancel" }))) return;
    if ((await app.try(() => api.deleteRun(dir), `Deleted ${dir}`)) === undefined) return;
    app.go({ page: "runs" });
  }
  async function resume() {
    if (!configPath) return;
    const d = await app.try(() => api.startTraining(configPath), "Training started");
    if (d) {
      tab = "console";
      logOffset = null;
      refresh();
    }
  }
</script>

<PageHeader title={run?.name ?? dir.split("/").pop() ?? dir} sub={dir} back={{ label: "Runs", go: () => app.go({ page: "runs" }) }}>
  {#snippet actions()}
    {#if run}
      {#if run.status === "running"}
        <button onclick={saveNow}>Save now</button>
        <button onclick={stop}>Save and stop</button>
        <button class="danger" onclick={() => (confirmKill = true)}>Force quit</button>
      {:else if run.status === "stopping"}
        <button onclick={cancelStop}>Keep training</button>
        <button class="danger" onclick={() => (confirmKill = true)}>Force quit</button>
      {:else if run.status === "starting"}
        <button class="danger" onclick={() => (confirmKill = true)}>Force quit</button>
      {:else if configPath}
        <button class="primary" onclick={resume} title="Runs {configPath}">{run.snapshots.length ? "Resume training" : "Start training"}</button>
      {/if}
      <button onclick={() => app.go({ page: "play", dir })} disabled={!run.snapshots.length}>Watch</button>
      <button onclick={() => app.go({ page: "eval", dir })} disabled={!run.snapshots.length}>Evaluate</button>
      {#if !["running", "stopping", "starting"].includes(run.status)}
        <button class="danger" onclick={remove}>Delete</button>
      {/if}
    {/if}
  {/snippet}
</PageHeader>

<section class="scoreboard" aria-label="Run summary">
  <div class="side blue-side">
    <span class="goals num">{score.blue}</span>
    <span class="team">Blue</span>
  </div>
  <div class="center">
    <div class="status row"><span class="dot {run?.status ?? ''}"></span>{run ? STATUS_TEXT[run.status] : "…"}{#if run?.pid && live}<span class="faint">process {run.pid}</span>{/if}</div>
    <div class="clock num">{si(lastSteps)}<span class="unit">steps</span></div>
    <div class="facts">
      <span><span class="muted">iteration</span> <span class="num">{lastIter ?? "–"}</span></span>
      <span><span class="muted">trained</span> <span class="num">{hms(trainHours * 3600)}</span></span>
      <span><span class="muted">speed</span> <span class="num">{live ? si(h.recent("speed/sps", 5)) + "/s" : "–"}</span></span>
    </div>
    <div class="faint small">goals over the last {score.n} iterations{score.episodes ? `, ${num(score.episodes)} episodes` : ""}</div>
  </div>
  <div class="side orange-side">
    <span class="goals num">{score.orange}</span>
    <span class="team">Orange</span>
  </div>
</section>

<nav class="tabs" aria-label="Run sections">
  {#each TABS as [id, label]}
    <button class="tab" class:active={tab === id} onclick={() => (tab = id)}>
      {label}{#if id === "checkpoints" && run}<span class="faint num"> {run.snapshots.length}</span>{/if}
    </button>
  {/each}
  {#if ["overview", "learning", "rewards", "speed"].includes(tab)}
    <span class="spacer"></span>
    <ChartControls bind:xKind bind:smoothing bind:range />
  {/if}
</nav>

<div class="content">
  {#if ["overview", "learning", "rewards", "speed"].includes(tab) && run && !run.has_history}
    <div class="empty">
      <h2>No history for this run</h2>
      <p class="muted">Charts come from <code>metrics.jsonl</code>, which the train app writes since this GUI was added. Runs trained before that only have checkpoints; resume one to start its history.</p>
    </div>
  {:else if tab === "overview"}
    <div class="grid">
      <Chart title="Blue team return" {x} {xKind} series={single("game/blue_return", team.blue)} yFormat={metric("game/blue_return").fmt} />
      <Chart title="Goals" note="per {goalWindow} iterations" {x} {xKind} series={goals} />
      <Chart title="Episode length" note="game seconds" {x} {xKind} series={single("game/episode_length_s")} yFormat={metric("game/episode_length_s").fmt} />
      <Chart title="Entropy" note="max ln 90 ≈ 4.50" {x} {xKind} series={single("learn/entropy")} yFormat={metric("learn/entropy").fmt} />
      <Chart title="Explained variance" note="1 = perfect" {x} {xKind} series={single("learn/explained_variance")} yFormat={metric("learn/explained_variance").fmt} />
      <Chart title="Steps per second" {x} {xKind} series={single("speed/sps")} yFormat={si} />
    </div>
  {:else if tab === "learning"}
    <div class="grid">
      <Chart title="Approx KL" {x} {xKind} series={single("learn/approx_kl")} yFormat={metric("learn/approx_kl").fmt} />
      <Chart title="Clip fraction" {x} {xKind} series={single("learn/clip_fraction")} yFormat={(v) => pct(v)} />
      <Chart title="Policy loss" {x} {xKind} series={single("learn/policy_loss")} />
      <Chart title="Value loss" {x} {xKind} series={single("learn/value_loss")} />
      <Chart title="Gradient norm" note="before clipping" {x} {xKind} series={many(["learn/policy_grad_norm", "learn/value_grad_norm"])} />
      <Chart title="Policy learning rate" {x} {xKind} series={[{ label: "Policy learning rate", values: col("learn/policy_lr"), color: ink }]} yFormat={(v) => v.toExponential(1)} />
      <Chart title="KL stops" note="share of iterations, smoothed" {x} {xKind} series={[{ label: "KL stops", values: smooth(col("learn/kl_stopped"), Math.max(smoothing, 0.8)), color: ink }]} yFormat={(v) => pct(v, 0)} yRange={[0, 1]} />
      <Chart title="Minibatch updates" note="per iteration" {x} {xKind} series={many(["learn/policy_minibatches", "learn/value_minibatches"])} />
      <Chart title="Mean return" note="0 by construction when every reward is zero-sum" {x} {xKind} series={single("game/mean_return")} />
      <Chart title="Episodes" note="finished per iteration" {x} {xKind} series={single("game/episodes")} />
    </div>
  {:else if tab === "rewards"}
    {#if !rewardKeys.length}
      <p class="muted">No reward components logged yet.</p>
    {:else}
      <table class="reward-table">
        <thead><tr><th>Component</th><th class="r">Latest</th><th class="r">Mean, last 100</th><th class="r">Mean, whole run</th></tr></thead>
        <tbody>
          {#each rewardKeys as k}
            <tr>
              <td>{rewardLabel(k)}</td>
              <td class="r num">{num(h.latest(k), { sign: true })}</td>
              <td class="r num">{num(h.recent(k, 100), { sign: true })}</td>
              <td class="r num">{num(h.total(k) / Math.max(1, h.col(k).filter((v) => v != null).length), { sign: true })}</td>
            </tr>
          {/each}
        </tbody>
      </table>
      <p class="muted small caption">Mean raw value per step, before weights and team shaping.</p>
      <div class="grid small-multiples">
        {#each rewardKeys as k (k)}
          <Chart title={rewardLabel(k)} {x} {xKind} height={150} series={single(k, ink, rewardLabel(k))} yFormat={(v) => num(v, { sign: true })} />
        {/each}
      </div>
    {/if}
  {:else if tab === "speed"}
    <div class="grid">
      <Chart title="Steps per second" note="collection and training overlap" {x} {xKind} series={many(["speed/sps", "speed/collect_sps", "speed/train_sps"], ["Overall", "Collection", "Training"])} yFormat={si} />
      <Chart title="Time per iteration" {x} {xKind} series={many(["time/iteration_s", "time/collect_s", "time/train_s"], ["Iteration", "Collection", "Training"])} yFormat={metric("time/iteration_s").fmt} />
      <Chart title="Collection time" note="physics and inference run pipelined" {x} {xKind} series={many(["time/collect_env_s", "time/collect_inference_s"], ["Physics", "Inference"])} yFormat={metric("time/iteration_s").fmt} />
    </div>
    {#if h.length}
      {@const c = h.recent("time/collect_s", 20) ?? 0}
      {@const t = h.recent("time/train_s", 20) ?? 0}
      <p class="muted verdict">Over the last 20 iterations this run is <strong>{c >= t ? "collection-bound" : "training-bound"}</strong>: collection takes {c.toFixed(2)} s and training {t.toFixed(2)} s per iteration.</p>
    {/if}
  {:else if tab === "console"}
    {#if run && !run.has_log}
      <div class="empty">
        <h2>No console output here</h2>
        <p class="muted">Runs started from this app write their output to <code>train.log</code> in the checkpoint folder. This one was started elsewhere; its notes are under Notes.</p>
      </div>
    {:else}
      <Console text={logText} height="calc(100vh - 360px)" />
    {/if}
  {:else if tab === "checkpoints"}
    {#if run}
      <div class="row head-row">
        <h2>Snapshots</h2>
        <span class="spacer"></span>
        <button onclick={() => api.reveal(run!.dir).catch(app.error.bind(app))}>Show folder</button>
      </div>
      {#if !run.snapshots.length}
        <p class="muted">No checkpoint saved yet. The first one comes after {startInfo ? "the first save interval" : "training starts"}.</p>
      {:else}
        <table>
          <thead><tr><th>Snapshot</th><th class="r">Iteration</th><th class="r">Size</th><th class="r">Saved</th><th></th></tr></thead>
          <tbody>
            {#each run.snapshots as s}
              <tr>
                <td><code>{s.name}</code></td>
                <td class="r num">{s.iteration ?? "–"}</td>
                <td class="r num">{bytes(s.bytes)}</td>
                <td class="r">{when(s.modified)}</td>
                <td class="r">{#if s.latest}<span class="latest">latest</span>{/if}</td>
              </tr>
            {/each}
          </tbody>
        </table>
        <p class="muted small caption">The train app keeps the newest two. Play, eval and the bot load the latest.</p>
      {/if}
      <div class="row head-row">
        <h2>Evaluations</h2>
        <span class="spacer"></span>
        <button onclick={() => app.go({ page: "eval", dir })} disabled={!run.snapshots.length}>Evaluate</button>
      </div>
      {#if !evals.length}
        <p class="muted">No evaluations of this run yet.</p>
      {:else}
        <table>
          <thead><tr><th>Opponent</th><th class="r">Games</th><th class="r">W – D – L</th><th class="r">Score</th><th class="r">Goals</th><th class="r">When</th></tr></thead>
          <tbody>
            {#each evals as e}
              {@const s = (e.report?.summary ?? {}) as Record<string, number>}
              {@const opp = (e.report?.opponent ?? {}) as Record<string, string>}
              <tr>
                <td>{opp.source ?? "?"}</td>
                <td class="r num">{s.games ?? "–"}</td>
                <td class="r num">{s.wins} – {s.draws} – {s.losses}</td>
                <td class="r num">{pct(s.score)}</td>
                <td class="r num">{s.goals_for} – {s.goals_against}</td>
                <td class="r">{when(e.modified)}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      {/if}
    {/if}
  {:else if tab === "config"}
    {#if config}
      <div class="row head-row">
        <p class="muted grow">The config this run last started with (<code>train_config.toml</code>, copied by the train app).</p>
        {#if configPath}<button onclick={() => app.go({ page: "configs", path: configPath! })}>Open {configPath}</button>{/if}
      </div>
      <pre class="config">{config.text}</pre>
    {:else}
      <p class="muted">No copy of the config in this folder yet.</p>
    {/if}
  {:else if tab === "notes"}
    {#if startInfo}
      <h2>Last start</h2>
      <dl class="facts-list">
        <dt>Started</dt><dd>{when(startInfo.time as number)} ({ago(startInfo.time as number)})</dd>
        <dt>Config</dt><dd><code>{startInfo.config}</code></dd>
        <dt>GPU</dt><dd>{startInfo.gpu}</dd>
        <dt>Arenas</dt><dd>{startInfo.arenas} ({num(startInfo.num_arenas as number)} arenas, {num(startInfo.agents as number)} agents)</dd>
        <dt>Networks</dt><dd>{startInfo.shared_network ? "Shared trunk" : "Separate"}: policy {JSON.stringify(startInfo.policy_dims)}, value {JSON.stringify(startInfo.value_dims)}</dd>
        <dt>Rollout</dt><dd>{si(startInfo.steps_per_iter as number)} steps per iteration, {startInfo.epochs} epochs, overlap {startInfo.overlap ? "on" : "off"}</dd>
        <dt>Observations</dt><dd>{startInfo.obs_dim} values, {startInfo.actions} actions, tick skip {startInfo.tick_skip}</dd>
        <dt>Seed</dt><dd><span class="num">{startInfo.seed}</span> ({startInfo.seed_kind})</dd>
        <dt>Began at</dt><dd>{startInfo.resumed ? `iteration ${startInfo.iteration} (resumed, ${si(startInfo.total_steps as number)} steps)` : "a new run"}</dd>
      </dl>
    {/if}
    <h2>Notes</h2>
    {#if !h.notes.length}
      <p class="muted">The train app hasn't noted anything.</p>
    {:else}
      <ul class="notes">
        {#each [...h.notes].reverse().slice(0, 300) as n}
          <li><span class="faint num">{when(n.time)}</span> {n.text}</li>
        {/each}
      </ul>
    {/if}
    {#if h.starts.length > 1}
      <p class="muted small caption">This run was started {h.starts.length} times.</p>
    {/if}
  {/if}
</div>

{#if confirmKill}
  <Modal title="Force quit training?" onclose={() => (confirmKill = false)}>
    <p>The process ends right away, without saving. Progress since the last checkpoint{run?.snapshots[0]?.iteration != null ? ` (iteration ${run.snapshots[0].iteration})` : ""} is lost.</p>
    <p class="muted">Save and stop finishes the current iteration and saves first.</p>
    {#snippet actions()}
      <button class="ghost" onclick={() => (confirmKill = false)}>Cancel</button>
      <button class="danger" onclick={kill}>Force quit</button>
    {/snippet}
  </Modal>
{/if}

<style>
  /* The scoreboard: the run's one loud element */
  .scoreboard {
    display: grid;
    grid-template-columns: 1fr minmax(18rem, 1.4fr) 1fr;
    margin: 0 2rem;
    border: 1px solid var(--line);
    border-radius: var(--r-m);
    background: var(--surface);
    overflow: hidden;
  }
  .side {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 1rem 1.6rem;
  }
  .blue-side {
    background: linear-gradient(90deg, var(--blue-soft), transparent);
    border-left: 4px solid var(--blue);
  }
  .orange-side {
    flex-direction: row-reverse;
    background: linear-gradient(270deg, var(--orange-soft), transparent);
    border-right: 4px solid var(--orange);
  }
  .goals {
    font-size: 3.4rem;
    font-weight: 700;
    line-height: 1;
  }
  .blue-side .goals {
    color: var(--blue);
  }
  .orange-side .goals {
    color: var(--orange);
  }
  .team {
    font-family: var(--display);
    font-size: 1.05rem;
    color: var(--ink-2);
  }
  .center {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 0.2rem;
    padding: 0.9rem 1rem;
    border-left: 1px solid var(--line);
    border-right: 1px solid var(--line);
    text-align: center;
  }
  .status {
    gap: 0.5rem;
    font-size: 0.92rem;
    color: var(--ink-2);
  }
  .clock {
    font-size: 2.1rem;
    font-weight: 600;
    line-height: 1.1;
  }
  .unit {
    font-size: 0.95rem;
    color: var(--muted);
    margin-left: 0.35rem;
    font-weight: 500;
  }
  .facts {
    display: flex;
    gap: 1.2rem;
    font-size: 0.93rem;
  }
  .tabs {
    display: flex;
    align-items: center;
    gap: 0.2rem;
    margin: 1.2rem 2rem 0;
    border-bottom: 1px solid var(--line);
    flex-wrap: wrap;
    padding-bottom: 0.4rem;
  }
  .tab {
    border: none;
    color: var(--muted);
    padding: 0.4rem 0.75rem;
    border-radius: var(--r-s);
  }
  .tab.active {
    color: var(--ink);
    background: var(--raised);
  }
  .content {
    padding: 1.2rem 2rem 2rem;
  }
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(min(100%, 30rem), 1fr));
    gap: 1.6rem 1.8rem;
  }
  .small-multiples {
    grid-template-columns: repeat(auto-fill, minmax(min(100%, 22rem), 1fr));
    margin-top: 1.4rem;
  }
  .reward-table {
    max-width: 44rem;
  }
  .caption {
    margin-top: 0.5rem;
  }
  .verdict {
    margin-top: 1.4rem;
  }
  .empty {
    padding: 2rem 0;
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
    max-width: 40rem;
  }
  .head-row {
    margin: 0.4rem 0 0.6rem;
  }
  .head-row + table {
    margin-bottom: 0.4rem;
  }
  h2 {
    margin-top: 0.8rem;
  }
  .latest {
    color: var(--turf);
    font-size: 0.87rem;
  }
  pre.config {
    background: var(--sunken);
    border: 1px solid var(--line);
    border-radius: var(--r-m);
    padding: 1rem 1.2rem;
    font-family: var(--mono);
    font-size: 0.82rem;
    line-height: 1.55;
    overflow: auto;
    color: var(--ink-2);
  }
  .facts-list {
    display: grid;
    grid-template-columns: 8rem 1fr;
    gap: 0.4rem 1rem;
    margin: 0.6rem 0 1.4rem;
  }
  .facts-list dt {
    color: var(--muted);
  }
  .facts-list dd {
    margin: 0;
  }
  .notes {
    list-style: none;
    padding: 0;
    margin: 0.6rem 0;
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
  }
  .notes .faint {
    margin-right: 0.6rem;
    font-size: 0.85rem;
  }
</style>
