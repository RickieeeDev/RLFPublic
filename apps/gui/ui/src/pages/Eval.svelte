<script lang="ts">
  import { onMount } from "svelte";
  import { api, type EvalReport, type Obj, type RunSummary } from "../lib/api";
  import { app } from "../lib/state.svelte";
  import { pct, si, when } from "../lib/format";
  import PageHeader from "../components/PageHeader.svelte";
  import Console from "../components/Console.svelte";
  import JobStatus from "../components/JobStatus.svelte";

  let { initial }: { initial?: string } = $props();

  let runs = $state<RunSummary[]>([]);
  let reports = $state<EvalReport[]>([]);
  let candidate = $state(initial ?? "");
  let opponent = $state("random");
  let pairs = $state(64);
  let seconds = $state(60);
  let tickSkip = $state(6);
  let seed = $state(1);
  let starts = $state("mixed");
  let noTouch = $state(10);
  let greedy = $state(false);
  let open = $state<string | null>(null);

  async function loadReports() {
    reports = (await app.try(() => api.listEvals())) ?? [];
  }

  onMount(async () => {
    runs = ((await app.try(() => api.listRuns())) ?? []).filter((r) => r.snapshots.length);
    if (!candidate && runs.length) candidate = runs[0].dir;
    useRunTickSkip();
    loadReports();
  });

  function useRunTickSkip() {
    const t = runs.find((r) => r.dir === candidate)?.start?.tick_skip;
    if (typeof t === "number") tickSkip = t;
  }

  const evalJobs = $derived(app.jobs.filter((j) => j.kind === "eval"));
  const latest = $derived(evalJobs.at(-1));
  let reloadedFor = 0;
  $effect(() => {
    // A finished evaluation wrote a report
    if (latest?.ended != null && reloadedFor !== latest.id) {
      reloadedFor = latest.id;
      loadReports();
    }
  });

  const name = (dir: string) => runs.find((r) => r.dir === dir)?.name ?? dir;

  async function start() {
    const args = [candidate, opponent, "--pairs", String(pairs), "--seconds", String(seconds), "--tick-skip", String(tickSkip), "--seed", String(seed), "--starts", starts, "--no-touch-seconds", String(noTouch)];
    if (greedy) args.push("--greedy");
    const id = await app.try(() => api.startApp("eval", args, `Evaluate ${name(candidate)} vs ${opponent === "random" ? "random" : name(opponent)}`));
    if (id != null) app.started(id);
  }

  function sideStats(r: Obj) {
    const games = (r.games ?? []) as Obj[];
    const by = (side: string) => {
      const g = games.filter((x) => x.candidate_side === side);
      const w = g.filter((x) => (x.candidate_goals as number) > (x.opponent_goals as number)).length;
      const l = g.filter((x) => (x.candidate_goals as number) < (x.opponent_goals as number)).length;
      return { n: g.length, w, l, d: g.length - w - l };
    };
    return { blue: by("blue"), orange: by("orange") };
  }
</script>

<PageHeader title="Evaluate" sub="Frozen checkpoints play paired 1v1 soccar games: each pair plays the same seeded start twice with sides swapped." />

<div class="layout">
  <div class="form">
    <label class="col">
      <span class="lbl">Candidate</span>
      <select bind:value={candidate} onchange={useRunTickSkip}>
        {#each runs as r}<option value={r.dir}>{r.name} (iteration {r.snapshots[0]?.iteration ?? "?"})</option>{/each}
      </select>
    </label>
    <label class="col">
      <span class="lbl">Opponent</span>
      <select bind:value={opponent}>
        <option value="random">Random actions</option>
        {#each runs.filter((r) => r.dir !== candidate) as r}<option value={r.dir}>{r.name} (iteration {r.snapshots[0]?.iteration ?? "?"})</option>{/each}
      </select>
    </label>
    <div class="row wrap gap">
      <label class="col"><span class="lbl">Pairs</span><input type="number" min="1" bind:value={pairs} /><span class="faint small">{pairs * 2} games</span></label>
      <label class="col"><span class="lbl">Game length</span><input type="number" min="1" bind:value={seconds} /><span class="faint small">seconds</span></label>
      <label class="col"><span class="lbl">Tick skip</span><input type="number" min="1" bind:value={tickSkip} /><span class="faint small">as trained</span></label>
    </div>
    <div class="row wrap gap">
      <label class="col">
        <span class="lbl">Starts</span>
        <select bind:value={starts}>
          <option value="mixed">Kickoffs and random</option>
          <option value="kickoff">Kickoffs</option>
          <option value="random">Random field</option>
        </select>
      </label>
      <label class="col"><span class="lbl">No-touch reset</span><input type="number" min="0" bind:value={noTouch} /><span class="faint small">seconds, 0 = off</span></label>
      <label class="col"><span class="lbl">Seed</span><input type="number" min="0" bind:value={seed} /></label>
    </div>
    <label class="row"><input type="checkbox" bind:checked={greedy} />Most likely actions instead of sampling</label>
    <div class="row">
      <button class="primary" onclick={start} disabled={!candidate || (latest != null && latest.ended == null)}>Run evaluation</button>
      {#if latest && latest.ended == null}<button class="danger" onclick={() => app.killJob(latest.id)}>Stop</button>{/if}
    </div>
    {#if latest}
      <div class="row"><JobStatus job={latest} text /><span class="muted small grow">{latest.title}</span></div>
      <Console lines={latest.lines} height="16rem" />
    {/if}
  </div>

  <div class="reports">
    <h2>Reports</h2>
    {#if !reports.length}
      <p class="muted">No evaluations yet. Reports are saved in the candidate's checkpoint folder, under evals/.</p>
    {:else}
      <table>
        <thead>
          <tr><th>Candidate</th><th>Opponent</th><th class="r">Games</th><th class="r">W – D – L</th><th class="r">Win rate</th><th class="r">Score</th><th class="r">Goals</th><th class="r">When</th></tr>
        </thead>
        <tbody>
          {#each reports as e (e.path)}
            {@const r = e.report ?? {}}
            {@const s = (r.summary ?? {}) as Record<string, number>}
            {@const c = (r.candidate ?? {}) as Obj}
            {@const o = (r.opponent ?? {}) as Obj}
            <tr class="rep" onclick={() => (open = open === e.path ? null : e.path)}>
              <td>{name(e.run)}{#if c.iteration != null}<span class="faint small it">iteration {c.iteration}</span>{/if}</td>
              <td>{o.source === "random" ? "Random" : String(o.source ?? "?").split(/[\\/]/).filter(Boolean).pop()}{#if o.iteration != null}<span class="faint small it">iteration {o.iteration}</span>{/if}</td>
              <td class="r num">{s.games ?? "–"}</td>
              <td class="r num">{s.wins} – {s.draws} – {s.losses}</td>
              <td class="r num">{pct(s.win_rate)}</td>
              <td class="r num strong">{pct(s.score)}</td>
              <td class="r num">{s.goals_for} – {s.goals_against}</td>
              <td class="r muted">{when(e.modified)}</td>
            </tr>
            {#if open === e.path}
              {@const p = (r.protocol ?? {}) as Obj}
              {@const sides = sideStats(r)}
              <tr class="detail">
                <td colspan="8">
                  {#if e.error}<p class="bad">{e.error}</p>{/if}
                  <dl>
                    <dt>As blue</dt><dd class="num">{sides.blue.w} – {sides.blue.d} – {sides.blue.l} of {sides.blue.n}</dd>
                    <dt>As orange</dt><dd class="num">{sides.orange.w} – {sides.orange.d} – {sides.orange.l} of {sides.orange.n}</dd>
                    <dt>Protocol</dt><dd>{p.pairs} pairs, {p.decisions_per_game} decisions per game ({p.nominal_game_seconds} s at tick skip {p.tick_skip}), starts {p.starts}, {p.policy_actions} actions, seed {p.seed}</dd>
                    <dt>Candidate</dt><dd><code>{c.source}</code>{#if c.training_steps != null}, {si(c.training_steps as number)} steps{/if}</dd>
                    <dt>Opponent</dt><dd><code>{o.source}</code>{#if o.training_steps != null}, {si(o.training_steps as number)} steps{/if}</dd>
                    <dt>Took</dt><dd>{(r.elapsed_seconds as number)?.toFixed(1)} s</dd>
                    <dt>Report</dt><dd><button class="ghost small" onclick={() => api.reveal(e.path).catch(app.error.bind(app))}>{e.path}</button></dd>
                  </dl>
                  <p class="muted small">Score counts a draw as half a win; it is not the win rate.</p>
                </td>
              </tr>
            {/if}
          {/each}
        </tbody>
      </table>
    {/if}
  </div>
</div>

<style>
  .layout {
    display: grid;
    grid-template-columns: minmax(22rem, 30rem) 1fr;
    gap: 2.2rem;
    padding: 0 2rem 2rem;
    align-items: start;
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
  .reports {
    min-width: 0;
  }
  .reports table {
    margin-top: 0.6rem;
  }
  .rep {
    cursor: pointer;
  }
  .rep:hover td {
    background: var(--surface);
  }
  .it {
    margin-left: 0.45rem;
  }
  .strong {
    font-weight: 600;
  }
  .detail td {
    background: var(--surface);
  }
  dl {
    display: grid;
    grid-template-columns: 7rem 1fr;
    gap: 0.35rem 1rem;
    margin: 0.3rem 0 0.6rem;
  }
  dt {
    color: var(--muted);
  }
  dd {
    margin: 0;
  }
  .bad {
    color: var(--red);
  }
</style>
