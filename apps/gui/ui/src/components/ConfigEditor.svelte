<script lang="ts">
  // A training config as a form (every key, with defaults and checks) or as TOML text. Saving
  // keeps the file's comments and layout.
  import { onMount } from "svelte";
  import { api, type ConfigEntry, type Json, type Obj } from "../lib/api";
  import { app } from "../lib/state.svelte";
  import { EPISODES, GENERAL, MODES, PPO, REWARD_SHAPING, REWARDS, WANDB, arenas, summarize, problems, rewardSpec, sectionOf, valueOf, type Field as FieldDef, type Section } from "../lib/schema";
  import { num, si } from "../lib/format";
  import Field from "./Field.svelte";

  interface Props {
    path: string;
    entries: ConfigEntry[];
    onsaved: () => void;
    ontrain: () => void;
  }

  let { path, entries, onsaved, ontrain }: Props = $props();

  let mode = $state<"form" | "text">("form");
  let value = $state<Obj>({});
  let text = $state("");
  let savedText = $state("");
  let savedValue = $state("");
  let parseError = $state<string | null>(null);
  let loaded = $state(false);
  let saving = $state(false);

  async function load() {
    const f = await app.try(() => api.readConfig(path));
    if (!f) return;
    text = savedText = f.text;
    value = f.value ?? {};
    savedValue = JSON.stringify(f.value ?? {});
    parseError = f.error;
    if (f.error) mode = "text";
    loaded = true;
  }

  onMount(() => {
    load();
    app.guard = async () => !dirty || (await app.discard("this config"));
    return () => (app.guard = null);
  });

  const dirty = $derived(loaded && (mode === "form" ? JSON.stringify(value) !== savedValue : text !== savedText));
  const issues = $derived(mode === "form" ? problems(value, entries, path) : []);
  const errors = $derived(issues.filter((p) => p.level === "error"));
  const d = $derived(summarize(value));

  // ---- editing ----
  function set(section: string, key: string, v: Json) {
    if (!section) value[key] = v;
    else {
      if (!value[section] || typeof value[section] !== "object" || Array.isArray(value[section])) value[section] = {};
      (value[section] as Obj)[key] = v;
    }
  }
  function unset(section: string, key: string) {
    if (!section) delete value[key];
    else if (value[section] && typeof value[section] === "object") {
      delete (value[section] as Obj)[key];
      if (!Object.keys(value[section] as Obj).length) delete value[section];
    }
  }
  const isSet = (section: string, key: string) => key in sectionOf(value, section);

  function setArenas(list: { mode: string; blue: number; orange: number; count: number }[]) {
    value.arenas = list.map((a) => ({ mode: a.mode, blue: a.blue, orange: a.orange, count: a.count }));
  }
  function arenaChange(i: number, key: string, v: string | number) {
    const list = arenas(value);
    (list[i] as unknown as Record<string, string | number>)[key] = v;
    setArenas(list);
  }

  function setReward(key: string, weight: number, shaping: [number, number] | null) {
    set("rewards", key, shaping ? [weight, shaping[0], shaping[1]] : weight);
  }

  // ---- modes and saving ----
  async function toText() {
    if (mode === "text") return;
    const t = await app.try(() => api.renderConfig(savedText, value));
    if (t == null) return;
    text = t;
    mode = "text";
  }
  async function toForm() {
    if (mode === "form") return;
    const f = await app.try(() => api.parseConfigText(text));
    if (!f) return;
    if (f.error) {
      parseError = f.error;
      app.toast("Fix the TOML first: " + f.error, "error");
      return;
    }
    parseError = null;
    // Unsaved text edits carry over: the form edits the parsed values, saving renders them over the text
    value = f.value ?? {};
    if (text !== savedText) {
      // Keep the edited text as the base so its comments survive the next save
      savedText = text;
      savedValue = "";
    }
    mode = "form";
  }

  async function save() {
    saving = true;
    const f = await app.try(() => (mode === "form" ? api.writeConfig(path, value) : api.writeConfigText(path, text)), "Saved " + path);
    saving = false;
    if (!f) return;
    text = savedText = f.text;
    value = f.value ?? {};
    savedValue = JSON.stringify(value);
    parseError = null;
    onsaved();
  }

  async function revert() {
    await load();
  }

  async function checkText() {
    const f = await api.parseConfigText(text).catch(() => null);
    parseError = f?.error ?? null;
  }

  let anchor: HTMLElement;
  function jump(id: string) {
    anchor.querySelector(`#sec-${id || "general"}`)?.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  const SECTIONS: [string, string][] = [
    ["general", "General"],
    ["arenas", "Arenas"],
    ["episodes", "Episodes"],
    ["rewards", "Rewards"],
    ["ppo", "PPO"],
    ["wandb", "W&B"],
  ];
</script>

{#snippet sectionFields(sec: Section)}
  {#each sec.groups as g}
    <div class="group">
      <h3>{g.title}</h3>
      <div class="fields">
        {#each g.fields.filter((f: FieldDef) => !f.when || f.when(sectionOf(value, sec.key))) as f (f.key)}
          <Field field={f} value={valueOf(value, sec.key, f)} set={isSet(sec.key, f.key)} onchange={(v) => set(sec.key, f.key, v)} onreset={() => unset(sec.key, f.key)} />
        {/each}
      </div>
    </div>
  {/each}
{/snippet}

<div class="editor" bind:this={anchor}>
  <div class="toolbar">
    <div class="seg" role="tablist">
      <button role="tab" aria-selected={mode === "form"} class:on={mode === "form"} onclick={toForm}>Form</button>
      <button role="tab" aria-selected={mode === "text"} class:on={mode === "text"} onclick={toText}>TOML</button>
    </div>
    {#if mode === "form"}
      <nav class="jump">
        {#each SECTIONS as [id, label]}<button class="ghost small" onclick={() => jump(id === "general" ? "" : id)}>{label}</button>{/each}
      </nav>
    {/if}
    <span class="spacer"></span>
    {#if dirty}<span class="muted small">Unsaved changes</span>{/if}
    <button class="ghost" onclick={revert} disabled={!dirty}>Revert</button>
    <button onclick={save} disabled={!dirty || saving || (mode === "text" && !!parseError)}>Save</button>
    <button class="primary" onclick={ontrain} disabled={dirty || errors.length > 0 || !!parseError} title={dirty ? "Save first" : ""}>Train with this config</button>
  </div>

  {#if mode === "text"}
    <div class="text-mode">
      <textarea bind:value={text} spellcheck="false" oninput={checkText}></textarea>
      {#if parseError}<p class="parse-error">{parseError}</p>{/if}
    </div>
  {:else if loaded}
    <div class="summary">
      <div><span class="num big">{num(d.agents)}</span><span class="muted">agents in {num(d.numArenas)} arenas</span></div>
      <div><span class="num big">{si(d.samples)}</span><span class="muted">samples per iteration</span></div>
      <div><span class="num big">{d.updates}</span><span class="muted">gradient steps per iteration ({d.minibatches} per epoch)</span></div>
      <div><span class="num big">{d.decisionsPerSec.toFixed(1)}</span><span class="muted">decisions per second, {d.gameSecsPerIter.toFixed(1)} game s per iteration</span></div>
    </div>

    {#if issues.length}
      <ul class="issues">
        {#each issues as p}
          <li class={p.level}><span class="dot {p.level === 'error' ? 'fail' : 'warn'}"></span>{p.text}</li>
        {/each}
      </ul>
    {/if}

    <section id="sec-general">
      <h2>General</h2>
      {@render sectionFields(GENERAL)}
    </section>

    <section id="sec-arenas">
      <h2>Arenas</h2>
      <p class="intro">Any mix of modes and team sizes trains together on one policy; the observation tells it which mode it's in.</p>
      <table class="arenas">
        <thead><tr><th>Mode</th><th>Blue</th><th>Orange</th><th>Arenas</th><th class="r">Agents</th><th></th></tr></thead>
        <tbody>
          {#each arenas(value) as a, i}
            <tr>
              <td>
                <select value={a.mode} onchange={(e) => arenaChange(i, "mode", (e.target as HTMLSelectElement).value)}>
                  {#each MODES as m}<option value={m}>{m}</option>{/each}
                </select>
              </td>
              <td><input type="number" min="0" max="3" value={a.blue} oninput={(e) => arenaChange(i, "blue", Number((e.target as HTMLInputElement).value))} /></td>
              <td><input type="number" min="0" max="3" value={a.orange} oninput={(e) => arenaChange(i, "orange", Number((e.target as HTMLInputElement).value))} /></td>
              <td><input class="count" type="number" min="1" value={a.count} oninput={(e) => arenaChange(i, "count", Number((e.target as HTMLInputElement).value))} /></td>
              <td class="r num">{num(a.count * (a.blue + a.orange))}</td>
              <td class="r"><button class="ghost small" onclick={() => setArenas(arenas(value).filter((_, j) => j !== i))}>Remove</button></td>
            </tr>
          {/each}
        </tbody>
      </table>
      <button class="add" onclick={() => setArenas([...arenas(value), { mode: "soccar", blue: 1, orange: 1, count: 1024 }])}>Add arena group</button>
    </section>

    <section id="sec-episodes">
      <h2>Episodes</h2>
      {#if EPISODES.intro}<p class="intro">{EPISODES.intro}</p>{/if}
      {@render sectionFields(EPISODES)}
    </section>

    <section id="sec-rewards">
      <h2>Rewards</h2>
      <p class="intro">Each component's weight multiplies its raw value; 0 turns it off. Team shaping mixes rewards across cars before weighting: r ← (1 − spirit)·r + spirit·mean(team) − opp·mean(opponents).</p>
      <div class="group">
        <h3>Default team shaping</h3>
        <div class="fields">
          {#each REWARD_SHAPING as f (f.key)}
            <Field field={f} value={valueOf(value, "rewards", f)} set={isSet("rewards", f.key)} onchange={(v) => set("rewards", f.key, v)} onreset={() => unset("rewards", f.key)} />
          {/each}
        </div>
      </div>
      <table class="rewards">
        <colgroup><col /><col class="c-weight" /><col class="c-own" /><col class="c-num" /><col class="c-num" /><col class="c-reset" /></colgroup>
        <thead><tr><th>Component</th><th>Weight</th><th class="c">Own shaping</th><th>Spirit</th><th>Opponent</th><th></th></tr></thead>
        <tbody>
          {#each REWARDS as r (r.key)}
            {@const spec = rewardSpec(sectionOf(value, "rewards")[r.key], r.default)}
            {@const on = spec.weight !== 0}
            {@const explicit = isSet("rewards", r.key)}
            <tr class:off={!on} class:has-mods={on && !!r.modifiers}>
              <td>
                <div class="rname" class:explicit>{r.label}</div>
                <div class="help">{r.help}</div>
              </td>
              <td><div class="cell"><input type="number" step="any" value={spec.weight} oninput={(e) => { const n = Number((e.target as HTMLInputElement).value); if (Number.isFinite(n)) setReward(r.key, n, spec.shaping); }} /></div></td>
              <td><div class="cell c"><input type="checkbox" checked={!!spec.shaping} onchange={(e) => setReward(r.key, spec.weight, (e.target as HTMLInputElement).checked ? [0, 0] : null)} aria-label="{r.label}: own team shaping" /></div></td>
              <td><div class="cell">
                {#if spec.shaping}
                  <input type="number" min="0" max="1" step="0.05" value={spec.shaping[0]} oninput={(e) => setReward(r.key, spec.weight, [Number((e.target as HTMLInputElement).value), spec.shaping![1]])} aria-label="{r.label}: team spirit" />
                {:else}<span class="faint">default</span>{/if}
              </div></td>
              <td><div class="cell">
                {#if spec.shaping}
                  <input type="number" min="0" max="1" step="0.05" value={spec.shaping[1]} oninput={(e) => setReward(r.key, spec.weight, [spec.shaping![0], Number((e.target as HTMLInputElement).value)])} aria-label="{r.label}: opponent scale" />
                {:else}<span class="faint">default</span>{/if}
              </div></td>
              <td><div class="cell r">{#if explicit}<button class="ghost small" onclick={() => unset("rewards", r.key)} title="Default weight {r.default}">Use default</button>{/if}</div></td>
            </tr>
            {#if on && r.modifiers}
              <tr class="mods">
                <td colspan="6">
                  <div class="fields mod-fields">
                    {#each r.modifiers as f (f.key)}
                      <Field field={f} value={valueOf(value, "rewards", f)} set={isSet("rewards", f.key)} onchange={(v) => set("rewards", f.key, v)} onreset={() => unset("rewards", f.key)} />
                    {/each}
                  </div>
                </td>
              </tr>
            {/if}
          {/each}
        </tbody>
      </table>
    </section>

    <section id="sec-ppo">
      <h2>PPO</h2>
      {@render sectionFields(PPO)}
    </section>

    <section id="sec-wandb">
      <h2>Weights & Biases</h2>
      {#if WANDB.intro}<p class="intro">{WANDB.intro}</p>{/if}
      {@render sectionFields(WANDB)}
    </section>
  {/if}
</div>

<style>
  .editor {
    display: flex;
    flex-direction: column;
    min-height: 0;
  }
  .toolbar {
    position: sticky;
    top: 0;
    z-index: 5;
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.7rem 0;
    background: var(--bg);
    border-bottom: 1px solid var(--line);
    flex-wrap: wrap;
  }
  .seg {
    display: inline-flex;
    border: 1px solid var(--line-strong);
    border-radius: var(--r-s);
    overflow: hidden;
  }
  .seg button {
    border: none;
    border-radius: 0;
    padding: 0.3rem 0.8rem;
    color: var(--muted);
  }
  .seg button.on {
    background: var(--raised);
    color: var(--ink);
  }
  .jump {
    display: flex;
    gap: 0.1rem;
    margin-left: 0.4rem;
  }
  .summary {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(13rem, 1fr));
    gap: 1rem 2rem;
    padding: 1.2rem 0 0.4rem;
  }
  .summary > div {
    display: flex;
    flex-direction: column;
  }
  .big {
    font-size: 1.7rem;
    font-weight: 600;
    line-height: 1.1;
  }
  .summary .muted {
    font-size: 0.87rem;
  }
  .issues {
    list-style: none;
    padding: 0.7rem 0.9rem;
    margin: 1rem 0 0;
    border: 1px solid var(--line);
    border-radius: var(--r-m);
    background: var(--surface);
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
  }
  .issues li {
    display: flex;
    align-items: baseline;
    gap: 0.6rem;
  }
  .issues .dot {
    transform: translateY(-1px);
  }
  section {
    padding: 1.6rem 0 0.6rem;
    border-bottom: 1px solid var(--line);
    scroll-margin-top: 4rem;
  }
  section:last-child {
    border-bottom: none;
  }
  .intro {
    color: var(--muted);
    margin: 0.3rem 0 0.4rem;
    max-width: 48rem;
  }
  .group {
    margin-top: 1rem;
  }
  .group h3 {
    color: var(--ink-2);
    font-weight: 600;
    margin-bottom: 0.1rem;
  }
  .fields {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(min(100%, 20rem), 1fr));
    column-gap: 2.2rem;
    padding-left: 0.75rem;
  }
  .arenas {
    max-width: 44rem;
    margin-top: 0.6rem;
  }
  .arenas input[type="number"] {
    width: 4.5rem;
  }
  .arenas input.count {
    width: 7rem;
  }
  .arenas td {
    padding: 0.35rem 0.75rem 0.35rem 0;
  }
  .add {
    margin-top: 0.7rem;
  }
  .rewards {
    --row-h: 2.2rem;
    margin-top: 1.2rem;
    table-layout: fixed;
  }
  .rewards .c-weight {
    width: 8.5rem;
  }
  .rewards .c-own {
    width: 7.5rem;
  }
  .rewards .c-num {
    width: 6.5rem;
  }
  .rewards .c-reset {
    width: 7.5rem;
  }
  .rewards th,
  .rewards td {
    vertical-align: top;
    padding: 0.6rem 0.75rem 0.6rem 0;
  }
  .rewards th:last-child,
  .rewards td:last-child {
    padding-right: 0;
  }
  .rewards th.c {
    text-align: center;
  }
  /* each control sits on a line as tall as an input, level with the component name */
  .rewards .cell {
    display: flex;
    align-items: center;
    height: var(--row-h);
  }
  .rewards .cell.c {
    justify-content: center;
  }
  .rewards .cell.r {
    justify-content: flex-end;
  }
  .rewards input[type="number"] {
    width: 100%;
  }
  .rname {
    font-weight: 500;
    min-height: var(--row-h);
    display: flex;
    align-items: center;
  }
  tr.has-mods td {
    border-bottom: none;
  }
  .rname.explicit::before {
    content: "";
    display: inline-block;
    width: 3px;
    height: 0.9rem;
    background: var(--ink-2);
    border-radius: 2px;
    margin: 0 0.45rem -0.1rem -0.75rem;
  }
  .rewards .help {
    color: var(--muted);
    font-size: 0.85rem;
  }
  tr.off .rname {
    color: var(--muted);
  }
  tr.mods td {
    padding-top: 0;
    border-bottom: 1px solid var(--line);
  }
  .mod-fields {
    padding-left: 1.5rem;
    border-left: 2px solid var(--line);
    margin-left: 0.2rem;
  }
  .text-mode {
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
    padding-top: 1rem;
  }
  textarea {
    min-height: calc(100vh - 230px);
    background: var(--sunken);
    padding: 0.9rem 1.1rem;
  }
  .parse-error {
    color: var(--red);
    font-family: var(--mono);
    font-size: 0.85rem;
    white-space: pre-wrap;
  }
</style>
