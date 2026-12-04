<script lang="ts">
  // Program output: follows new lines while scrolled to the bottom, with a line filter
  import { tick } from "svelte";
  import { app } from "../lib/state.svelte";

  // A source location in compiler output: "--> crates/env/src/obs.rs:12:5" (backslashes on Windows)
  const LOCATION = /((?:[\w.-]+[\/\\])*[\w.-]+\.(?:rs|toml|cu|cuh|py|md)):(\d+)(?::(\d+))?/;

  function split(line: string) {
    const m = LOCATION.exec(line);
    if (!m) return null;
    return { before: line.slice(0, m.index), text: m[0], after: line.slice(m.index + m[0].length), path: m[1].replace(/\\/g, "/"), line: Number(m[2]), col: m[3] ? Number(m[3]) : undefined };
  }

  interface Props {
    /** Lines as [seq, stream, text] (jobs) */
    lines?: [number, number, string][];
    /** Or plain text (log files) */
    text?: string;
    /** Rendered lines are capped; the full output stays in memory */
    max?: number;
    height?: string;
    empty?: string;
  }

  let { lines, text, max = 3000, height = "100%", empty = "No output yet" }: Props = $props();

  let box: HTMLPreElement;
  let follow = $state(true);
  let filter = $state("");

  const all = $derived.by(() => {
    if (lines) return lines.map((l) => l[2]);
    return text ? text.split("\n") : [];
  });
  const shown = $derived.by(() => {
    const f = filter.trim().toLowerCase();
    const src = f ? all.filter((l) => l.toLowerCase().includes(f)) : all;
    return src.length > max ? src.slice(src.length - max) : src;
  });
  const hidden = $derived(Math.max(0, (filter ? all.filter((l) => l.toLowerCase().includes(filter.toLowerCase())).length : all.length) - shown.length));

  $effect(() => {
    void shown;
    if (follow) tick().then(() => box && (box.scrollTop = box.scrollHeight));
  });

  function onScroll() {
    follow = box.scrollHeight - box.scrollTop - box.clientHeight < 24;
  }

  function copy() {
    navigator.clipboard.writeText(all.join("\n"));
  }
</script>

<div class="console" style:height>
  <div class="bar">
    <input class="filter" placeholder="Filter lines" bind:value={filter} />
    {#if hidden}<span class="faint small">{hidden} earlier lines not shown</span>{/if}
    <span class="spacer"></span>
    {#if !follow}
      <button class="ghost small" onclick={() => { follow = true; box.scrollTop = box.scrollHeight; }}>Jump to end</button>
    {/if}
    <button class="ghost small" onclick={copy} disabled={!all.length}>Copy all</button>
  </div>
  <pre bind:this={box} onscroll={onScroll}>{#if shown.length}{#each shown as l}{@const m = split(l)}{#if m}{m.before}<button class="loc" title="Open in the code editor" onclick={() => app.go({ page: "code", path: m.path, line: m.line, col: m.col })}>{m.text}</button>{m.after}{:else}{l}{/if}{"\n"}{/each}{:else}<span class="faint">{empty}</span>{/if}</pre>
</div>

<style>
  .console {
    display: flex;
    flex-direction: column;
    min-height: 0;
    background: var(--sunken);
    border: 1px solid var(--line);
    border-radius: var(--r-m);
    overflow: hidden;
  }
  .bar {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.35rem 0.4rem;
    border-bottom: 1px solid var(--line);
  }
  .filter {
    width: 14rem;
    padding: 0.18rem 0.5rem;
    font-size: 0.87rem;
    background: transparent;
  }
  .loc {
    display: inline;
    border: none;
    padding: 0;
    font: inherit;
    color: var(--blue);
    text-decoration: underline;
    text-underline-offset: 2px;
    white-space: inherit;
  }
  pre {
    flex: 1;
    margin: 0;
    padding: 0.6rem 0.8rem;
    overflow: auto;
    font-family: var(--mono);
    font-variant-ligatures: none;
    font-size: 0.8rem;
    line-height: 1.5;
    color: var(--ink-2);
    white-space: pre-wrap;
    word-break: break-all;
    min-height: 0;
  }
</style>
