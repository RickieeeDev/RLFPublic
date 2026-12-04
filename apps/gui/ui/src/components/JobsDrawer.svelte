<script lang="ts">
  // Everything started from the GUI besides training: its output, and stopping it
  import { app } from "../lib/state.svelte";
  import { hms } from "../lib/format";
  import Console from "./Console.svelte";
  import JobStatus from "./JobStatus.svelte";

  let height = $state(Math.round(window.innerHeight * 0.38));

  const current = $derived(app.job(app.drawerJob) ?? app.jobs.at(-1));

  function drag(e: PointerEvent) {
    const start = e.clientY;
    const h0 = height;
    const move = (ev: PointerEvent) => (height = Math.min(window.innerHeight - 120, Math.max(160, h0 + start - ev.clientY)));
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  }
</script>

<section class="drawer" style:height="{height}px">
  <!-- svelte-ignore a11y_no_static_element_interactions -->
  <div class="handle" onpointerdown={drag}></div>
  <div class="inner">
    <aside>
      <div class="row head">
        <h3>Jobs</h3>
        <span class="spacer"></span>
        <button class="ghost small" onclick={() => (app.drawerOpen = false)}>Hide</button>
      </div>
      {#if !app.jobs.length}
        <p class="muted small pad">Play, evaluations, benchmarks and builds show their output here.</p>
      {/if}
      <ul>
        {#each [...app.jobs].reverse() as j (j.id)}
          <li>
            <button class="job" class:sel={current?.id === j.id} onclick={() => (app.drawerJob = j.id)}>
              <JobStatus job={j} />
              <span class="grow name">{j.title}</span>
              <span class="faint small num">{hms((j.ended ?? Date.now() / 1000) - j.started)}</span>
            </button>
          </li>
        {/each}
      </ul>
    </aside>
    <div class="out">
      {#if current}
        <div class="row cmd">
          <code class="grow">{current.command}</code>
          {#if current.ended == null}
            <button class="danger small" onclick={() => app.killJob(current.id)}>Stop</button>
          {:else}
            <button class="ghost small" onclick={() => app.removeJob(current.id)}>Remove</button>
          {/if}
        </div>
        <Console lines={current.lines} />
      {/if}
    </div>
  </div>
</section>

<style>
  .drawer {
    position: relative;
    border-top: 1px solid var(--line-strong);
    background: var(--surface);
    flex: none;
  }
  .handle {
    position: absolute;
    top: -4px;
    left: 0;
    right: 0;
    height: 8px;
    cursor: ns-resize;
    z-index: 2;
  }
  .inner {
    display: grid;
    grid-template-columns: 17rem 1fr;
    height: 100%;
  }
  aside {
    border-right: 1px solid var(--line);
    overflow: auto;
    padding: 0.6rem 0.5rem;
  }
  .head {
    padding: 0 0.3rem 0.4rem;
  }
  .pad {
    padding: 0.3rem;
  }
  ul {
    list-style: none;
    margin: 0;
    padding: 0;
  }
  .job {
    width: 100%;
    border: none;
    padding: 0.4rem 0.45rem;
    justify-content: flex-start;
    text-align: left;
  }
  .job.sel {
    background: var(--raised);
  }
  .name {
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .out {
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
    padding: 0.6rem;
    min-width: 0;
    min-height: 0;
  }
  .out :global(.console) {
    flex: 1;
  }
  .cmd code {
    color: var(--muted);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
</style>
