<script lang="ts">
  import { updates } from "../lib/updates.svelte";
  import { bytes } from "../lib/format";
  import Modal from "./Modal.svelte";

  const u = $derived(updates.available!);
  const pct = $derived(updates.progress?.total ? Math.min(100, (100 * updates.progress.done) / updates.progress.total) : null);
</script>

<Modal title="rlf {u.version} is available" onclose={() => !updates.progress && updates.later()} width="34rem">
  <p class="muted">You have {updates.version}. Updating installs the new app and restarts it; then the rlf files are brought up to date. Files you edited are kept, and training that runs keeps running.</p>
  {#if u.body}
    <div class="notes">{u.body}</div>
  {/if}
  {#if updates.progress}
    <div class="bar" role="progressbar" aria-valuenow={pct ?? undefined} aria-valuemin="0" aria-valuemax="100">
      <div class="fill" class:indeterminate={pct == null} style:width={pct == null ? "30%" : `${pct}%`}></div>
    </div>
    <p class="small muted">{pct != null && pct >= 100 ? "Installing…" : `Downloading ${bytes(updates.progress.done)}${updates.progress.total ? ` of ${bytes(updates.progress.total)}` : ""}`}</p>
  {/if}
  {#if updates.error}<p class="err">The update failed: {updates.error}</p>{/if}
  {#snippet actions()}
    <button class="ghost" onclick={() => updates.later()} disabled={!!updates.progress}>Later</button>
    <button class="primary" onclick={() => updates.install()} disabled={!!updates.progress}>{updates.error ? "Try again" : "Update now"}</button>
  {/snippet}
</Modal>

<style>
  .notes {
    white-space: pre-wrap;
    background: var(--sunken);
    border: 1px solid var(--line);
    border-radius: var(--r-s);
    padding: 0.7rem 0.9rem;
    max-height: 16rem;
    overflow: auto;
    font-size: 0.92rem;
  }
  .bar {
    height: 6px;
    background: var(--sunken);
    border-radius: 3px;
    overflow: hidden;
  }
  .fill {
    height: 100%;
    background: var(--turf);
    transition: width 0.2s;
  }
  .fill.indeterminate {
    animation: slide 1.2s ease-in-out infinite;
  }
  @keyframes slide {
    from {
      transform: translateX(-100%);
    }
    to {
      transform: translateX(340%);
    }
  }
  .err {
    color: var(--red);
  }
</style>
