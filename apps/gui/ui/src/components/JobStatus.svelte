<script lang="ts">
  import type { Job } from "../lib/state.svelte";

  let { job, text = false }: { job: Job; text?: boolean } = $props();

  const state = $derived(job.ended == null ? "running" : job.killed ? "stopped" : job.exit === 0 ? "done" : "failed");
  const label = $derived({ running: "Running", stopped: "Stopped", done: "Done", failed: `Failed (exit ${job.exit ?? "?"})` }[state]);
  const dot = $derived({ running: "running", stopped: "", done: "ok", failed: "fail" }[state]);
</script>

<span class="row status" title={label}>
  <span class="dot {dot}"></span>
  {#if text}<span>{label}</span>{/if}
</span>

<style>
  .status {
    gap: 0.45rem;
  }
</style>
