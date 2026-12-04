<script lang="ts">
  // The x axis, smoothing and range shared by a page's charts
  import type { XKind } from "./Chart.svelte";

  interface Props {
    xKind: XKind;
    smoothing: number;
    range: number;
  }

  let { xKind = $bindable(), smoothing = $bindable(), range = $bindable() }: Props = $props();
</script>

<div class="controls">
  <label class="row">
    <span class="muted small">X axis</span>
    <select bind:value={xKind}>
      <option value="steps">Steps</option>
      <option value="iteration">Iteration</option>
      <option value="hours">Training time</option>
    </select>
  </label>
  <label class="row">
    <span class="muted small">Range</span>
    <select bind:value={range}>
      <option value={0}>Whole run</option>
      <option value={100}>Last 100 iterations</option>
      <option value={500}>Last 500 iterations</option>
      <option value={2000}>Last 2000 iterations</option>
    </select>
  </label>
  <label class="row smooth">
    <span class="muted small">Smoothing</span>
    <input type="range" min="0" max="0.99" step="0.01" bind:value={smoothing} />
    <span class="num small value">{smoothing.toFixed(2)}</span>
  </label>
</div>

<style>
  .controls {
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem 1.4rem;
    align-items: center;
  }
  .row {
    gap: 0.5rem;
  }
  select {
    padding-top: 0.2rem;
    padding-bottom: 0.2rem;
  }
  .smooth input {
    width: 8rem;
  }
  .value {
    width: 2.2rem;
  }
</style>
