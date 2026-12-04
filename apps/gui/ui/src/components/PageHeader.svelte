<script lang="ts">
  import type { Snippet } from "svelte";

  interface Props {
    title: string;
    sub?: string;
    back?: { label: string; go: () => void };
    actions?: Snippet;
    children?: Snippet;
  }

  let { title, sub, back, actions, children }: Props = $props();
</script>

<header class="page-header">
  <div class="text">
    {#if back}<button class="back ghost small" onclick={back.go}>‹ {back.label}</button>{/if}
    <h1>{title}</h1>
    {#if sub}<p class="muted">{sub}</p>{/if}
    {#if children}{@render children()}{/if}
  </div>
  {#if actions}<div class="actions">{@render actions()}</div>{/if}
</header>

<style>
  .page-header {
    display: flex;
    align-items: flex-end;
    gap: 1rem;
    padding: 1.6rem 2rem 1.1rem;
  }
  .text {
    flex: 1;
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
  }
  .back {
    align-self: flex-start;
    margin-left: -0.55rem;
    color: var(--muted);
  }
  .actions {
    display: flex;
    gap: 0.5rem;
    align-items: center;
  }
</style>
