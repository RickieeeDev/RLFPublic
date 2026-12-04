<script lang="ts">
  import type { Snippet } from "svelte";

  interface Props {
    title: string;
    onclose: () => void;
    children: Snippet;
    actions?: Snippet;
    width?: string;
  }

  let { title, onclose, children, actions, width = "30rem" }: Props = $props();
  let dialog: HTMLDialogElement;

  $effect(() => {
    dialog.showModal();
  });
</script>

<dialog bind:this={dialog} style:width oncancel={(e) => { e.preventDefault(); onclose(); }}>
  <header><h2>{title}</h2></header>
  <div class="body">{@render children()}</div>
  {#if actions}<footer>{@render actions()}</footer>{/if}
</dialog>

<style>
  dialog {
    background: var(--surface);
    color: var(--ink);
    border: 1px solid var(--line-strong);
    border-radius: var(--r-m);
    padding: 0;
    max-width: calc(100vw - 2rem);
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.35);
  }
  dialog::backdrop {
    background: rgba(8, 12, 18, 0.55);
  }
  header {
    padding: 1.1rem 1.25rem 0.4rem;
  }
  .body {
    padding: 0.5rem 1.25rem 1rem;
    display: flex;
    flex-direction: column;
    gap: 0.8rem;
  }
  footer {
    display: flex;
    justify-content: flex-end;
    gap: 0.5rem;
    padding: 0.8rem 1.25rem;
    border-top: 1px solid var(--line);
  }
</style>
