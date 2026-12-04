<script lang="ts">
  import { onMount } from "svelte";
  import { api, type ConfigEntry } from "../lib/api";
  import { app } from "../lib/state.svelte";
  import { ago } from "../lib/format";
  import PageHeader from "../components/PageHeader.svelte";
  import ConfigEditor from "../components/ConfigEditor.svelte";
  import Modal from "../components/Modal.svelte";
  import StartTraining from "../components/StartTraining.svelte";

  let { initial }: { initial?: string } = $props();

  let entries = $state<ConfigEntry[]>([]);
  let current = $state<string | null>(null);
  let creating = $state<{ name: string; from: string } | null>(null);
  let renaming = $state<string | null>(null);
  let training = $state(false);

  async function load() {
    entries = (await app.try(() => api.listConfigs())) ?? [];
    if (!current || !entries.some((e) => e.path === current)) current = entries.find((e) => e.path === initial?.replace(/\\/g, "/"))?.path ?? entries[0]?.path ?? null;
  }

  onMount(load);

  async function pick(path: string) {
    if (path === current) return;
    if (app.guard && !(await app.guard())) return;
    current = path;
  }

  async function create() {
    if (!creating) return;
    const p = await app.try(() => api.createConfig(creating!.name, creating!.from || null), "Created");
    if (p) {
      creating = null;
      app.guard = null;
      await load();
      current = p;
    }
  }

  async function rename() {
    if (!current || renaming == null) return;
    const p = await app.try(() => api.renameConfig(current!, renaming!), "Renamed");
    if (p) {
      renaming = null;
      await load();
      current = p;
    }
  }

  const entry = $derived(entries.find((e) => e.path === current));
</script>

<PageHeader title="Configs" sub="Training configs in configs/. Saving keeps your comments and layout.">
  {#snippet actions()}
    <button onclick={() => (creating = { name: "", from: current ?? "" })}>New config</button>
  {/snippet}
</PageHeader>

<div class="layout">
  <aside>
    {#if !entries.length}<p class="muted small">No configs yet.</p>{/if}
    <ul>
      {#each entries as e (e.path)}
        <li>
          <button class="item" class:sel={e.path === current} onclick={() => pick(e.path)}>
            <span class="name">{e.name}</span>
            {#if e.error}
              <span class="bad small">doesn't parse</span>
            {:else}
              <span class="faint small">{e.arenas.map((a) => `${a.mode} ${a.blue}v${a.orange}`).join(", ") || "no arenas"}</span>
            {/if}
            <span class="faint small">edited {ago(e.modified)}</span>
          </button>
        </li>
      {/each}
    </ul>
  </aside>

  <div class="main">
    {#if current && entry}
      <div class="row title">
        <h2 class="grow">{entry.name}<span class="faint path">{entry.path}</span></h2>
        <button class="ghost small" onclick={() => (renaming = entry.name)}>Rename</button>
        <button class="ghost small" onclick={() => (creating = { name: entry.name + "_copy", from: entry.path })}>Duplicate</button>
        <button class="ghost small" onclick={() => api.reveal(entry.path).catch(app.error.bind(app))}>Show file</button>
      </div>
      {#key current}
        <ConfigEditor path={current} {entries} onsaved={load} ontrain={() => (training = true)} />
      {/key}
    {/if}
  </div>
</div>

{#if creating}
  <Modal title="New config" onclose={() => (creating = null)}>
    <label class="col">
      <span class="muted small">File name</span>
      <input bind:value={creating.name} placeholder="hoops_2v2" />
    </label>
    <label class="col">
      <span class="muted small">Start from</span>
      <select bind:value={creating.from}>
        <option value="">A minimal config (defaults for everything)</option>
        {#each entries as e}<option value={e.path}>A copy of {e.name}</option>{/each}
      </select>
    </label>
    <p class="muted small">It gets its own checkpoint folder, checkpoints/{creating.name || "…"}, so it starts a new run instead of resuming another config's.</p>
    {#snippet actions()}
      <button class="ghost" onclick={() => (creating = null)}>Cancel</button>
      <button class="primary" onclick={create} disabled={!creating!.name.trim()}>Create</button>
    {/snippet}
  </Modal>
{/if}

{#if renaming != null}
  <Modal title="Rename config" onclose={() => (renaming = null)}>
    <input bind:value={renaming} />
    <p class="muted small">Only the file is renamed; its checkpoint folder stays the same.</p>
    {#snippet actions()}
      <button class="ghost" onclick={() => (renaming = null)}>Cancel</button>
      <button class="primary" onclick={rename} disabled={!renaming!.trim()}>Rename</button>
    {/snippet}
  </Modal>
{/if}

{#if training && current}<StartTraining config={current} onclose={() => (training = false)} />{/if}

<style>
  .layout {
    display: grid;
    grid-template-columns: 16rem 1fr;
    gap: 2rem;
    padding: 0 2rem 2rem;
    align-items: start;
  }
  aside {
    position: sticky;
    top: 1rem;
  }
  ul {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .item {
    width: 100%;
    border: none;
    flex-direction: column;
    align-items: flex-start;
    gap: 0.05rem;
    padding: 0.5rem 0.7rem;
    white-space: normal;
    text-align: left;
  }
  .item.sel {
    background: var(--raised);
    box-shadow: inset 2px 0 0 var(--ink);
  }
  .name {
    font-weight: 600;
  }
  .bad {
    color: var(--red);
  }
  .main {
    min-width: 0;
  }
  .title h2 {
    display: flex;
    align-items: baseline;
    gap: 0.7rem;
  }
  .path {
    font-family: var(--mono);
    font-size: 0.8rem;
    font-weight: 400;
  }
</style>
