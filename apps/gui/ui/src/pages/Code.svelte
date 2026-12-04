<script lang="ts">
  // Code editor for the rlf files: a file tree, search across files, tabs, and building
  import { onDestroy, onMount, tick } from "svelte";
  import { EditorView } from "@codemirror/view";
  import { ask } from "@tauri-apps/plugin-dialog";
  import { api, errText, type FsEntry, type SearchMatch } from "../lib/api";
  import { app } from "../lib/state.svelte";
  import { code, hooks, languageName } from "../lib/code.svelte";
  import Modal from "../components/Modal.svelte";

  let { path: initialPath, line: initialLine, col: initialCol }: { path?: string; line?: number; col?: number } = $props();

  let host: HTMLDivElement;
  let view: EditorView | null = null;
  let side = $state<"files" | "search">("files");
  let children = $state<Record<string, FsEntry[]>>({});
  let selected = $state<string>("");
  let cursor = $state({ line: 1, col: 1 });
  let menu = $state<{ x: number; y: number; entry: FsEntry | null } | null>(null);
  let prompt = $state<{ title: string; label: string; value: string; run: (v: string) => Promise<void> } | null>(null);
  let query = $state("");
  let caseSensitive = $state(false);
  let results = $state<SearchMatch[] | null>(null);
  let searching = $state(false);

  const tab = $derived(code.tab(code.active));

  // ---- tree ----
  async function load(dir: string) {
    const list = await app.try(() => api.fsList(dir));
    if (list) children[dir] = list;
  }

  async function toggle(e: FsEntry) {
    selected = e.path;
    if (!e.dir) return openFile(e.path);
    if (code.expanded.includes(e.path)) code.expanded = code.expanded.filter((p) => p !== e.path);
    else {
      code.expanded = [...code.expanded, e.path];
      await load(e.path);
    }
  }

  async function refresh() {
    for (const d of code.expanded) await load(d);
  }

  const parent = (p: string) => (p.includes("/") ? p.slice(0, p.lastIndexOf("/")) : "");

  // ---- editor ----
  function show(path: string | null) {
    if (!view) return;
    const t = code.tab(path);
    if (t) view.setState(t.state);
  }

  /** Remembers the view's state (cursor, undo) in its tab before showing another */
  function stash() {
    if (view && code.active && code.tab(code.active)) code.update(code.active, { state: view.state });
  }

  async function openFile(path: string, line?: number, col?: number) {
    stash();
    const t = await app.try(() => code.open(path));
    if (!t) return;
    selected = path;
    // Show the file's folder in the tree
    let d = parent(path);
    const add: string[] = [];
    while (d && !code.expanded.includes(d)) {
      add.push(d);
      d = parent(d);
    }
    if (add.length) {
      code.expanded = [...code.expanded, ...add];
      for (const a of add) load(a);
    }
    show(path);
    if (line && view) {
      const l = view.state.doc.line(Math.min(Math.max(1, line), view.state.doc.lines));
      const pos = Math.min(l.from + Math.max(0, (col ?? 1) - 1), l.to);
      view.dispatch({ selection: { anchor: pos }, effects: EditorView.scrollIntoView(pos, { y: "center" }) });
    }
    view?.focus();
  }

  async function save(path = code.active) {
    if (!path || !view) return;
    stash();
    const t = code.tab(path)!;
    if (t.readonly) return;
    const text = t.state.doc.toString();
    try {
      const modified = await api.fsWrite(path, text, t.modified);
      code.update(path, { saved: text, modified, dirty: false });
    } catch (e) {
      if (errText(e) !== "CHANGED_ON_DISK") return app.error(e);
      const overwrite = await ask(`${path} changed on disk since you opened it. Overwrite it with your version?`, { title: "File changed on disk", kind: "warning", okLabel: "Overwrite", cancelLabel: "Load the disk version" });
      if (overwrite) {
        const modified = await app.try(() => api.fsWrite(path, text, null, true));
        if (modified !== undefined) code.update(path, { saved: text, modified, dirty: false });
      } else {
        await code.reload(path);
        if (path === code.active) show(path);
      }
    }
  }

  async function closeTab(path: string) {
    stash();
    const t = code.tab(path);
    if (t?.dirty && !(await ask(`Close ${path} without saving?`, { title: "Unsaved changes", kind: "warning", okLabel: "Discard", cancelLabel: "Keep open" }))) return;
    code.close(path);
    show(code.active);
  }

  function switchTo(path: string) {
    if (path === code.active) return;
    stash();
    code.active = path;
    show(path);
    view?.focus();
  }

  // ---- file operations ----
  function newIn(entry: FsEntry | null, dir: boolean) {
    const base = entry ? (entry.dir ? entry.path : parent(entry.path)) : "";
    prompt = {
      title: dir ? "New folder" : "New file",
      label: base ? `In ${base}/` : "In the rlf folder",
      value: "",
      run: async (name) => {
        const p = base ? `${base}/${name}` : name;
        await api.fsCreate(p, dir);
        if (!code.expanded.includes(base)) code.expanded = [...code.expanded, base];
        await load(base);
        if (!dir) await openFile(p);
      },
    };
  }

  function renameEntry(e: FsEntry) {
    prompt = {
      title: "Rename",
      label: e.path,
      value: e.name,
      run: async (name) => {
        const to = parent(e.path) ? `${parent(e.path)}/${name}` : name;
        await api.fsRename(e.path, to);
        code.moved(e.path, to);
        show(code.active);
        await load(parent(e.path));
      },
    };
  }

  async function deleteEntry(e: FsEntry) {
    if (!(await ask(`Delete ${e.path}${e.dir ? " and everything in it" : ""}? This can't be undone.`, { title: "Delete", kind: "warning", okLabel: "Delete", cancelLabel: "Cancel" }))) return;
    if (await app.try(() => api.fsDelete(e.path), `Deleted ${e.path}`) === undefined) return;
    code.moved(e.path, null);
    show(code.active);
    await load(parent(e.path));
  }

  async function runPrompt() {
    if (!prompt || !prompt.value.trim()) return;
    const p = prompt;
    try {
      await p.run(p.value.trim());
      prompt = null;
    } catch (e) {
      app.error(e);
    }
  }

  // ---- search ----
  async function search() {
    if (!query.trim()) return;
    searching = true;
    results = (await app.try(() => api.fsSearch(query, caseSensitive))) ?? [];
    searching = false;
  }
  const grouped = $derived.by(() => {
    const g: [string, SearchMatch[]][] = [];
    for (const m of results ?? []) {
      const last = g.at(-1);
      if (last && last[0] === m.path) last[1].push(m);
      else g.push([m.path, [m]]);
    }
    return g;
  });

  // ---- build ----
  async function build() {
    for (const t of code.tabs.filter((t) => t.dirty)) await save(t.path);
    const id = await app.try(() => api.startBuild(["train", "play", "eval", "bench"]));
    if (id != null) app.started(id, true);
  }

  function onKey(e: KeyboardEvent) {
    const mod = e.ctrlKey || e.metaKey;
    if (mod && e.key.toLowerCase() === "s") {
      e.preventDefault();
      save();
    } else if (mod && e.shiftKey && e.key.toLowerCase() === "f") {
      e.preventDefault();
      side = "search";
      tick().then(() => document.getElementById("code-search")?.focus());
    }
  }

  onMount(() => {
    view = new EditorView({ parent: host });
    hooks.onUpdate = (path, state, docChanged) => {
      if (path !== code.active) return;
      const head = state.selection.main.head;
      const l = state.doc.lineAt(head);
      cursor = { line: l.number, col: head - l.from + 1 };
      if (docChanged) {
        const t = code.tab(path);
        if (t) code.update(path, { state, dirty: state.doc.toString() !== t.saved });
      }
    };
    hooks.onSave = (path) => save(path);
    refresh();
    if (initialPath) openFile(initialPath.replace(/\\/g, "/").replace(/^\.\//, ""), initialLine, initialCol);
    else show(code.active);
    window.addEventListener("keydown", onKey);
    const close = () => (menu = null);
    window.addEventListener("click", close);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("click", close);
    };
  });

  onDestroy(() => {
    stash();
    view?.destroy();
    hooks.onUpdate = () => {};
    hooks.onSave = () => {};
  });
</script>

{#snippet tree(dir: string, depth: number)}
  {#each children[dir] ?? [] as e (e.path)}
    <li>
      <button
        class="node"
        class:sel={selected === e.path}
        class:open-file={code.active === e.path}
        style:padding-left="{0.5 + depth * 0.85}rem"
        onclick={() => toggle(e)}
        oncontextmenu={(ev) => {
          ev.preventDefault();
          selected = e.path;
          menu = { x: ev.clientX, y: ev.clientY, entry: e };
        }}
      >
        <span class="chev">{e.dir ? (code.expanded.includes(e.path) ? "▾" : "▸") : ""}</span>
        <span class="fname" class:dir={e.dir}>{e.name}</span>
        {#if !e.dir && code.tab(e.path)?.dirty}<span class="dirty-dot" title="Unsaved"></span>{/if}
      </button>
      {#if e.dir && code.expanded.includes(e.path)}
        <ul>{@render tree(e.path, depth + 1)}</ul>
      {/if}
    </li>
  {/each}
{/snippet}

<div class="code-page">
  <aside>
    <div class="side-head">
      <div class="seg">
        <button class:on={side === "files"} onclick={() => (side = "files")}>Files</button>
        <button class:on={side === "search"} onclick={() => (side = "search")}>Search</button>
      </div>
      {#if side === "files"}
        <span class="spacer"></span>
        <button class="ghost small" title="New file" onclick={() => newIn(null, false)}>+ File</button>
        <button class="ghost small" title="New folder" onclick={() => newIn(null, true)}>+ Folder</button>
        <button class="ghost small" title="Reload the tree" onclick={refresh}>↻</button>
      {/if}
    </div>
    {#if side === "files"}
      <!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
      <ul
        class="tree"
        oncontextmenu={(ev) => {
          if (ev.target === ev.currentTarget) {
            ev.preventDefault();
            menu = { x: ev.clientX, y: ev.clientY, entry: null };
          }
        }}
      >
        {@render tree("", 0)}
      </ul>
    {:else}
      <form class="search" onsubmit={(e) => { e.preventDefault(); search(); }}>
        <input id="code-search" bind:value={query} placeholder="Search in all files" />
        <label class="row small"><input type="checkbox" bind:checked={caseSensitive} />Match case</label>
      </form>
      <div class="results">
        {#if searching}<p class="muted small pad">Searching…</p>
        {:else if results && !results.length}<p class="muted small pad">No matches.</p>
        {:else if results}
          <p class="faint small pad">{results.length}{results.length >= 500 ? "+" : ""} matches in {grouped.length} files</p>
          {#each grouped as [file, ms] (file)}
            <div class="rfile">{file}</div>
            {#each ms as m}
              <button class="hit" onclick={() => openFile(m.path, m.line, m.col)}>
                <span class="faint num ln">{m.line}</span><code>{m.text.trim()}</code>
              </button>
            {/each}
          {/each}
        {/if}
      </div>
    {/if}
  </aside>

  <section class="main">
    <div class="tabs" role="tablist">
      {#each code.tabs as t (t.path)}
        <div class="tab" class:on={t.path === code.active} role="tab" aria-selected={t.path === code.active}>
          <button class="tab-name" title={t.path} onclick={() => switchTo(t.path)} onauxclick={(e) => e.button === 1 && closeTab(t.path)}>
            {t.path.split("/").pop()}
            {#if t.dirty}<span class="dirty-dot"></span>{/if}
          </button>
          <button class="tab-close" aria-label="Close {t.path}" onclick={() => closeTab(t.path)}>×</button>
        </div>
      {/each}
    </div>

    {#if tab?.readonly}<div class="banner">{tab.readonly}</div>{/if}
    <div class="host" class:hidden={!tab} bind:this={host}></div>
    {#if !tab}
      <div class="empty">
        <h2>Open a file to edit it</h2>
        <p class="muted">These are your rlf files: the training code in <code>crates/</code> and <code>apps/</code>, and the configs. After changing code, build the apps to use it.</p>
        <p class="muted small">Ctrl+S saves, Ctrl+F finds in the file, Ctrl+Shift+F searches all files. Right-click the tree for more.</p>
      </div>
    {/if}

    <footer class="status">
      {#if tab}
        <span class="mono path">{tab.path}</span>
        <span class="faint">Ln {cursor.line}, Col {cursor.col}</span>
        <span class="faint">{languageName(tab.path)}</span>
        <span class:unsaved={tab.dirty} class="faint">{tab.readonly ? "Read only" : tab.dirty ? "Unsaved" : "Saved"}</span>
      {/if}
      <span class="spacer"></span>
      {#if tab && !tab.readonly}<button class="small" onclick={() => save()} disabled={!tab.dirty}>Save</button>{/if}
      <button class="small primary" onclick={build} title="Saves your files, then builds train, play, eval and bench">Build</button>
    </footer>
  </section>
</div>

{#if menu}
  <div class="menu" style:left="{menu.x}px" style:top="{menu.y}px" role="menu">
    <button role="menuitem" onclick={() => newIn(menu!.entry, false)}>New file</button>
    <button role="menuitem" onclick={() => newIn(menu!.entry, true)}>New folder</button>
    {#if menu.entry}
      {@const e = menu.entry}
      <hr />
      <button role="menuitem" onclick={() => renameEntry(e)}>Rename</button>
      <button role="menuitem" onclick={() => api.reveal(e.path).catch(app.error.bind(app))}>Show in folder</button>
      <hr />
      <button role="menuitem" class="danger-item" onclick={() => deleteEntry(e)}>Delete</button>
    {/if}
  </div>
{/if}

{#if prompt}
  <Modal title={prompt.title} onclose={() => (prompt = null)}>
    <label class="col">
      <span class="muted small">{prompt.label}</span>
      <!-- svelte-ignore a11y_autofocus -->
      <input autofocus bind:value={prompt.value} onkeydown={(e) => e.key === "Enter" && runPrompt()} />
    </label>
    {#snippet actions()}
      <button class="ghost" onclick={() => (prompt = null)}>Cancel</button>
      <button class="primary" onclick={runPrompt} disabled={!prompt!.value.trim()}>{prompt!.title === "Rename" ? "Rename" : "Create"}</button>
    {/snippet}
  </Modal>
{/if}

<style>
  .code-page {
    display: grid;
    grid-template-columns: 19rem 1fr;
    height: 100%;
    min-height: 0;
  }
  aside {
    display: flex;
    flex-direction: column;
    min-height: 0;
    border-right: 1px solid var(--line);
    background: var(--surface);
  }
  .side-head {
    display: flex;
    align-items: center;
    gap: 0.1rem;
    padding: 0.6rem 0.5rem;
    border-bottom: 1px solid var(--line);
  }
  .seg {
    flex: none;
    display: inline-flex;
    border: 1px solid var(--line-strong);
    border-radius: var(--r-s);
    overflow: hidden;
  }
  .seg button {
    border: none;
    border-radius: 0;
    padding: 0.2rem 0.6rem;
    font-size: 0.87rem;
    color: var(--muted);
  }
  .seg button.on {
    background: var(--raised);
    color: var(--ink);
  }
  .tree {
    list-style: none;
    margin: 0;
    padding: 0.3rem 0 2rem;
    overflow: auto;
    flex: 1;
  }
  .tree ul {
    list-style: none;
    margin: 0;
    padding: 0;
  }
  .node {
    width: 100%;
    border: none;
    border-radius: 0;
    padding: 0.16rem 0.5rem;
    justify-content: flex-start;
    font-size: 0.9rem;
    gap: 0.25rem;
    color: var(--ink-2);
  }
  .node.sel {
    background: var(--raised);
    color: var(--ink);
  }
  .node.open-file .fname {
    color: var(--ink);
    font-weight: 500;
  }
  .chev {
    width: 0.8rem;
    color: var(--faint);
    font-size: 0.75rem;
    flex: none;
  }
  .fname {
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .fname.dir {
    color: var(--ink);
  }
  .dirty-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--amber);
    flex: none;
    margin-left: 0.3rem;
  }
  .search {
    padding: 0.6rem;
    display: flex;
    flex-direction: column;
    gap: 0.4rem;
    border-bottom: 1px solid var(--line);
  }
  .results {
    overflow: auto;
    flex: 1;
    padding-bottom: 2rem;
  }
  .pad {
    padding: 0.5rem 0.7rem;
  }
  .rfile {
    padding: 0.45rem 0.7rem 0.15rem;
    font-family: var(--mono);
    font-size: 0.78rem;
    color: var(--ink);
    word-break: break-all;
  }
  .hit {
    width: 100%;
    border: none;
    border-radius: 0;
    justify-content: flex-start;
    padding: 0.12rem 0.7rem;
    gap: 0.5rem;
    white-space: nowrap;
    overflow: hidden;
  }
  .hit code {
    color: var(--ink-2);
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .ln {
    width: 2.2rem;
    text-align: right;
    flex: none;
    font-size: 0.82rem;
  }
  .main {
    display: flex;
    flex-direction: column;
    min-width: 0;
    min-height: 0;
  }
  .tabs {
    display: flex;
    overflow-x: auto;
    border-bottom: 1px solid var(--line);
    background: var(--surface);
    min-height: 2.3rem;
  }
  .tab {
    display: flex;
    align-items: center;
    border-right: 1px solid var(--line);
    flex: none;
  }
  .tab.on {
    background: var(--sunken);
    box-shadow: inset 0 2px 0 var(--ink-2);
  }
  .tab-name {
    border: none;
    border-radius: 0;
    padding: 0.45rem 0.2rem 0.45rem 0.8rem;
    font-size: 0.88rem;
    color: var(--ink-2);
  }
  .tab.on .tab-name {
    color: var(--ink);
  }
  .tab-close {
    border: none;
    padding: 0.2rem 0.55rem;
    color: var(--faint);
    font-size: 1rem;
  }
  .tab-close:hover {
    color: var(--ink);
  }
  .banner {
    padding: 0.4rem 0.9rem;
    background: var(--amber-soft);
    color: var(--amber);
    font-size: 0.9rem;
  }
  .host {
    flex: 1;
    min-height: 0;
    overflow: hidden;
  }
  .host.hidden {
    display: none;
  }
  .empty {
    flex: 1;
    padding: 3rem;
    display: flex;
    flex-direction: column;
    gap: 0.6rem;
    max-width: 40rem;
  }
  .status {
    display: flex;
    align-items: center;
    gap: 1.1rem;
    padding: 0.3rem 0.8rem;
    border-top: 1px solid var(--line);
    background: var(--surface);
    font-size: 0.85rem;
    min-height: 2.3rem;
  }
  .path {
    color: var(--ink-2);
  }
  .unsaved {
    color: var(--amber);
  }
  .menu {
    position: fixed;
    z-index: 50;
    background: var(--raised);
    border: 1px solid var(--line-strong);
    border-radius: var(--r-s);
    padding: 0.25rem;
    display: flex;
    flex-direction: column;
    min-width: 11rem;
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.35);
  }
  .menu button {
    border: none;
    justify-content: flex-start;
    padding: 0.32rem 0.6rem;
    font-size: 0.9rem;
  }
  .menu hr {
    border: none;
    border-top: 1px solid var(--line);
    margin: 0.2rem 0;
  }
  .danger-item {
    color: var(--red);
  }
</style>
