<script lang="ts">
  import { open } from "@tauri-apps/plugin-dialog";
  import { onMount } from "svelte";
  import { api, type Settings, type WorkspaceStatus } from "../lib/api";
  import { app } from "../lib/state.svelte";
  import PageHeader from "../components/PageHeader.svelte";
  import { updates } from "../lib/updates.svelte";

  let s = $state<Settings>({ ...(app.settings?.settings ?? { root: "", cuda_arch: "", cuda_path: "", cargo: "", viewer: "", python: "", setup_done: true }) });
  const saved = $derived(JSON.stringify(app.settings?.settings) === JSON.stringify(s));

  async function save() {
    const v = await app.try(() => api.saveSettings(s), "Settings saved");
    if (v) {
      app.settings = v;
      s = { ...v.settings };
    }
  }

  async function pickDir(key: "root" | "cuda_path") {
    const p = await open({ directory: true, title: key === "root" ? "The rlf folder" : "The CUDA toolkit folder" });
    if (typeof p === "string") s[key] = p;
  }

  async function pickFile(key: "viewer" | "cargo" | "python") {
    const p = await open({ directory: false, title: "Choose the program" });
    if (typeof p === "string") s[key] = p;
  }

  let ws = $state<WorkspaceStatus | null>(null);
  onMount(async () => (ws = await api.workspaceStatus().catch(() => null)));

  async function updateFiles() {
    const r = await app.try(() => api.workspaceInstall());
    if (r) {
      app.toast(`Updated ${r.written.length} files${r.kept.length ? `; kept your edits in ${r.kept.length}` : ""}`);
      ws = await api.workspaceStatus().catch(() => null);
      app.loadSettings();
    }
  }

  const ARCHS = [
    ["", "Default (120, RTX 50xx)"],
    ["120", "120: RTX 50xx"],
    ["89", "89: RTX 40xx"],
    ["86", "86: RTX 30xx"],
    ["75", "75: RTX 20xx, GTX 16xx"],
  ];
</script>

<PageHeader title="Settings">
  {#snippet actions()}
    <button onclick={() => app.go({ page: "setup" })}>Run setup again</button>
    <button class="primary" onclick={save} disabled={saved}>Save</button>
  {/snippet}
</PageHeader>

<div class="body">
  <section>
    <h2>Workspace</h2>
    <label class="col">
      <span class="lbl">rlf folder</span>
      <div class="row">
        <input class="path" bind:value={s.root} placeholder={app.settings?.root ?? "found next to this app"} />
        <button onclick={() => pickDir("root")}>Choose…</button>
      </div>
      <span class="help">The folder with Cargo.toml, crates/ and apps/. Empty uses the app's own copy{ws ? ` in ${ws.dir}` : ""}.{app.settings?.root && app.settings.root !== ws?.dir ? ` In use now: ${app.settings.root}` : ""}</span>
    </label>
    {#if ws}
      <div class="col">
        <span class="lbl">The app's own copy</span>
        <span class="help">
          {#if !ws.installed}Not installed.
          {:else if ws.update_available}This app has a newer version of the files.
          {:else}Up to date with this app.{/if}
          {#if ws.edited.length}You changed {ws.edited.length} of them; updating keeps your versions.{/if}
        </span>
        <div class="row">
          <button onclick={updateFiles}>{ws.installed ? "Update the files" : "Install the files"}</button>
          {#if ws.installed}<button class="ghost" onclick={() => api.reveal(ws!.dir).catch(app.error.bind(app))}>Show folder</button>{/if}
        </div>
      </div>
    {/if}
  </section>

  <section>
    <h2>GPU build</h2>
    <label class="col">
      <span class="lbl">GPU architecture</span>
      <select bind:value={s.cuda_arch}>
        {#each ARCHS as [v, l]}<option value={v}>{l}</option>{/each}
        {#if s.cuda_arch && !ARCHS.some(([v]) => v === s.cuda_arch)}<option value={s.cuda_arch}>{s.cuda_arch}</option>{/if}
      </select>
      <span class="help">The compute capability the CUDA kernels are compiled for (RLF_CUDA_ARCH). Rebuild train and eval after changing it.</span>
    </label>
    <label class="col">
      <span class="lbl">CUDA toolkit</span>
      <div class="row">
        <input class="path" bind:value={s.cuda_path} placeholder="found automatically" />
        <button onclick={() => pickDir("cuda_path")}>Choose…</button>
      </div>
      <span class="help">CUDA_PATH. Empty uses the newest install.</span>
    </label>
  </section>

  <section>
    <h2>Programs</h2>
    <label class="col">
      <span class="lbl">cargo</span>
      <div class="row"><input class="path" bind:value={s.cargo} placeholder="cargo" /><button onclick={() => pickFile("cargo")}>Choose…</button></div>
    </label>
    <label class="col">
      <span class="lbl">RocketSim viewer</span>
      <div class="row"><input class="path" bind:value={s.viewer} placeholder="rocketsim-viewer" /><button onclick={() => pickFile("viewer")}>Choose…</button></div>
      <span class="help">Used by Play (ROCKETSIM_VIEWER).</span>
    </label>
    <label class="col">
      <span class="lbl">Python</span>
      <div class="row"><input class="path" bind:value={s.python} placeholder="python" /><button onclick={() => pickFile("python")}>Choose…</button></div>
      <span class="help">For installing wandb from setup. Training uses the python set in each config's [wandb] section.</span>
    </label>
  </section>

  <section>
    <h2>Updates</h2>
    <p class="help">This is rlf {updates.version || "?"}. New releases are checked for when the app starts and every few hours.</p>
    <div class="row">
      {#if updates.available}
        <button class="primary" onclick={() => (updates.open = true)}>Update to {updates.available.version}</button>
      {/if}
      <button onclick={() => updates.check(true)} disabled={updates.checking}>{updates.checking ? "Checking…" : "Check for updates"}</button>
    </div>
  </section>

  <section>
    <h2>Appearance</h2>
    <div class="row">
      {#each [["system", "Match the system"], ["dark", "Dark"], ["light", "Light"]] as [v, l]}
        <label class="row"><input type="radio" name="theme" checked={app.theme === v} onchange={() => app.setTheme(v as "system" | "dark" | "light")} />{l}</label>
      {/each}
    </div>
  </section>
</div>

<style>
  .body {
    padding: 0 2rem 2rem;
    max-width: 52rem;
  }
  section {
    display: flex;
    flex-direction: column;
    gap: 1rem;
    padding: 1.2rem 0 1.6rem;
    border-top: 1px solid var(--line);
  }
  .lbl {
    font-weight: 500;
    color: var(--ink-2);
  }
  .path {
    flex: 1;
    font-family: var(--mono);
    font-size: 0.87rem;
  }
  .help {
    color: var(--muted);
    font-size: 0.87rem;
  }
  .row {
    gap: 0.6rem;
  }
  input[type="radio"] {
    accent-color: var(--ink-2);
    margin: 0;
  }
  select {
    max-width: 20rem;
  }
</style>
