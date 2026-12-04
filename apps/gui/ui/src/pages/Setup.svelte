<script lang="ts">
  // First run (and Settings > Run setup again): checks what training needs on this machine, one
  // step after the other, and fixes what it can
  import { onMount } from "svelte";
  import { open } from "@tauri-apps/plugin-dialog";
  import { api, type Check, type Settings } from "../lib/api";
  import { app } from "../lib/state.svelte";
  import Console from "../components/Console.svelte";
  import JobStatus from "../components/JobStatus.svelte";

  let checks = $state<Check[] | null>(null);
  let checking = $state(false);
  /** Job started by a fix, per check */
  let jobs = $state<Record<string, number>>({});

  async function run() {
    checking = true;
    checks = (await app.try(() => api.setupChecks())) ?? [];
    checking = false;
  }
  onMount(run);

  // Re-check when a fix's job ends
  let seen = new Set<number>();
  $effect(() => {
    for (const id of Object.values(jobs)) {
      const j = app.job(id);
      if (j?.ended != null && !seen.has(id)) {
        seen.add(id);
        run();
      }
    }
  });

  async function saveSetting(patch: Partial<Settings>) {
    const cur = app.settings?.settings ?? (await app.loadSettings()).settings;
    const v = await app.try(() => api.saveSettings({ ...cur, ...patch }));
    if (v) app.settings = v;
  }

  async function fix(c: Check) {
    switch (c.action) {
      case "pick-root": {
        const p = await open({ directory: true, title: "Choose the rlf folder" });
        if (typeof p === "string") {
          await saveSetting({ root: p });
          run();
        }
        break;
      }
      case "install-files":
      case "update-files": {
        const r = await app.try(() => api.workspaceInstall());
        if (r) {
          app.toast(c.action === "install-files" ? "The rlf files are in place" : `Updated ${r.written.length} files${r.kept.length ? `; kept your edits in ${r.kept.length}: ${r.kept.join(", ")}` : ""}`, r.kept.length ? "info" : "ok");
          await app.loadSettings();
          run();
        }
        break;
      }
      case "pick-meshes": {
        const p = await open({ directory: true, title: "The folder with the soccar (and hoops, dropshot) meshes" });
        if (typeof p === "string") {
          const n = await app.try(() => api.importMeshes(p));
          if (n != null) app.toast(`Copied ${n} mesh files`);
          run();
        }
        break;
      }
      case "install-rust":
      case "install-msvc":
      case "install-cuda": {
        const tool = c.action.slice("install-".length) as "rust" | "msvc" | "cuda";
        const id = await app.try(() => api.startInstall(tool));
        if (id != null) {
          jobs[c.id] = id;
          app.started(id);
        }
        break;
      }
      case "set-arch":
        await saveSetting({ cuda_arch: c.value ?? "" });
        app.toast(`Kernels will be built for ${c.value}. Build the apps to apply it.`, "info");
        run();
        break;
      case "install-viewer":
      case "install-wandb": {
        const id = await app.try(() => api.startInstall(c.action === "install-viewer" ? "viewer" : "wandb"));
        if (id != null) {
          jobs[c.id] = id;
          app.started(id);
        }
        break;
      }
      case "build": {
        const id = await app.try(() => api.startBuild(["train", "play", "eval", "bench"]));
        if (id != null) {
          jobs[c.id] = id;
          app.started(id);
        }
        break;
      }
    }
  }

  const FIX_LABEL: Record<string, string> = {
    "pick-root": "Choose folder",
    "install-files": "Put the files there",
    "update-files": "Update the files",
    "install-rust": "Install Rust",
    "install-msvc": "Install the Build Tools",
    "install-cuda": "Install CUDA",
    "pick-meshes": "Choose the meshes folder",
    "set-arch": "Use this GPU",
    "install-viewer": "Install the viewer",
    "install-wandb": "Install wandb",
    build: "Build the apps",
  };

  const blocking = $derived((checks ?? []).filter((c) => c.status === "fail"));
  const rootOk = $derived((checks ?? []).find((c) => c.id === "root")?.status === "ok");

  async function finish() {
    await saveSetting({ setup_done: true });
    app.go({ page: "runs" });
  }
</script>

<div class="setup">
  <header>
    <h1>Set up rlf on this machine</h1>
    <p class="muted">Training builds its own CUDA kernels, so it needs a few tools in place. Each step below is checked; most can be fixed from here. Installs can take a while and may ask for permission.</p>
  </header>

  {#if !checks}
    <p class="muted">Checking…</p>
  {:else}
    <ol class="steps">
      {#each checks as c, i (c.id)}
        {@const job = app.job(jobs[c.id])}
        <li class={c.status}>
          <span class="marker num">{i + 1}</span>
          <div class="text">
            <div class="row">
              <h3>{c.title}</h3>
              <span class="state {c.status}">{c.status === "ok" ? "Ready" : c.status === "warn" ? "Works, could be better" : c.status === "fail" ? "Needed" : "Optional"}</span>
            </div>
            <p class="detail">{c.detail}</p>
            {#if c.action && !(job && job.ended == null)}
              <button class={c.status === "fail" ? "primary" : ""} onclick={() => fix(c)}>{FIX_LABEL[c.action]}{c.action === "set-arch" ? ` (${c.value})` : ""}</button>
            {/if}
            {#if job}
              <div class="row job"><JobStatus {job} text /><span class="faint small">{job.title}</span></div>
              <Console lines={job.lines} height="12rem" />
            {/if}
          </div>
        </li>
      {/each}
    </ol>
  {/if}

  <footer>
    <button onclick={run} disabled={checking}>{checking ? "Checking…" : "Check again"}</button>
    <span class="spacer"></span>
    {#if blocking.length}<span class="muted small">{blocking.length} {blocking.length === 1 ? "step is" : "steps are"} still needed for training.</span>{/if}
    <button class={blocking.length ? "" : "primary"} onclick={finish} disabled={!rootOk}>{blocking.length ? "Continue anyway" : "Start using rlf"}</button>
  </footer>
</div>

<style>
  .setup {
    max-width: 50rem;
    margin: 0 auto;
    padding: 3rem 2rem 2rem;
    display: flex;
    flex-direction: column;
    gap: 1.6rem;
    min-height: 100%;
  }
  header {
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
  }
  .steps {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
  }
  .steps li {
    display: grid;
    grid-template-columns: 2.4rem 1fr;
    gap: 0.9rem;
    padding: 1rem 0;
    border-top: 1px solid var(--line);
  }
  .marker {
    width: 2rem;
    height: 2rem;
    border-radius: 50%;
    display: grid;
    place-items: center;
    font-weight: 700;
    border: 2px solid var(--line-strong);
    color: var(--muted);
  }
  li.ok .marker {
    border-color: var(--turf);
    color: var(--turf);
  }
  li.warn .marker {
    border-color: var(--amber);
    color: var(--amber);
  }
  li.fail .marker {
    border-color: var(--red);
    color: var(--red);
  }
  .text {
    display: flex;
    flex-direction: column;
    gap: 0.4rem;
    align-items: flex-start;
    min-width: 0;
  }
  .text > :global(.console) {
    width: 100%;
  }
  .state {
    font-size: 0.85rem;
    color: var(--muted);
  }
  .state.ok {
    color: var(--turf);
  }
  .state.warn {
    color: var(--amber);
  }
  .state.fail {
    color: var(--red);
  }
  .detail {
    color: var(--ink-2);
    word-break: break-word;
  }
  .job {
    gap: 0.5rem;
  }
  footer {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    border-top: 1px solid var(--line);
    padding-top: 1.2rem;
    margin-top: auto;
  }
</style>
