<script lang="ts">
  import { onMount } from "svelte";
  import { app, type Route } from "./lib/state.svelte";
  import Runs from "./pages/Runs.svelte";
  import Run from "./pages/Run.svelte";
  import Compare from "./pages/Compare.svelte";
  import Configs from "./pages/Configs.svelte";
  import Play from "./pages/Play.svelte";
  import Eval from "./pages/Eval.svelte";
  import Bench from "./pages/Bench.svelte";
  import Build from "./pages/Build.svelte";
  import SettingsPage from "./pages/Settings.svelte";
  import Setup from "./pages/Setup.svelte";
  import Code from "./pages/Code.svelte";
  import { getCurrentWindow } from "@tauri-apps/api/window";
  import { ask } from "@tauri-apps/plugin-dialog";
  import { code } from "./lib/code.svelte";
  import { updates } from "./lib/updates.svelte";
  import { api } from "./lib/api";
  import UpdateDialog from "./components/UpdateDialog.svelte";
  import JobsDrawer from "./components/JobsDrawer.svelte";

  let ready = $state(false);

  onMount(async () => {
    const s = await app.try(() => app.loadSettings());
    if (!s || !s.settings.setup_done || !s.root_valid) app.route = { page: "setup" };
    ready = true;
    app.startPolling();
    updates.start();
    // After an app update: bring the app's own copy of the rlf files up to date (edits are kept)
    const ws = await api.workspaceStatus().catch(() => null);
    if (s?.root_valid && ws?.installed && ws.update_available && s.root === ws.dir) {
      const r = await app.try(() => api.workspaceInstall());
      if (r?.written.length) app.toast(`Updated ${r.written.length} rlf files to this version${r.kept.length ? `, kept your edits in ${r.kept.length}` : ""}. Build the apps to use them.`, "info");
    }
    // Unsaved files in the code editor: ask before the window closes
    getCurrentWindow().onCloseRequested(async (e) => {
      const n = code.dirtyCount;
      if (n && !(await ask(`${n} file${n > 1 ? "s have" : " has"} unsaved changes. Close anyway?`, { title: "Unsaved changes", kind: "warning", okLabel: "Close", cancelLabel: "Keep open" }))) e.preventDefault();
    });
  });

  const nav: { page: Route["page"]; label: string; also?: Route["page"][] }[] = [
    { page: "runs", label: "Runs", also: ["run", "compare"] },
    { page: "configs", label: "Configs" },
    { page: "code", label: "Code" },
    { page: "play", label: "Play" },
    { page: "eval", label: "Evaluate" },
    { page: "bench", label: "Benchmarks" },
    { page: "build", label: "Build" },
  ];

  function active(item: (typeof nav)[number]) {
    return app.route.page === item.page || (item.also ?? []).includes(app.route.page);
  }

  const running = $derived(app.runningJobs.length);
</script>

{#if ready}
  {#if app.route.page === "setup"}
    <Setup />
  {:else}
    <div class="shell">
      <nav class="rail">
        <div class="brand">
          <svg viewBox="0 0 32 32" width="26" height="26" aria-hidden="true">
            <rect x="1" y="1" width="30" height="30" rx="7" fill="var(--raised)" stroke="var(--line-strong)" />
            <path d="M16 1v30" stroke="var(--line-strong)" />
            <rect x="1" y="11" width="3" height="10" fill="var(--blue)" />
            <rect x="28" y="11" width="3" height="10" fill="var(--orange)" />
            <circle cx="16" cy="16" r="5" fill="var(--ink)" />
          </svg>
          <span class="wordmark">rlf</span>
        </div>
        <ul>
          {#each nav as item}
            <li>
              <button class="nav-item" class:active={active(item)} onclick={() => app.go({ page: item.page } as Route)}>{item.label}</button>
            </li>
          {/each}
        </ul>
        <div class="spacer"></div>
        {#if updates.available}
          <button class="update" onclick={() => (updates.open = true)}>
            <span class="dot ok"></span>rlf {updates.available.version} is available
          </button>
        {/if}
        <ul>
          <li>
            <button class="nav-item" class:active={app.drawerOpen} onclick={() => (app.drawerOpen = !app.drawerOpen)}>
              Jobs
              {#if running}<span class="count num">{running}</span>{:else if app.jobs.length}<span class="faint small num">{app.jobs.length}</span>{/if}
            </button>
          </li>
          <li><button class="nav-item" class:active={app.route.page === "settings"} onclick={() => app.go({ page: "settings" })}>Settings</button></li>
        </ul>
      </nav>

      <main>
        <div class="page">
          {#if app.route.page === "runs"}
            <Runs />
          {:else if app.route.page === "run"}
            {#key app.route.dir}<Run dir={app.route.dir} initialTab={app.route.tab} />{/key}
          {:else if app.route.page === "compare"}
            <Compare initial={app.route.dirs} />
          {:else if app.route.page === "configs"}
            <Configs initial={app.route.path} />
          {:else if app.route.page === "play"}
            <Play initial={app.route.dir} />
          {:else if app.route.page === "eval"}
            <Eval initial={app.route.dir} />
          {:else if app.route.page === "bench"}
            <Bench />
          {:else if app.route.page === "build"}
            <Build />
          {:else if app.route.page === "code"}
            {#key JSON.stringify(app.route)}<Code path={app.route.path} line={app.route.line} col={app.route.col} />{/key}
          {:else if app.route.page === "settings"}
            <SettingsPage />
          {/if}
        </div>
        {#if app.drawerOpen}<JobsDrawer />{/if}
      </main>
    </div>
  {/if}
{/if}

{#if updates.open && updates.available}<UpdateDialog />{/if}

<div class="toasts" aria-live="polite">
  {#each app.toasts as t (t.id)}
    <div class="toast {t.kind}">{t.text}</div>
  {/each}
</div>

<style>
  .shell {
    display: grid;
    grid-template-columns: var(--rail) 1fr;
    height: 100%;
  }
  .rail {
    display: flex;
    flex-direction: column;
    background: var(--surface);
    border-right: 1px solid var(--line);
    padding: 1rem 0.7rem;
    gap: 0.4rem;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    padding: 0.2rem 0.5rem 1.1rem;
  }
  .wordmark {
    font-family: var(--display);
    font-weight: 700;
    font-size: 1.45rem;
    letter-spacing: 0.02em;
  }
  ul {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .nav-item {
    width: 100%;
    justify-content: flex-start;
    border: none;
    border-radius: var(--r-s);
    padding: 0.48rem 0.7rem;
    color: var(--ink-2);
    font-size: 0.98rem;
  }
  .nav-item:hover {
    color: var(--ink);
  }
  .nav-item.active {
    background: var(--raised);
    color: var(--ink);
    box-shadow: inset 2px 0 0 var(--ink);
  }
  .update {
    border: 1px solid var(--line-strong);
    border-radius: var(--r-s);
    padding: 0.45rem 0.7rem;
    margin: 0 0 0.6rem;
    font-size: 0.9rem;
    white-space: normal;
    text-align: left;
    gap: 0.55rem;
  }
  .count {
    margin-left: auto;
    background: var(--turf-soft);
    color: var(--turf);
    border-radius: 10px;
    padding: 0 0.45rem;
    font-size: 0.82rem;
    font-weight: 600;
  }
  .nav-item .faint {
    margin-left: auto;
  }
  main {
    display: flex;
    flex-direction: column;
    min-width: 0;
    min-height: 0;
    height: 100%;
  }
  .page {
    flex: 1;
    min-height: 0;
    overflow: auto;
  }
  .toasts {
    position: fixed;
    right: 1.2rem;
    bottom: 1.2rem;
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
    z-index: 100;
    max-width: 30rem;
  }
  .toast {
    background: var(--raised);
    border: 1px solid var(--line-strong);
    border-left: 3px solid var(--turf);
    border-radius: var(--r-s);
    padding: 0.6rem 0.9rem;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
    white-space: pre-wrap;
  }
  .toast.error {
    border-left-color: var(--red);
  }
  .toast.info {
    border-left-color: var(--faint);
  }
</style>
