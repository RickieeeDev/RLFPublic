// App-wide state: the current page, settings, jobs and their output, and toasts
import { ask } from "@tauri-apps/plugin-dialog";
import { api, errText, type JobView, type SettingsView } from "./api";

export type Route =
  | { page: "runs" }
  | { page: "run"; dir: string; tab?: string }
  | { page: "compare"; dirs?: string[] }
  | { page: "configs"; path?: string }
  | { page: "play"; dir?: string }
  | { page: "eval"; dir?: string }
  | { page: "bench" }
  | { page: "build" }
  | { page: "code"; path?: string; line?: number; col?: number }
  | { page: "settings" }
  | { page: "setup" };

export interface Toast {
  id: number;
  kind: "ok" | "error" | "info";
  text: string;
}

export interface Job extends Omit<JobView, "lines" | "skipped"> {
  lines: [number, number, string][];
  cursor: number;
}

const KEEP_LINES = 20000;

class AppState {
  route = $state<Route>({ page: "runs" });
  settings = $state<SettingsView | null>(null);
  // Raw: replaced as a whole on every poll (deep proxies of big output buffers are slow)
  jobs = $state.raw<Job[]>([]);
  toasts = $state<Toast[]>([]);
  drawerJob = $state<number | null>(null);
  drawerOpen = $state(false);
  /** Asked before leaving a page with unsaved changes */
  guard: (() => Promise<boolean>) | null = null;
  theme = $state<"system" | "dark" | "light">("system");

  private toastId = 0;
  private pollTimer: ReturnType<typeof setTimeout> | null = null;

  constructor() {
    try {
      const t = localStorage.getItem("rlf.theme");
      if (t === "dark" || t === "light" || t === "system") this.theme = t;
    } catch {}
    this.applyTheme();
    window.matchMedia("(prefers-color-scheme: light)").addEventListener("change", () => this.applyTheme());
  }

  setTheme(t: "system" | "dark" | "light") {
    this.theme = t;
    try {
      localStorage.setItem("rlf.theme", t);
    } catch {}
    this.applyTheme();
  }

  applyTheme() {
    const light = this.theme === "light" || (this.theme === "system" && window.matchMedia("(prefers-color-scheme: light)").matches);
    document.documentElement.dataset.theme = light ? "light" : "dark";
  }

  async go(route: Route) {
    if (this.guard && !(await this.guard())) return;
    this.guard = null;
    this.route = route;
  }

  /** Leaving with unsaved changes: true if the user lets them go */
  async discard(what: string): Promise<boolean> {
    return ask(`Discard the unsaved changes to ${what}?`, { title: "Unsaved changes", kind: "warning", okLabel: "Discard", cancelLabel: "Keep editing" });
  }

  toast(text: string, kind: Toast["kind"] = "ok") {
    const id = ++this.toastId;
    this.toasts.push({ id, kind, text });
    setTimeout(() => (this.toasts = this.toasts.filter((t) => t.id !== id)), kind === "error" ? 9000 : 4000);
  }

  error(e: unknown) {
    this.toast(errText(e), "error");
  }

  async loadSettings() {
    this.settings = await api.getSettings();
    return this.settings;
  }

  /** Runs `f`, showing its error as a toast; returns its result or undefined */
  async try<T>(f: () => Promise<T>, done?: string): Promise<T | undefined> {
    try {
      const r = await f();
      if (done) this.toast(done);
      return r;
    } catch (e) {
      this.error(e);
      return undefined;
    }
  }

  job(id: number | null | undefined): Job | undefined {
    return id == null ? undefined : this.jobs.find((j) => j.id === id);
  }

  get runningJobs() {
    return this.jobs.filter((j) => j.ended == null);
  }

  /** A job was started: show it and poll quickly */
  started(id: number, openDrawer = false) {
    if (openDrawer) {
      this.drawerJob = id;
      this.drawerOpen = true;
    }
    this.pollSoon(50);
  }

  startPolling() {
    this.pollSoon(0);
  }

  private pollSoon(ms: number) {
    if (this.pollTimer) clearTimeout(this.pollTimer);
    this.pollTimer = setTimeout(() => this.poll(), ms);
  }

  private async poll() {
    try {
      const cursors: Record<number, number> = {};
      for (const j of this.jobs) cursors[j.id] = j.cursor;
      const views = await api.pollJobs(cursors);
      const next: Job[] = [];
      for (const v of views) {
        const old = this.jobs.find((j) => j.id === v.id);
        const { lines: newLines, skipped, ...rest } = v;
        const lines = old && !skipped ? old.lines : [];
        if (newLines.length) {
          lines.push(...newLines);
          if (lines.length > KEEP_LINES) lines.splice(0, lines.length - KEEP_LINES);
        }
        const cursor = newLines.length ? newLines[newLines.length - 1][0] : (old?.cursor ?? 0);
        if (old && old.ended == null && v.ended != null) this.finished(v);
        next.push({ ...rest, lines, cursor });
      }
      this.jobs = next;
    } catch {}
    this.pollSoon(this.runningJobs.length ? 300 : 1500);
  }

  private finished(v: JobView) {
    const ok = v.exit === 0;
    if (v.killed) this.toast(`${v.title}: stopped`, "info");
    else this.toast(`${v.title}: ${ok ? "done" : `failed (exit ${v.exit ?? "?"})`}`, ok ? "ok" : "error");
  }

  async killJob(id: number) {
    await this.try(() => api.killJob(id));
  }

  async removeJob(id: number) {
    await api.removeJob(id);
    this.jobs = this.jobs.filter((j) => j.id !== id);
    if (this.drawerJob === id) this.drawerJob = this.jobs.at(-1)?.id ?? null;
  }
}

export const app = new AppState();
