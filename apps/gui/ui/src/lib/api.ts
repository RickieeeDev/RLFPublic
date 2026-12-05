// Typed calls into the Rust back end (apps/gui/src/main.rs)
import { invoke } from "@tauri-apps/api/core";

export type Json = null | boolean | number | string | Json[] | { [k: string]: Json };
export type Obj = { [k: string]: Json };

export interface Settings {
  root: string;
  cuda_arch: string;
  cuda_path: string;
  cargo: string;
  viewer: string;
  python: string;
  setup_done: boolean;
}

export interface SettingsView {
  settings: Settings;
  root: string | null;
  root_valid: boolean;
  platform: string;
}

export interface Check {
  id: string;
  title: string;
  status: "ok" | "warn" | "fail" | "info";
  detail: string;
  action: "pick-root" | "install-files" | "update-files" | "install-rust" | "install-msvc" | "install-cuda" | "pick-meshes" | "install-viewer" | "install-wandb" | "build" | "set-arch" | null;
  value: string | null;
}

export interface Binary {
  app: string;
  path: string;
  modified: number | null;
  outdated: boolean;
}

export interface ConfigEntry {
  path: string;
  name: string;
  checkpoint_dir: string | null;
  modified: number | null;
  arenas: Obj[];
  error: string | null;
}

export interface ConfigFile {
  text: string;
  value: Obj | null;
  error: string | null;
}

export interface Snapshot {
  name: string;
  iteration: number | null;
  modified: number | null;
  bytes: number;
  latest: boolean;
}

export type RunStatus = "running" | "starting" | "stopping" | "stopped" | "ended" | "failed" | "idle";

export interface RunSummary {
  dir: string;
  name: string;
  abs: string;
  status: RunStatus;
  pid: number | null;
  start: Obj | null;
  last: Obj | null;
  updated: number | null;
  snapshots: Snapshot[];
  has_config: boolean;
  has_log: boolean;
  has_history: boolean;
  evals: number;
}

export interface Chunk<T> {
  offset: number;
  reset: boolean;
  data: T;
}

export interface EvalReport {
  path: string;
  run: string;
  modified: number | null;
  report: Obj | null;
  error: string | null;
}

export type JobLine = [number, number, string];

export interface JobView {
  id: number;
  kind: string;
  title: string;
  command: string;
  started: number;
  ended: number | null;
  exit: number | null;
  killed: boolean;
  meta: Obj | null;
  lines: JobLine[];
  skipped: boolean;
}

export interface WorkspaceStatus {
  dir: string;
  installed: boolean;
  update_available: boolean;
  edited: string[];
}

export interface UpdateReport {
  written: string[];
  kept: string[];
}

export interface FsEntry {
  name: string;
  path: string;
  dir: boolean;
  size: number;
}

export interface FileText {
  text: string;
  modified: number | null;
  readonly: string | null;
}

export interface SearchMatch {
  path: string;
  line: number;
  col: number;
  text: string;
}

export const api = {
  getSettings: () => invoke<SettingsView>("get_settings"),
  saveSettings: (settings: Settings) => invoke<SettingsView>("save_settings", { settings }),
  setupChecks: () => invoke<Check[]>("setup_checks"),
  binaries: () => invoke<Binary[]>("binaries"),

  listConfigs: () => invoke<ConfigEntry[]>("list_configs"),
  readConfig: (path: string) => invoke<ConfigFile>("read_config", { path }),
  writeConfig: (path: string, value: Obj) => invoke<ConfigFile>("write_config", { path, value }),
  writeConfigText: (path: string, text: string) => invoke<ConfigFile>("write_config_text", { path, text }),
  parseConfigText: (text: string) => invoke<ConfigFile>("parse_config_text", { text }),
  renderConfig: (base: string, value: Obj) => invoke<string>("render_config", { base, value }),
  createConfig: (name: string, from: string | null) => invoke<string>("create_config", { name, from }),
  renameConfig: (path: string, name: string) => invoke<string>("rename_config", { path, name }),

  listRuns: () => invoke<RunSummary[]>("list_runs"),
  runSummary: (dir: string) => invoke<RunSummary>("run_summary", { dir }),
  runHistory: (dir: string, offset: number) => invoke<Chunk<Obj[]>>("run_history", { dir, offset }),
  runLog: (dir: string, offset: number | null) => invoke<Chunk<string>>("run_log", { dir, offset }),
  runConfig: (dir: string) => invoke<ConfigFile>("run_config", { dir }),
  startTraining: (config: string) => invoke<string>("start_training", { config }),
  stopTraining: (dir: string) => invoke<void>("stop_training", { dir }),
  cancelStop: (dir: string) => invoke<void>("cancel_stop", { dir }),
  saveNow: (dir: string) => invoke<void>("save_now", { dir }),
  killTraining: (dir: string) => invoke<void>("kill_training", { dir }),
  deleteRun: (dir: string) => invoke<void>("delete_run", { dir }),
  listEvals: () => invoke<EvalReport[]>("list_evals"),

  startApp: (name: string, args: string[], title: string) => invoke<number>("start_app", { name, args, title }),
  startBuild: (apps: string[]) => invoke<number>("start_build", { apps }),
  startInstall: (tool: "viewer" | "wandb" | "rust" | "msvc" | "cuda") => invoke<number>("start_install", { tool }),
  pollJobs: (cursors: Record<number, number>) => invoke<JobView[]>("poll_jobs", { cursors }),
  killJob: (id: number) => invoke<void>("kill_job", { id }),
  removeJob: (id: number) => invoke<void>("remove_job", { id }),
  reveal: (path: string) => invoke<void>("reveal", { path }),

  workspaceStatus: () => invoke<WorkspaceStatus | null>("workspace_status"),
  workspaceInstall: () => invoke<UpdateReport>("workspace_install"),
  importMeshes: (from: string) => invoke<number>("import_meshes", { from }),

  fsList: (path: string) => invoke<FsEntry[]>("fs_list", { path }),
  fsRead: (path: string) => invoke<FileText>("fs_read", { path }),
  fsWrite: (path: string, text: string, expected: number | null, force = false) => invoke<number | null>("fs_write", { path, text, expected, force }),
  fsCreate: (path: string, dir: boolean) => invoke<void>("fs_create", { path, dir }),
  fsRename: (from: string, to: string) => invoke<void>("fs_rename", { from, to }),
  fsDelete: (path: string) => invoke<void>("fs_delete", { path }),
  fsSearch: (query: string, caseSensitive: boolean) => invoke<SearchMatch[]>("fs_search", { query, case: caseSensitive }),
};

/** An error from a command as text */
export function errText(e: unknown): string {
  return typeof e === "string" ? e : e instanceof Error ? e.message : JSON.stringify(e);
}
