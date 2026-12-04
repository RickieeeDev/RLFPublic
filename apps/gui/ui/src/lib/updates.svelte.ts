// New releases of the app, from GitHub (tauri.conf.json > plugins.updater). An update replaces the
// app, which carries the newer rlf files; the next start puts those in the app data folder.
import { check, type Update } from "@tauri-apps/plugin-updater";
import { relaunch } from "@tauri-apps/plugin-process";
import { getVersion } from "@tauri-apps/api/app";
import { app } from "./state.svelte";
import { errText } from "./api";

const EVERY = 4 * 3600 * 1000;

class Updates {
  version = $state("");
  available = $state.raw<Update | null>(null);
  /** The popup is showing */
  open = $state(false);
  checking = $state(false);
  /** Bytes downloaded / total while installing */
  progress = $state<{ done: number; total: number | null } | null>(null);
  error = $state<string | null>(null);

  async start() {
    this.version = await getVersion().catch(() => "");
    await this.check(false);
    setInterval(() => this.check(false), EVERY);
  }

  /** `manual`: from the button, so say when there is nothing new, and show a skipped version again */
  async check(manual: boolean) {
    if (this.checking || this.progress) return;
    this.checking = true;
    this.error = null;
    try {
      const u = await check();
      this.available = u;
      if (u && (manual || skipped() !== u.version)) this.open = true;
      else if (!u && manual) app.toast(`rlf ${this.version} is the newest version`);
    } catch (e) {
      // Offline or no release yet: only worth saying when asked
      if (manual) app.toast(`Could not check for updates: ${errText(e)}`, "error");
    } finally {
      this.checking = false;
    }
  }

  /** Not now: don't pop up for this version again (the rail still shows it) */
  later() {
    if (this.available) {
      try {
        localStorage.setItem("rlf.skip", this.available.version);
      } catch {}
    }
    this.open = false;
  }

  async install() {
    const u = this.available;
    if (!u) return;
    this.error = null;
    this.progress = { done: 0, total: null };
    try {
      await u.downloadAndInstall((ev) => {
        if (ev.event === "Started") this.progress = { done: 0, total: ev.data.contentLength ?? null };
        else if (ev.event === "Progress") this.progress = { done: (this.progress?.done ?? 0) + ev.data.chunkLength, total: this.progress?.total ?? null };
      });
      // On Windows the installer closes the app itself; elsewhere start the new version
      await relaunch();
    } catch (e) {
      this.error = errText(e);
      this.progress = null;
    }
  }
}

function skipped(): string | null {
  try {
    return localStorage.getItem("rlf.skip");
  } catch {
    return null;
  }
}

export const updates = new Updates();
