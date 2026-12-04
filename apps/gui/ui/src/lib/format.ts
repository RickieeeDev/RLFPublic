// Number and time formatting, matching the train app's console where it has a form

/** 12345678 -> "12.35M", 259000 -> "259k" */
export function si(x: number | null | undefined, digits = 2): string {
  if (x == null || !Number.isFinite(x)) return "–";
  const a = Math.abs(x);
  if (a >= 1e12) return (x / 1e12).toFixed(digits) + "T";
  if (a >= 1e9) return (x / 1e9).toFixed(digits) + "B";
  if (a >= 1e6) return (x / 1e6).toFixed(digits) + "M";
  if (a >= 1e4) return (x / 1e3).toFixed(0) + "k";
  if (a >= 1e3) return (x / 1e3).toFixed(1) + "k";
  return x.toFixed(0);
}

/** A metric value with sensible precision for its size */
export function num(x: number | null | undefined, opts: { sign?: boolean } = {}): string {
  if (x == null || !Number.isFinite(x)) return "–";
  const a = Math.abs(x);
  let s: string;
  if (a === 0) s = "0";
  else if (a >= 1e5) s = si(x);
  else if (a >= 100) s = x.toFixed(0);
  else if (a >= 10) s = x.toFixed(1);
  else if (a >= 1) s = x.toFixed(2);
  else if (a >= 0.01) s = x.toFixed(3);
  else s = x.toExponential(2);
  return opts.sign && x > 0 ? "+" + s : s;
}

export function pct(x: number | null | undefined, digits = 1): string {
  if (x == null || !Number.isFinite(x)) return "–";
  return (x * 100).toFixed(digits) + "%";
}

/** 3725 -> "1:02:05", 90061 -> "1d 01:01:01" */
export function hms(secs: number | null | undefined): string {
  if (secs == null || !Number.isFinite(secs)) return "–";
  const s = Math.max(0, Math.floor(secs));
  const d = Math.floor(s / 86400);
  const h = Math.floor(s / 3600) % 24;
  const m = Math.floor(s / 60) % 60;
  const ss = s % 60;
  const two = (n: number) => String(n).padStart(2, "0");
  if (d > 0) return `${d}d ${two(h)}:${two(m)}:${two(ss)}`;
  if (h > 0) return `${h}:${two(m)}:${two(ss)}`;
  return `${m}:${two(ss)}`;
}

/** Unix seconds -> "3 min ago", "yesterday 14:02", "12 Mar 09:15" */
export function ago(t: number | null | undefined, now = Date.now() / 1000): string {
  if (t == null) return "–";
  const d = now - t;
  if (d < 10) return "just now";
  if (d < 60) return `${Math.floor(d)} s ago`;
  if (d < 3600) return `${Math.floor(d / 60)} min ago`;
  if (d < 6 * 3600) return `${Math.floor(d / 3600)} h ago`;
  return when(t);
}

export function when(t: number | null | undefined): string {
  if (t == null) return "–";
  const date = new Date(t * 1000);
  const today = new Date();
  const time = date.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
  if (date.toDateString() === today.toDateString()) return `today ${time}`;
  const y = new Date(today);
  y.setDate(today.getDate() - 1);
  if (date.toDateString() === y.toDateString()) return `yesterday ${time}`;
  return date.toLocaleDateString(undefined, { day: "numeric", month: "short", year: date.getFullYear() === today.getFullYear() ? undefined : "numeric" }) + " " + time;
}

export function bytes(n: number): string {
  if (n >= 1 << 30) return (n / (1 << 30)).toFixed(1) + " GB";
  if (n >= 1 << 20) return (n / (1 << 20)).toFixed(1) + " MB";
  if (n >= 1 << 10) return (n / (1 << 10)).toFixed(0) + " kB";
  return n + " B";
}

export const STATUS_TEXT: Record<string, string> = {
  running: "Training",
  starting: "Starting",
  stopping: "Saving and stopping",
  stopped: "Stopped",
  ended: "Ended without a final save",
  failed: "Failed to start",
  idle: "No history",
};
