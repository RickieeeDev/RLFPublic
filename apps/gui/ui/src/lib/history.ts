// A run's history (metrics.jsonl) as columns for charting. Lines arrive in chunks while a run
// trains. After resuming from an older snapshot the iterations past it are written again: the
// newer lines replace the older ones.
import type { Obj } from "./api";

export type Col = (number | null)[];

export interface Note {
  time: number;
  text: string;
}

export class RunHistory {
  iteration: number[] = [];
  steps: number[] = [];
  /** Wall-clock time of each iteration (unix seconds) */
  time: number[] = [];
  /** Hours of training up to each iteration (sum of iteration times, so pauses don't count) */
  hours: number[] = [];
  saved: boolean[] = [];
  cols = new Map<string, Col>();
  starts: Obj[] = [];
  stops: Obj[] = [];
  notes: Note[] = [];
  /** Bumped on every change, for reactivity */
  version = 0;

  get length() {
    return this.iteration.length;
  }

  add(events: Obj[]) {
    if (!events.length) return;
    for (const e of events) {
      switch (e.event) {
        case "iter":
          this.addIter(e);
          break;
        case "start":
          this.starts.push(e);
          break;
        case "stop":
          this.stops.push(e);
          break;
        case "note":
          this.notes.push({ time: e.time as number, text: String(e.text) });
          break;
      }
    }
    this.version++;
  }

  private truncate(n: number) {
    this.iteration.length = n;
    this.steps.length = n;
    this.time.length = n;
    this.hours.length = n;
    this.saved.length = n;
    for (const c of this.cols.values()) c.length = n;
  }

  private addIter(e: Obj) {
    const it = e.iteration as number;
    const n = this.iteration.length;
    if (n && it <= this.iteration[n - 1]) {
      // Replayed iterations after a resume: keep everything before `it`
      let lo = 0;
      let hi = n;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (this.iteration[mid] < it) lo = mid + 1;
        else hi = mid;
      }
      this.truncate(lo);
    }
    const i = this.iteration.length;
    this.iteration.push(it);
    this.steps.push(e.total_steps as number);
    this.time.push(e.time as number);
    const secs = typeof e["time/iteration_s"] === "number" ? (e["time/iteration_s"] as number) : 0;
    this.hours.push((i ? this.hours[i - 1] : 0) + secs / 3600);
    this.saved.push(e.saved === true);
    for (const [k, col] of this.cols) {
      const v = e[k];
      col.push(typeof v === "number" ? v : null);
    }
    for (const k in e) {
      if (this.cols.has(k) || !k.includes("/")) continue;
      const v = e[k];
      if (typeof v !== "number") continue;
      const col: Col = new Array(i).fill(null);
      col.push(v);
      this.cols.set(k, col);
    }
  }

  /** A shallow copy sharing the columns: a new identity for reactive code after an update */
  clone(): RunHistory {
    return Object.assign(Object.create(RunHistory.prototype), this);
  }

  col(key: string): Col {
    return this.cols.get(key) ?? new Array(this.length).fill(null);
  }

  keys(prefix: string): string[] {
    return [...this.cols.keys()].filter((k) => k.startsWith(prefix)).sort();
  }

  /** The newest non-null value of a column */
  latest(key: string): number | null {
    const c = this.cols.get(key);
    if (!c) return null;
    for (let i = c.length - 1; i >= 0; i--) if (c[i] != null) return c[i];
    return null;
  }

  /** Mean of the last `n` non-null values */
  recent(key: string, n: number): number | null {
    const c = this.cols.get(key);
    if (!c) return null;
    let sum = 0;
    let k = 0;
    for (let i = c.length - 1; i >= 0 && k < n; i--) {
      if (c[i] != null) {
        sum += c[i]!;
        k++;
      }
    }
    return k ? sum / k : null;
  }

  /** Sum of a column over everything */
  total(key: string): number {
    const c = this.cols.get(key);
    let s = 0;
    if (c) for (const v of c) if (v != null) s += v;
    return s;
  }
}

/** Exponential moving average that skips gaps and is debiased at the start (like TensorBoard) */
export function smooth(col: Col, weight: number): Col {
  if (weight <= 0) return col;
  const out: Col = new Array(col.length);
  let last = 0;
  let k = 0;
  for (let i = 0; i < col.length; i++) {
    const v = col[i];
    if (v == null || !Number.isFinite(v)) {
      out[i] = null;
      continue;
    }
    last = last * weight + (1 - weight) * v;
    k++;
    out[i] = last / (1 - Math.pow(weight, k));
  }
  return out;
}

/** Rolling sum over the last `n` entries (for counts such as goals) */
export function rollingSum(col: Col, n: number): Col {
  const out: Col = new Array(col.length);
  let s = 0;
  for (let i = 0; i < col.length; i++) {
    s += col[i] ?? 0;
    if (i >= n) s -= col[i - n] ?? 0;
    out[i] = s;
  }
  return out;
}

/** Loads a run's whole history (in chunks), then keeps it current with `poll` */
export class HistoryFeed {
  history = new RunHistory();
  offset = 0;
  constructor(
    public dir: string,
    private read: (dir: string, offset: number) => Promise<{ offset: number; reset: boolean; data: Obj[] }>,
  ) {}

  /** Reads what's new; returns true if anything changed */
  async poll(): Promise<boolean> {
    let changed = false;
    for (let guard = 0; guard < 64; guard++) {
      const chunk = await this.read(this.dir, this.offset);
      if (chunk.reset) {
        this.history = new RunHistory();
        changed = true;
      }
      const more = chunk.offset !== this.offset && chunk.data.length > 0;
      this.offset = chunk.offset;
      if (chunk.data.length) {
        this.history.add(chunk.data);
        changed = true;
      }
      if (!more) break;
    }
    return changed;
  }
}
