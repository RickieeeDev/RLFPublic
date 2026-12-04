// Every key the train app accepts (apps/train/src/main.rs, crates/env/src/reward_config.rs,
// apps/train/src/wandb.rs), with its default and what it does. The train app rejects unknown
// keys, so the editor flags any key not listed here.
import type { Json, Obj } from "./api";

export type FieldKind = "int" | "float" | "bool" | "string" | "select" | "ints" | "strings" | "path";

export interface Field {
  key: string;
  label: string;
  kind: FieldKind;
  default: Json;
  help: string;
  options?: string[];
  min?: number;
  max?: number;
  step?: number;
  /** Shown after the input */
  unit?: string;
  /** Only shown when this predicate on the section holds */
  when?: (section: Obj) => boolean;
}

export interface Group {
  title: string;
  fields: Field[];
}

export interface Section {
  /** "" = top level */
  key: string;
  title: string;
  intro?: string;
  groups: Group[];
}

export const MODES = ["soccar", "hoops", "heatseeker", "snowday", "dropshot"];

export const GENERAL: Section = {
  key: "",
  title: "General",
  groups: [
    {
      title: "Run",
      fields: [
        { key: "checkpoint_dir", label: "Checkpoint folder", kind: "path", default: "", help: "Where checkpoints, the run history and the console log go. Each run needs its own folder." },
        { key: "resume", label: "Resume", kind: "bool", default: true, help: "Continue from the checkpoint folder if it already has a checkpoint." },
        { key: "seed", label: "Seed", kind: "int", default: -1, min: -1, help: "-1 picks a fresh random seed each run (printed at startup). 0 or more gives a reproducible run." },
        { key: "max_iterations", label: "Stop after", kind: "int", default: null, min: 1, unit: "iterations", help: "Save and exit after this many iterations in this invocation. Empty runs until stopped." },
      ],
    },
    {
      title: "Simulation",
      fields: [
        { key: "tick_skip", label: "Tick skip", kind: "int", default: 8, min: 1, max: 120, unit: "ticks", help: "Physics ticks (120 Hz) per decision. 8 gives 15 decisions/s, 6 gives 20/s. Play and eval must use the same value." },
        { key: "meshes", label: "Collision meshes", kind: "path", default: "collision_meshes", help: "Folder with the soccar, hoops and dropshot meshes." },
        { key: "threads", label: "Worker threads", kind: "int", default: 0, min: 0, help: "Rayon threads for the simulation. 0 uses all cores." },
      ],
    },
    {
      title: "Saving and output",
      fields: [
        { key: "checkpoint_every", label: "Save every", kind: "int", default: 20, min: 1, unit: "iterations", help: "A checkpoint is also saved when the run stops." },
        { key: "report_every", label: "Console report every", kind: "int", default: 10, min: 1, unit: "iterations", help: "Plain console output (used when the GUI starts the run): iterations per report." },
        { key: "tui", label: "Terminal dashboard", kind: "bool", default: true, help: "Full-screen dashboard when started from a terminal. Runs started here always use plain output." },
        { key: "tui_fps", label: "Dashboard redraws", kind: "float", default: 2, min: 0.2, max: 30, step: 0.5, unit: "per s", help: "Lower leaves more CPU for the simulation.", when: (s) => s.tui !== false },
      ],
    },
  ],
};

export const EPISODES: Section = {
  key: "episodes",
  title: "Episodes",
  intro: "A goal ends an episode. Timeouts cut it short and the value of the last state is bootstrapped.",
  groups: [
    {
      title: "Length",
      fields: [
        { key: "timeout_seconds", label: "Timeout", kind: "float", default: 300, min: 1, unit: "game s", help: "Truncate an episode after this much game time." },
        { key: "no_touch_seconds", label: "No-touch timeout", kind: "float", default: 30, min: 1, unit: "game s", help: "Truncate when nobody has touched the ball for this long." },
      ],
    },
    {
      title: "Starts",
      fields: [
        { key: "kickoff_weight", label: "Kickoff", kind: "float", default: 1, min: 0, step: 0.1, help: "Relative chance of starting from a random standard kickoff." },
        { key: "random_weight", label: "Random field", kind: "float", default: 1, min: 0, step: 0.1, help: "Relative chance of a random start: ball anywhere and moving, cars grounded with random heading, speed and boost." },
        { key: "stagger_startup", label: "Stagger startup", kind: "bool", default: false, help: "Warm the arenas up in rollout-sized cohorts before the first collection, so episodes don't all end together." },
      ],
    },
  ],
};

export interface RewardDef {
  key: string;
  label: string;
  default: number;
  help: string;
  /** Settings that only matter when this reward is on */
  modifiers?: Field[];
}

export const REWARDS: RewardDef[] = [
  { key: "goal", label: "Goal", default: 10, help: "+1 when your team scores, −1 when it concedes." },
  {
    key: "touch",
    label: "Ball touch",
    default: 0.5,
    help: "1 on steps where the car touches the ball, plus the height bonus × ball height (0 at rest, 1 at the ceiling).",
    modifiers: [{ key: "touch_height_bonus", label: "Height bonus", kind: "float", default: 0, step: 0.1, help: "Extra per unit of ball height." }],
  },
  { key: "vel_to_ball", label: "Velocity to ball", default: 0.05, help: "Car velocity toward the ball / max car speed, in [−1, 1]." },
  { key: "ball_to_goal", label: "Ball to goal", default: 0.1, help: "Ball velocity toward the opponent goal / max ball speed, in [−1, 1]." },
  { key: "face_ball", label: "Face ball", default: 0.01, help: "Cosine between the car's nose and the direction to the ball." },
  { key: "speed", label: "Speed", default: 0, help: "Car speed / max car speed." },
  { key: "save_boost", label: "Save boost", default: 0, help: "√(boost / 100)." },
  { key: "boost_pickup", label: "Boost pickup", default: 0, help: "Boost gained this step / 100. Spending is not penalized." },
  {
    key: "kickoff",
    label: "Kickoff",
    default: 0,
    help: "Once per kickoff, on the first touch: 1 for each car that touched, −penalty for the cars of the team that didn't.",
    modifiers: [{ key: "kickoff_penalty", label: "Losing penalty", kind: "float", default: 1, step: 0.1, help: "Paid by each car of the team that lost the kickoff." }],
  },
  {
    key: "air_dribble",
    label: "Air dribble",
    default: 0,
    help: "Chains of airborne taps: tap k ≥ 2 pays (1 + height bonus · h) · (k − 1) · (1 + roll bonus · roll). Glueing the ball to the car costs the glue penalty per second.",
    modifiers: [
      { key: "air_dribble_roll_bonus", label: "Roll bonus", kind: "float", default: 0.5, step: 0.1, help: "Extra for spinning about the nose between taps." },
      { key: "air_dribble_height_bonus", label: "Height bonus", kind: "float", default: 0, step: 0.1, help: "Extra per unit of ball height." },
      { key: "air_dribble_finish_bonus", label: "Finish bonus", kind: "float", default: 2, step: 0.1, help: "Per chained tap when the dribble ends in a goal." },
      { key: "air_dribble_glue_penalty", label: "Glue penalty", kind: "float", default: 1, step: 0.1, help: "Per second of contact that lasts across steps." },
    ],
  },
  {
    key: "team_spacing",
    label: "Team spacing",
    default: 0,
    help: "Team play penalty (≤ 0), 0 without an alive teammate: clumping, double commits and an uncovered goal. Best with its own shaping [w, 0, 0]: the opponents' spacing isn't the car's doing.",
    modifiers: [
      { key: "team_spacing_clump", label: "Clump", kind: "float", default: 0.5, step: 0.1, help: "(1 − d/1500)² for the nearest teammate closer than 1500 uu." },
      { key: "team_spacing_double_commit", label: "Double commit", kind: "float", default: 1, step: 0.1, help: "1 − t for a car driving at the ball while a teammate arrives sooner." },
      { key: "team_spacing_coverage", label: "Coverage", kind: "float", default: 1, step: 0.1, help: "When no teammate is between the ball and the own goal." },
    ],
  },
  { key: "demo", label: "Demolition", default: 0, help: "+1 per demo inflicted, −1 when demoed." },
  { key: "air", label: "Airborne", default: 0, help: "1 while airborne." },
];

export const REWARD_SHAPING: Field[] = [
  { key: "team_spirit", label: "Team spirit", kind: "float", default: 0, min: 0, max: 1, step: 0.05, help: "0 = each car gets its own reward, 1 = the team average. Used by rewards without their own shaping." },
  { key: "opp_scale", label: "Opponent scale", kind: "float", default: 1, min: 0, max: 1, step: 0.05, help: "Subtracts this × the opponents' mean reward. 1 makes a reward zero-sum. Used by rewards without their own shaping." },
];

export const PPO: Section = {
  key: "ppo",
  title: "PPO",
  groups: [
    {
      title: "Rollout",
      fields: [
        { key: "steps_per_iter", label: "Steps per agent", kind: "int", default: 128, min: 1, unit: "per iteration", help: "Steps collected per agent per iteration. Rollout size = this × agents." },
        { key: "epochs", label: "Epochs", kind: "int", default: 2, min: 1, help: "Passes over each rollout." },
        { key: "minibatch_size", label: "Minibatch", kind: "int", default: 16384, min: 1, unit: "samples", help: "Samples per gradient step." },
      ],
    },
    {
      title: "Objective",
      fields: [
        { key: "gamma", label: "Discount γ", kind: "float", default: 0.99, min: 0, max: 1, step: 0.001, help: "" },
        { key: "gae_lambda", label: "GAE λ", kind: "float", default: 0.95, min: 0, max: 1, step: 0.01, help: "" },
        { key: "clip", label: "Clip ε", kind: "float", default: 0.2, min: 0, step: 0.01, help: "PPO ratio clip." },
        { key: "ent_coef", label: "Entropy bonus", kind: "float", default: 0.01, min: 0, step: 0.001, help: "" },
        { key: "max_grad_norm", label: "Max grad norm", kind: "float", default: 0.5, min: 0, step: 0.1, help: "Global gradient-norm clip, per network (joint in shared mode)." },
        { key: "target_kl", label: "Target KL", kind: "float", default: 0.03, min: 0, step: 0.005, help: "Stop policy updates when the checked approx-KL exceeds 1.5 × this." },
        { key: "kl_check_minibatch", label: "Check KL every minibatch", kind: "bool", default: false, help: "Check before each minibatch update instead of only after each epoch." },
        { key: "continue_critic_after_kl", label: "Keep training critic after KL stop", kind: "bool", default: false, help: "Separate networks only: finish the critic's updates after the actor stopped on KL.", when: (s) => s.shared_network !== true },
        { key: "fresh_gae", label: "Fresh GAE", kind: "bool", default: false, help: "Recompute values, bootstraps and GAE with the current critic before updating." },
      ],
    },
    {
      title: "Learning rate",
      fields: [
        { key: "policy_lr", label: "Policy", kind: "float", default: 5e-4, min: 0, step: 1e-5, help: "Adam (β 0.9 / 0.999, ε 1e-8)." },
        { key: "value_lr", label: "Value", kind: "float", default: 5e-4, min: 0, step: 1e-5, help: "Must equal the policy rate in shared mode." },
        { key: "adaptive_policy_lr", label: "Adapt to KL", kind: "bool", default: false, help: "Raise or lower the policy rate by 1.5× per epoch to track the target KL." },
        { key: "policy_lr_min", label: "Minimum", kind: "float", default: null, min: 0, step: 1e-5, help: "Empty = 0.1 × the policy rate.", when: (s) => s.adaptive_policy_lr === true },
        { key: "policy_lr_max", label: "Maximum", kind: "float", default: null, min: 0, step: 1e-5, help: "Empty = 3 × the policy rate.", when: (s) => s.adaptive_policy_lr === true },
      ],
    },
    {
      title: "Networks",
      fields: [
        { key: "shared_network", label: "Shared trunk", kind: "bool", default: false, help: "One network with actor and value outputs, one Adam. Needs equal hidden shapes and learning rates, and its own checkpoint folder." },
        { key: "shared_value_coef", label: "Value weight", kind: "float", default: 1, min: 0, step: 0.1, help: "Value-loss weight in the shared objective.", when: (s) => s.shared_network === true },
        { key: "policy_hidden", label: "Policy layers", kind: "ints", default: [512, 512], help: "Hidden layer widths." },
        { key: "value_hidden", label: "Value layers", kind: "ints", default: [512, 512], help: "Hidden layer widths." },
        { key: "activation", label: "Activation", kind: "select", options: ["relu", "leaky_relu", "tanh"], default: "relu", help: "leaky_relu uses slope 0.01." },
      ],
    },
    {
      title: "Normalization",
      fields: [
        { key: "normalize_obs", label: "Normalize observations", kind: "bool", default: true, help: "Running mean/std, clipped to ±10." },
        { key: "scale_rewards", label: "Scale rewards", kind: "bool", default: true, help: "Divide rewards by the running RMS of discounted returns." },
      ],
    },
    {
      title: "Throughput",
      fields: [
        { key: "overlap", label: "Overlap collection and training", kind: "bool", default: true, help: "Collect the next rollout while training on this one." },
        { key: "pipeline", label: "Pipeline CPU and GPU", kind: "bool", default: true, help: "Step half the arenas while the GPU runs the other half's inference." },
        { key: "cuda_graphs", label: "CUDA graphs", kind: "bool", default: true, help: "Replay each half-step's inference as one recorded graph." },
      ],
    },
  ],
};

export const WANDB: Section = {
  key: "wandb",
  title: "Weights & Biases",
  intro: "Logs through the official wandb Python package. Training never waits for it.",
  groups: [
    {
      title: "Logging",
      fields: [
        { key: "enabled", label: "Log to wandb", kind: "bool", default: false, help: "" },
        { key: "project", label: "Project", kind: "string", default: "rlf", help: "" },
        { key: "entity", label: "Entity", kind: "string", default: "", help: "Team or user. Empty = your default." },
        { key: "name", label: "Run name", kind: "string", default: "", help: "Empty = the checkpoint folder's name." },
        { key: "group", label: "Group", kind: "string", default: "", help: "" },
        { key: "tags", label: "Tags", kind: "strings", default: [], help: "Comma separated." },
        { key: "python", label: "Python", kind: "string", default: "python", help: "Python executable that has the wandb package." },
        { key: "log_every", label: "Point every", kind: "int", default: 1, min: 1, unit: "iterations", help: "Combines iterations: counts are summed, the rest averaged." },
      ],
    },
  ],
};

export const ARENA_KEYS = ["mode", "blue", "orange", "count"];

/** Known keys per section, for flagging the rest */
export function knownKeys(): Record<string, Set<string>> {
  const fields = (s: Section) => new Set(s.groups.flatMap((g) => g.fields.map((f) => f.key)));
  const top = fields(GENERAL);
  for (const k of ["arenas", "episodes", "rewards", "ppo", "wandb"]) top.add(k);
  const rewards = new Set<string>(REWARD_SHAPING.map((f) => f.key));
  for (const r of REWARDS) {
    rewards.add(r.key);
    for (const m of r.modifiers ?? []) rewards.add(m.key);
  }
  return { "": top, episodes: fields(EPISODES), ppo: fields(PPO), wandb: fields(WANDB), rewards };
}

/** A reward's setting from the config: weight, and its own shaping if given as [w, spirit, opp] */
export function rewardSpec(v: Json | undefined, def: number): { weight: number; shaping: [number, number] | null } {
  if (Array.isArray(v) && v.length === 3) return { weight: Number(v[0]), shaping: [Number(v[1]), Number(v[2])] };
  if (typeof v === "number") return { weight: v, shaping: null };
  return { weight: def, shaping: null };
}

export function sectionOf(cfg: Obj, key: string): Obj {
  if (!key) return cfg;
  const s = cfg[key];
  return s && typeof s === "object" && !Array.isArray(s) ? (s as Obj) : {};
}

export function valueOf(cfg: Obj, section: string, f: Field): Json {
  const s = sectionOf(cfg, section);
  return f.key in s ? s[f.key] : f.default;
}

export interface Arena {
  mode: string;
  blue: number;
  orange: number;
  count: number;
}

export function arenas(cfg: Obj): Arena[] {
  const a = cfg.arenas;
  if (!Array.isArray(a)) return [];
  return a.map((g) => {
    const o = (g ?? {}) as Obj;
    return { mode: String(o.mode ?? "soccar"), blue: Number(o.blue ?? 1), orange: Number(o.orange ?? 1), count: Number(o.count ?? 1) };
  });
}

function num(cfg: Obj, section: string, key: string, def: number): number {
  const v = sectionOf(cfg, section)[key];
  return typeof v === "number" ? v : def;
}

/** What a config adds up to: agent count, rollout size, game time per iteration */
export function summarize(cfg: Obj) {
  const groups = arenas(cfg);
  const numArenas = groups.reduce((s, g) => s + g.count, 0);
  const agents = groups.reduce((s, g) => s + g.count * (g.blue + g.orange), 0);
  const tickSkip = num(cfg, "", "tick_skip", 8);
  const steps = num(cfg, "ppo", "steps_per_iter", 128);
  const minibatch = num(cfg, "ppo", "minibatch_size", 16384);
  const epochs = num(cfg, "ppo", "epochs", 2);
  const samples = steps * agents;
  return {
    numArenas,
    agents,
    samples,
    decisionsPerSec: 120 / tickSkip,
    gameSecsPerIter: (steps * tickSkip) / 120,
    minibatches: minibatch > 0 ? Math.floor(samples / minibatch) : 0,
    updates: minibatch > 0 ? Math.floor(samples / minibatch) * epochs : 0,
    modes: [...new Set(groups.map((g) => g.mode))],
  };
}

export interface Problem {
  level: "error" | "warn";
  text: string;
  section?: string;
}

/** What the train app would reject, and combinations that are likely mistakes */
export function problems(cfg: Obj, others: { path: string; checkpoint_dir: string | null }[], self: string): Problem[] {
  const out: Problem[] = [];
  const known = knownKeys();
  for (const [section, keys] of Object.entries(known)) {
    const s = sectionOf(cfg, section);
    for (const k of Object.keys(s)) {
      if (section === "" && k === "arenas") continue;
      if (!keys.has(k)) out.push({ level: "error", text: `Unknown key ${section ? section + "." : ""}${k}: the train app rejects it.`, section });
    }
  }
  if (typeof cfg.checkpoint_dir !== "string" || !cfg.checkpoint_dir.trim()) out.push({ level: "error", text: "Set a checkpoint folder.", section: "" });
  const groups = arenas(cfg);
  if (!groups.length) out.push({ level: "error", text: "Add at least one arena group.", section: "arenas" });
  groups.forEach((g, i) => {
    if (!MODES.includes(g.mode)) out.push({ level: "error", text: `Arena group ${i + 1}: unknown mode "${g.mode}".`, section: "arenas" });
    if (g.blue < 0 || g.blue > 3 || g.orange < 0 || g.orange > 3 || g.blue + g.orange === 0) out.push({ level: "error", text: `Arena group ${i + 1}: teams need 0–3 cars each, at least one car in total.`, section: "arenas" });
    if (g.count < 1) out.push({ level: "error", text: `Arena group ${i + 1}: count must be at least 1.`, section: "arenas" });
  });
  const ep = sectionOf(cfg, "episodes");
  if (num(cfg, "episodes", "kickoff_weight", 1) <= 0 && num(cfg, "episodes", "random_weight", 1) <= 0) out.push({ level: "error", text: "Episodes: kickoff or random start needs a weight above 0.", section: "episodes" });
  for (const k of ["timeout_seconds", "no_touch_seconds"]) if (k in ep && !(Number(ep[k]) > 0)) out.push({ level: "error", text: `Episodes: ${k} must be positive.`, section: "episodes" });
  for (const k of ["tick_skip", "checkpoint_every", "report_every"]) if (k in cfg && !(Number(cfg[k]) > 0)) out.push({ level: "error", text: `${k} must be positive.`, section: "" });

  const ppo = sectionOf(cfg, "ppo");
  const shared = ppo.shared_network === true;
  if (shared) {
    const ph = JSON.stringify(ppo.policy_hidden ?? [512, 512]);
    const vh = JSON.stringify(ppo.value_hidden ?? [512, 512]);
    if (ph !== vh) out.push({ level: "error", text: "Shared trunk needs the same policy and value layers.", section: "ppo" });
    if (num(cfg, "ppo", "policy_lr", 5e-4) !== num(cfg, "ppo", "value_lr", 5e-4)) out.push({ level: "error", text: "Shared trunk needs equal policy and value learning rates.", section: "ppo" });
    if (ppo.continue_critic_after_kl === true) out.push({ level: "error", text: "Shared trunk can't keep training the critic after a KL stop.", section: "ppo" });
  }
  const act = ppo.activation;
  if (act != null && !["relu", "leaky_relu", "tanh"].includes(String(act).toLowerCase())) out.push({ level: "error", text: `Unknown activation "${act}".`, section: "ppo" });
  const d = summarize(cfg);
  if (d.agents > 0 && num(cfg, "ppo", "minibatch_size", 16384) > d.samples) out.push({ level: "warn", text: `The minibatch (${num(cfg, "ppo", "minibatch_size", 16384)}) is larger than the rollout (${d.samples} samples): no full gradient step per epoch.`, section: "ppo" });
  if (d.agents > 0 && d.samples % num(cfg, "ppo", "minibatch_size", 16384) !== 0 && d.minibatches > 0) out.push({ level: "warn", text: `The rollout (${d.samples}) is not a multiple of the minibatch: the last ${d.samples % num(cfg, "ppo", "minibatch_size", 16384)} samples of each epoch are left over.`, section: "ppo" });

  const dir = typeof cfg.checkpoint_dir === "string" ? cfg.checkpoint_dir.replace(/\\/g, "/").replace(/\/$/, "") : "";
  for (const o of others) {
    if (o.path !== self && o.checkpoint_dir && o.checkpoint_dir.replace(/\\/g, "/").replace(/\/$/, "") === dir) {
      out.push({ level: "warn", text: `${o.path} uses the same checkpoint folder: the two would resume each other's run.`, section: "" });
    }
  }
  return out;
}
