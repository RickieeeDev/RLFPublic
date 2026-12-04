// The metrics a run's history holds (apps/train/src/wandb.rs `metrics`), with titles and formats
import { num, pct, si } from "./format";

export interface MetricDef {
  key: string;
  title: string;
  fmt: (v: number) => string;
  note?: string;
  range?: [number, number];
}

const secs = (v: number) => (v >= 10 ? v.toFixed(1) : v.toFixed(2)) + " s";

export const METRICS: Record<string, MetricDef> = {
  "speed/sps": { key: "speed/sps", title: "Steps per second", fmt: si },
  "speed/collect_sps": { key: "speed/collect_sps", title: "Collection", fmt: si },
  "speed/train_sps": { key: "speed/train_sps", title: "Training", fmt: si },
  "time/iteration_s": { key: "time/iteration_s", title: "Iteration", fmt: secs },
  "time/collect_s": { key: "time/collect_s", title: "Collection", fmt: secs },
  "time/collect_env_s": { key: "time/collect_env_s", title: "Physics", fmt: secs },
  "time/collect_inference_s": { key: "time/collect_inference_s", title: "Inference", fmt: secs },
  "time/train_s": { key: "time/train_s", title: "Training", fmt: secs },
  "game/episodes": { key: "game/episodes", title: "Episodes", fmt: (v) => num(v) },
  "game/goals_blue": { key: "game/goals_blue", title: "Blue goals", fmt: (v) => num(v) },
  "game/goals_orange": { key: "game/goals_orange", title: "Orange goals", fmt: (v) => num(v) },
  "game/mean_return": { key: "game/mean_return", title: "Mean return", fmt: (v) => num(v, { sign: true }), note: "0 by construction when every reward is zero-sum" },
  "game/blue_return": { key: "game/blue_return", title: "Blue team return", fmt: (v) => num(v, { sign: true }) },
  "game/episode_length_s": { key: "game/episode_length_s", title: "Episode length", fmt: (v) => v.toFixed(1) + " s", note: "game seconds" },
  "learn/policy_loss": { key: "learn/policy_loss", title: "Policy loss", fmt: (v) => num(v) },
  "learn/entropy": { key: "learn/entropy", title: "Entropy", fmt: (v) => v.toFixed(3), note: "max ln 90 ≈ 4.50" },
  "learn/approx_kl": { key: "learn/approx_kl", title: "Approx KL", fmt: (v) => v.toFixed(4) },
  "learn/clip_fraction": { key: "learn/clip_fraction", title: "Clip fraction", fmt: (v) => pct(v) },
  "learn/value_loss": { key: "learn/value_loss", title: "Value loss", fmt: (v) => num(v) },
  "learn/explained_variance": { key: "learn/explained_variance", title: "Explained variance", fmt: (v) => v.toFixed(3), note: "1 = perfect" },
  "learn/policy_grad_norm": { key: "learn/policy_grad_norm", title: "Policy", fmt: (v) => num(v) },
  "learn/value_grad_norm": { key: "learn/value_grad_norm", title: "Value", fmt: (v) => num(v) },
  "learn/policy_epochs": { key: "learn/policy_epochs", title: "Actor epochs", fmt: (v) => num(v) },
  "learn/value_epochs": { key: "learn/value_epochs", title: "Critic epochs", fmt: (v) => num(v) },
  "learn/policy_minibatches": { key: "learn/policy_minibatches", title: "Actor", fmt: (v) => num(v) },
  "learn/value_minibatches": { key: "learn/value_minibatches", title: "Critic", fmt: (v) => num(v) },
  "learn/policy_lr": { key: "learn/policy_lr", title: "Policy learning rate", fmt: (v) => v.toExponential(2) },
  "learn/kl_stopped": { key: "learn/kl_stopped", title: "KL stops", fmt: (v) => pct(v, 0), note: "share of iterations", range: [0, 1] },
};

export function metric(key: string): MetricDef {
  if (METRICS[key]) return METRICS[key];
  if (key.startsWith("reward/")) return { key, title: rewardTitle(key.slice(7)), fmt: (v) => num(v, { sign: true }) };
  return { key, title: key, fmt: (v) => num(v) };
}

export function rewardTitle(name: string): string {
  return name.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
}

/** Metrics offered for comparing runs */
export const COMPARABLE = [
  "game/blue_return",
  "game/episode_length_s",
  "game/mean_return",
  "learn/entropy",
  "learn/approx_kl",
  "learn/clip_fraction",
  "learn/value_loss",
  "learn/explained_variance",
  "learn/policy_loss",
  "learn/policy_lr",
  "speed/sps",
  "time/iteration_s",
];
