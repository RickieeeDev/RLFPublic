# PPO screening experiments

These opt-in configurations leave `configs/soccar_1v1.toml` unchanged. They all use
102,400 transitions per iteration, minibatches of 25,600 and two PPO epochs: eight
optimizer updates per full iteration. Each runs 120 iterations and saves on exit.
This is a short screening budget, not evidence of converged playing strength.

- `soccar_baseline.toml`: current architecture and collection settings.
- `soccar_staggered.toml`: real startup warm-up in eight shuffled, balanced cohorts.
- `soccar_actor512.toml`: four 512-wide actor layers; critic remains four 1,024-wide layers.
- `soccar_horizon50.toml`: 1,024 arenas / 2,048 agents, 50 steps per rollout.
- `soccar_horizon100.toml`: 512 arenas / 1,024 agents, 100 steps per rollout.

```powershell
cargo build --release -p train -p eval
target\release\train.exe configs\experiments\soccar_baseline.toml
target\release\train.exe configs\experiments\soccar_staggered.toml
target\release\eval.exe target\experiments\soccar_staggered_seed17 target\experiments\soccar_baseline_seed17 --pairs 64 --seconds 60 --seed 101 --output target\evaluation\staggered-v-baseline.toml
```

Use a **fresh checkpoint directory for every repeat and seed**. These configs use
`resume = false`; do not reuse an existing experiment folder and append unrelated
metrics. For further seeds, change both `seed` and `checkpoint_dir`. Increase
`max_iterations` for longer studies, or remove it to run until STOP/q. When resuming,
the limit counts additional iterations in the current invocation.

Startup staggering is controlled by `[episodes] stagger_startup = true` and is off
by default. At initialization, each arena advances with seeded legal random actions
by 0, 25, ..., 175 decisions for the baseline configuration. The horizon is the
shorter episode timeout, and the cohort stride is the rollout length. These are
real simulator steps: terminal conditions, reward state and auto-resets all run.
Warm-up transitions are excluded from PPO data and training-step counters. Initial
partial episodes are excluded from return/length means; every end and goal after
collection begins is counted, so reset-wave plots do not hide these events.
The startup log reports the extra simulated decisions.
Normal episode auto-resets are never re-staggered.

Compare aggregate elapsed time and full-update SPS, not the mean of displayed SPS.
KL-stopped iterations may perform fewer updates; track `policy_minibatches_run`,
`value_minibatches_run` and `kl_stopped`. Measure total time including startup when
comparing short experiments.
For total environment interactions, include the reported warm-up decisions and,
with overlap enabled, the one prefetched rollout beyond the training-step counter.

For learning comparisons, use the same frozen opponent snapshots, evaluation seeds,
side swaps and scenario mix. Start with several training seeds and expand promising
variants. A smaller actor can improve SPS while reducing final skill. Changing its
shape requires a new run or deliberate distillation, not resuming the old checkpoint.

For independent ablations, set `[ppo] continue_critic_after_kl = true` to retain the
normal critic budget after a finite actor KL stop, or `fresh_gae = true` to prepare
targets with the learner's current critic. Both default to false. Compare each alone
before combining them, with identical seeds, network shapes and interaction budgets.
`fresh_gae` also works with the production `shared_network = true` mode. Shared mode
requires matching hidden shapes/common initial LR and rejects critic-only continuation:
changing the shared trunk through critic gradients also changes the actor. Start in a new
checkpoint directory, never overwrite or implicitly convert a separate-model run.

Research basis: [staggered resets](https://arxiv.org/html/2511.21011),
[parallel data collection](https://arxiv.org/html/2506.03404v1), and
[actor/critic capacity](https://arxiv.org/html/2006.05990).
