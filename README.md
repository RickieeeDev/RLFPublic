# rlf

A from-scratch reinforcement learning framework in Rust for training Rocket League bots with PPO.

- **Simulation**: [RocketSim](https://crates.io/crates/rocketsim): thousands of arenas stepped in parallel on the CPU, in all five game modes and any team size from 1v1 to 3v3.
- **Learning**: PPO with separate policy/value networks or a shared actor/critic trunk. It is written by hand with no ML framework: a CPU MLP with explicit backprop, plus its own CUDA kernels (GEMM, losses, sampling, Adam) called through raw CUDA driver API bindings.
- **Throughput**: collection overlaps training, CPU env stepping is pipelined with GPU inference, inference is replayed as CUDA graphs, and the rollout stays on the GPU end to end.
- **Numerics**: ordered FP32 matrix products, compensated reductions, and GPU kernels that reproduce the CPU reference bit for bit where it matters. All of this is covered by tests.

---

## Contents

- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Workspace layout](#workspace-layout)
- [Training](#training)
  - [Configuration reference](#configuration-reference)
  - [Output, checkpoints and stopping](#output-checkpoints-and-stopping)
  - [Reading the metrics](#reading-the-metrics)
- [The desktop app: `gui`](#the-desktop-app-gui)
- [Watching a policy: `play`](#watching-a-policy-play)
- [Benchmarks: `bench`](#benchmarks-bench)
- [How it works](#how-it-works)
  - [Environment](#environment)
  - [PPO](#ppo)
  - [The training loop and its parallelism](#the-training-loop-and-its-parallelism)
  - [Neural networks and CUDA](#neural-networks-and-cuda)
  - [Numerical precision](#numerical-precision)
- [Extending](#extending)
- [Testing](#testing)
- [Known limitations](#known-limitations)

---

## Requirements

| | |
|---|---|
| Rust | 1.95+ (edition 2024) |
| GPU | NVIDIA with CUDA. Training requires it. |
| CUDA toolkit | `nvcc` is needed to build `rlf-cuda` (and therefore `train`, `play` and `bench`) |
| Host compiler | On Windows, MSVC (Visual Studio 2019/2022 or Build Tools). On Linux, the system compiler. |
| Collision meshes | Dumped from Rocket League with [RLArenaCollisionDumper](https://github.com/ZealanL/RLArenaCollisionDumper), placed in `collision_meshes/` |
| Viewer (optional) | `cargo install --locked rocketsim_viewer --version 0.3.2`, used by `play` |

The project is developed on Windows with an AMD Zen 4 CPU and an RTX 50xx GPU. It also builds on Linux (`/usr/local/cuda`).

### Build settings worth knowing

- `.cargo/config.toml` compiles with `-C target-cpu=native`. The CPU GEMM relies on hardware FMA, and AVX-512 is used when the CPU has it. Binaries built this way may not run on a different CPU.
- The release profile uses fat LTO, `codegen-units = 1` and `panic = "abort"`.
- Tests run at `opt-level = 3` because they check numerics on the same code paths as release builds.

### CUDA build variables

`crates/cuda/build.rs` compiles `kernels/nn.cu` into one fatbin that is embedded in the binary.

| Variable | Default | Meaning |
|---|---|---|
| `CUDA_PATH` | newest install under `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA`, else `/usr/local/cuda` | CUDA toolkit root |
| `RLF_CUDA_ARCH` | `120` (RTX 50xx) | Compute capability, e.g. `89` for RTX 40xx or `86` for RTX 30xx. Native SASS plus PTX is emitted, so newer GPUs can JIT the PTX. |
| `RLF_CCBIN` | newest MSVC `Hostx64\x64` on Windows | Folder containing the host compiler |

Kernels are compiled with IEEE-precise division and square root, with denormals kept (`-prec-div=true -prec-sqrt=true -ftz=false`).

---

## Quick start

```sh
# 1. Put the dumped meshes in place: collision_meshes/soccar, collision_meshes/hoops, collision_meshes/dropshot
# 2. Set your GPU's architecture if it isn't an RTX 50xx
set RLF_CUDA_ARCH=89                # Windows cmd   (Linux: export RLF_CUDA_ARCH=89)

# 3. Train
cargo run --release -p train -- configs/soccar_1v1.toml

# 4. Watch it, live, in another terminal (reloads whenever a new checkpoint is saved)
cargo run --release -p play -- checkpoints/soccar_1v1
```

Press `q` in the training dashboard to save and exit. The next run with `resume = true` continues from the checkpoint.

Or do all of this from the desktop app, which also checks your setup on first start: see [The desktop app](#the-desktop-app-gui).

---

## Workspace layout

```
rlf/
├── Cargo.toml            workspace (crates/*, apps/*)
├── .cargo/config.toml    target-cpu=native
├── configs/
│   └── soccar_1v1.toml   example training config
├── crates/
│   ├── common/           rlf-common: RNG, compensated sums, running statistics
│   ├── nn/               rlf-nn:     CPU MLP, GEMM, Adam, init, model I/O
│   ├── cuda/             rlf-cuda:   CUDA driver bindings, kernels, GPU MLP / ops
│   ├── env/              rlf-env:    RocketSim env pool, obs, actions, rewards, terminals, setters
│   └── ppo/              rlf-ppo:    PPO trainer, rollout buffer, normalization, checkpoints
└── apps/
    ├── train/            training binary with a terminal dashboard
    ├── play/             watch or play against a checkpoint in rocketsim-viewer
    ├── eval/             frozen-policy evaluation between checkpoints
    ├── bench/            throughput benchmarks
    ├── bot/              plays a checkpoint in Rocket League through RLBot
    └── gui/              desktop app (Tauri): configs, runs, play, eval, bench, builds
```

Dependency graph:

```
common ◄── nn ◄── cuda ◄──┐
   ▲        ▲              ├── ppo ◄── train, play
   └─────── env ◄──────────┘
```

| Crate | Key items |
|---|---|
| `rlf-common` | `Rng` (xoshiro256++, with `fork` for independent streams), `CompSum` (double-word compensated sum), `fsum`, `RunningStats` (mergeable mean/variance, serializable) |
| `rlf-nn` | `Mlp` (flat parameter buffer, hand-written forward/backward), `Workspace`, `Activation` (Identity, ReLU, LeakyReLU, Tanh), `gemm` (parallel CPU GEMM), `Adam`, `clip_grad_norm`, `init::init_orthogonal`, `io::{save, load}` |
| `rlf-cuda` | `Gpu`, `DeviceBuffer`, `HostBuffer` (pinned), `GraphExec`, `GpuMlp`, `ops::{gemm, gemm_ex, col_sums, norm_ctl, GpuAdam, ppo_policy_loss_to, ppo_value_loss_to, normalize_obs, sample_actions, gather_rows, …}` |
| `rlf-env` | `EnvPool`, `EnvConfig`, `EnvComponents`, `StepBuffers`, `GameState`, traits `ObsBuilder` / `ActionParser` / `RewardFn` / `TerminalCondition` / `StateSetter` and their default implementations |
| `rlf-ppo` | `Trainer`, `PpoConfig`, `IterStats`, `VecEnv` trait, `Rollout`, `ObsNormalizer`, `RewardScaler`, `checkpoint::{load_policy, read_state}`, `CartPole` |

---

## Training

```sh
cargo run --release -p train -- <config.toml>
# or, after building:
target/release/train configs/soccar_1v1.toml
```

At startup the trainer prints the GPU, arena and agent counts, network shapes, steps per iteration and the seed. With `seed = -1` the seed it prints can be put back into the config to repeat the run exactly.

### Configuration reference

Unknown keys are an error, so typos don't fail silently. Every section except `[[arenas]]` is optional.

#### Top level

| Key | Default | Meaning |
|---|---|---|
| `seed` | `-1` | `-1` picks a fresh random seed each run. `0` or more gives a fixed, reproducible run. |
| `meshes` | `"collision_meshes"` | Collision mesh folder |
| `checkpoint_dir` | (required) | Where checkpoints go |
| `checkpoint_every` | `20` | Save every N iterations |
| `resume` | `true` | Continue from `checkpoint_dir` if it contains a checkpoint |
| `tick_skip` | `8` | Physics ticks (120 Hz) per decision. `8` gives 15 decisions/s, `6` gives 20/s. |
| `threads` | `0` | Rayon worker threads (`0` = all cores) |
| `tui` | `true` | Full-screen live dashboard. Falls back to plain lines when stdout is not a terminal. |
| `tui_fps` | `2` | Dashboard redraws per second. Lower leaves more CPU for the simulation. |
| `report_every` | `10` | Plain output (`tui = false`): iterations per report |

#### `[[arenas]]` (repeatable)

Any mix of modes and team sizes can train together. Every agent shares one policy, and the observation tells it which mode it is in.

| Key | Meaning |
|---|---|
| `mode` | `soccar`, `hoops`, `heatseeker`, `snowday` or `dropshot` |
| `blue`, `orange` | Cars per team (0–3, at least one car in total) |
| `count` | Number of such arenas |

```toml
[[arenas]]
mode = "soccar"
blue = 1
orange = 1
count = 2048

[[arenas]]
mode = "hoops"
blue = 2
orange = 2
count = 256
```

More arenas means more agents per step, which spreads fixed per-step overheads (kernel launches, synchronization) over more samples.

#### `[episodes]`

| Key | Default | Meaning |
|---|---|---|
| `timeout_seconds` | `300` | Truncate an episode after this much game time |
| `no_touch_seconds` | `30` | Truncate when nobody has touched the ball for this long |
| `kickoff_weight` | `1.0` | Relative probability of starting from a random standard kickoff |
| `random_weight` | `1.0` | Relative probability of starting from a random field: ball anywhere and moving, cars grounded with random heading, speed and boost |

A goal *terminates* the episode (no future value). Timeouts *truncate* it, and the value of the final state is bootstrapped (see [PPO](#ppo)).

#### `[rewards]`

Each component's weight multiplies its raw value. A weight of `0` removes the component entirely.

| Key | Default | Raw value per step |
|---|---|---|
| `goal` | `10.0` | +1 when your team scores, −1 when it concedes |
| `touch` | `0.5` | 1 on steps where the car touches the ball, plus `touch_height_bonus` × ball height (0 at rest, 1 at the ceiling) |
| `touch_height_bonus` | `0.0` | (modifier for `touch`) |
| `vel_to_ball` | `0.05` | Car velocity toward the ball / max car speed, in [−1, 1] |
| `ball_to_goal` | `0.1` | Ball velocity toward the opponent goal / max ball speed, in [−1, 1] |
| `face_ball` | `0.01` | Cosine between the car's nose and the direction to the ball |
| `speed` | `0.0` | Car speed / max car speed |
| `save_boost` | `0.0` | √(boost / 100) |
| `boost_pickup` | `0.0` | Boost gained this step / 100 (spending isn't penalized) |
| `demo` | `0.0` | +1 per demo inflicted, −1 when demoed |
| `air` | `0.0` | 1 while airborne |
| `team_spacing` | `0.0` | Team play penalty (≤ 0), 0 without an alive teammate. Sum of three parts, each in [0, 1] times its scale: **clump** (1 − d/1500)² for the nearest teammate closer than 1500 uu; **double commit** 1 − t for a car driving at the ball (≥ 300 uu/s, arriving in t < 1 s) while a teammate arrives sooner (the first man is never penalized); **coverage** when no teammate is between the ball and the own goal: min(1, g/1500) × threat², g how far the most goal-side car is ahead of the ball and threat the ball's position from the opponent's back wall (0) to the own (1), given to every teammate but the one nearest the ball. Distances scale with the field length per mode. Best with its own shaping `[w, 0.0, 0.0]`: the opponents' spacing isn't the car's doing. |
| `team_spacing_clump` | `0.5` | (modifier for `team_spacing`) |
| `team_spacing_double_commit` | `1.0` | (modifier for `team_spacing`) |
| `team_spacing_coverage` | `1.0` | (modifier for `team_spacing`) |
| `team_spirit` | `0.0` | Default team spirit: 0 = each car gets its own reward, 1 = team average |
| `opp_scale` | `1.0` | Default opponent penalty: subtracts this × the opponents' mean reward. `1` makes a reward zero-sum. |

Team shaping is applied to each reward component on its own, before weighting:

```
r_i ← (1 − team_spirit)·r_i + team_spirit·mean(own team) − opp_scale·mean(opponents)
```

A reward given as a plain weight (`touch = 10.0`) uses the default `team_spirit` and `opp_scale` above. To give a reward its own shaping, write `[weight, team_spirit, opp_scale]`:

```toml
[rewards]
team_spirit = 0.0
opp_scale = 0.0            # by default, rewards are not zero-sum...
goal = [250.0, 0.0, 1.0]   # ...but goals are fully zero-sum
touch = [10.0, 0.3, 0.5]   # 30% shared with the team, half of the opponents' touch reward subtracted
vel_to_ball = 2.0          # own reward only (the defaults)
```

When every reward is zero-sum (`opp_scale = 1`), the mean episode return is 0 by construction, so watch the blue team's return and the goal counts instead.

#### `[ppo]`

| Key | Default | Meaning |
|---|---|---|
| `steps_per_iter` | `128` | Steps collected **per agent** per iteration. Rollout size = this × agents. |
| `epochs` | `2` | Passes over each rollout |
| `minibatch_size` | `16384` | Samples per gradient step |
| `gamma` | `0.99` | Discount factor |
| `gae_lambda` | `0.95` | GAE λ |
| `clip` | `0.2` | PPO ratio clip ε |
| `ent_coef` | `0.01` | Entropy bonus |
| `policy_lr`, `value_lr` | `5e-4` | Adam learning rates (β = 0.9 / 0.999, ε = 1e-8) |
| `shared_network` | `false` | Share every hidden layer, with one combined actor/value output, joint gradient clipping and one Adam state |
| `shared_value_coef` | `1.0` | Value-gradient weight in the shared objective, applied once before joint clipping |
| `max_grad_norm` | `0.5` | Global gradient-norm clip, applied per network |
| `target_kl` | `0.03` | Stop policy updates when checked approx-KL exceeds 1.5 × this. The Rust API can disable the guard with `None`. |
| `kl_check_minibatch` | `false` | Check before each minibatch update instead of only after each epoch |
| `continue_critic_after_kl` | `false` | Separate networks only: after finite policy KL rejection, finish the ordinary critic budget without further actor updates |
| `fresh_gae` | `false` | Prepare values, truncation bootstraps and GAE with the current learner critic before either optimizer updates |
| `policy_hidden`, `value_hidden` | `[512, 512]` | Hidden layer widths |
| `activation` | `"relu"` | `relu`, `leaky_relu` (slope 0.01) or `tanh` |
| `normalize_obs` | `true` | Running mean/std normalization of observations, clipped to ±10 |
| `scale_rewards` | `true` | Divide rewards by the running RMS of discounted returns |
| `overlap` | `true` | Collect the next rollout while training on this one |
| `pipeline` | `true` | Step half of the arenas on the CPU while the GPU runs the other half's inference |
| `cuda_graphs` | `true` | Replay each half-step's inference as one recorded CUDA graph |

Advantages are always normalized to mean 0 and std 1 over the whole rollout.

`continue_critic_after_kl` and `fresh_gae` remain opt-in. Compare variants with fixed seeds,
fresh checkpoint directories and the same interaction budget. These choices change the
learning algorithm, not FP32 precision.

Shared mode is fully GPU-resident in `train`, including overlapping collection, pipelining and
inference graphs. It requires identical actor/critic hidden shapes and equal initial learning
rates. Its objective is `policy_loss + shared_value_coef * value_loss`, with one global gradient
clip and one optimizer. A KL stop freezes both heads and the trunk, so combining
`shared_network = true` with `continue_critic_after_kl = true` is rejected. Adaptive LR, if enabled,
adjusts the common optimizer. `fresh_gae` works in either architecture; it does not remove actor
policy lag and costs another shared forward when replacing cached collection values.

The ready-to-run shared configuration is [`configs/soccar_1v1_shared.toml`](configs/soccar_1v1_shared.toml).
It keeps the tested 4096-arena / 4×1024 setup and writes to its own
`checkpoints/soccar_1v1_shared` directory. The original separate configuration is unchanged.
Use separate consoles for training and watching:

- Train or resume a shared run: `train.bat configs\soccar_1v1_shared.toml`
- Watch after the first saved checkpoint: `viz.bat checkpoints\soccar_1v1_shared`
- Save and stop that run: `stop.bat checkpoints\soccar_1v1_shared`

Sizing example (`configs/soccar_1v1.toml`): 4096 arenas × 2 cars = 8192 agents, and `steps_per_iter = 25` gives 204,800 samples per iteration. `minibatch_size = 25600` then means 8 gradient steps per epoch.

### Output, checkpoints and stopping

Everything is written to `checkpoint_dir`:

| File | Contents |
|---|---|
| `snapshots/<iteration>-<id>/` | One complete checkpoint per save (the newest 2 are kept): |
| &nbsp;&nbsp;`policy.mlp`, `value.mlp` | Network shapes, activations and parameters (`rlf_nn::io` format) |
| &nbsp;&nbsp;`policy.adam`, `value.adam` | Separate mode: Adam first/second moments and accepted-step counts |
| &nbsp;&nbsp;`shared.adam` | Shared mode: one physical optimizer for trunk and both heads; replaces the two separate optimizer files |
| &nbsp;&nbsp;`state.bin` | Iteration, total steps, observation-normalization and reward-scaling statistics |
| &nbsp;&nbsp;`rng.bin` | Random-stream states (sampling, shuffling), so a resumed run continues them |
| `latest` | Name of the newest complete snapshot |
| `metrics.jsonl` | The run's history, one JSON line per iteration (the same metrics as wandb) plus a `start` line per invocation, notes and a `stop` line on a clean exit. Appended to on resume. The desktop app charts runs from it. |
| `train.log` | Console output, for runs started from the desktop app |
| `evals/` | Evaluation reports written by the desktop app's Evaluate page |
| `wandb_run_id`, `wandb_bridge.*`, `wandb/` | Weights & Biases run id, bridge script and its log, local wandb files |

A save writes a whole new snapshot folder first and only then switches `latest` to it (written to a temporary name and renamed), so a crash mid-save leaves the previous snapshot in use. Older checkpoints with the files directly in `checkpoint_dir` still load.

Resuming requires matching architecture, full network shapes and activations. Shared and separate
training checkpoints are not silently converted: use a new `checkpoint_dir` when changing mode.
Mixed or incomplete optimizer layouts are rejected before model mutation. Fixed learning-rate
overrides in the current config remain authoritative; adaptive schedules resume the saved rate
within their configured bounds. Shared snapshots still export ordinary `policy.mlp` and
`value.mlp` inference models, so `play`, `eval`, RLBot and CPU-only `load_policy` need no shared
optimizer knowledge.

**Stopping cleanly** (each option finishes the current iteration, saves and exits):
- Press `q`, `Esc` or `Ctrl+C` in the dashboard (`s` saves without stopping), or
- create a file named `STOP` in the checkpoint folder. This works without the dashboard too.

A file named `SAVE` in the checkpoint folder saves after the current iteration and keeps training (it is removed once acted on).

### Reading the metrics

The dashboard shows a row per iteration with these columns. The plain-text output (`tui = false`) prints a report every `report_every` iterations (default 10) instead, with the same quantities averaged over those iterations (episode length and blue return weighted by episodes, goals summed), plus the slowest-part speed breakdown, optimizer updates, KL stops, learning-rate changes and the mean raw value of each reward component per step. Routine notes (learning-rate changes, KL stops) are counted in the report rather than printed.

| Column | Meaning |
|---|---|
| `steps`, `sps` | Total agent steps, and steps per second this iteration |
| `ep len` | Mean episode length in game seconds |
| `goals` | Blue–orange goals scored this iteration |
| `blue` | Blue team's mean episode return (informative under zero-sum rewards) |
| `entropy` | Policy entropy (the maximum for 90 actions is ln 90 ≈ 4.50) |
| `kl` | Approximate KL(old ‖ new), E[(r − 1) − ln r] |
| `clip` | Fraction of samples whose ratio left [1 − ε, 1 + ε] |
| `v loss` | Value loss, ½·mean((V − target)²) |
| `expl` | Explained variance of the value net on the rollout (1 = perfect) |

With `overlap` on, the speeds and timings describe the work done *during* the iteration. Everything else (episodes, goals, returns, reward components, losses, explained variance) describes the rollout trained on, which was collected one iteration earlier.

### Weights & Biases

With `[wandb] enabled = true`, the train app starts a small Python bridge (`wandb_bridge.py`, written to the checkpoint folder) that logs through the official `wandb` package (`python -m pip install wandb`, then `wandb login` once). Training never waits for it: if wandb falls behind, points are dropped, and if the bridge stops, training continues without it. A resumed run continues the same wandb run.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Log to Weights & Biases |
| `project` | `"rlf"` | wandb project |
| `entity` | `""` | Team or user name (empty = your default) |
| `name` | `""` | Run name (empty = the checkpoint folder's name) |
| `group`, `tags` | `""`, `[]` | Run group and tags |
| `python` | `"python"` | Python executable that has the `wandb` package |
| `log_every` | `1` | One point per N iterations: episodes and goals are added up, everything else averaged |

Logged per point, with total steps as the x-axis: `speed/` (sps, collection and training speed), `time/` (iteration, collection, physics, inference, training), `game/` (episodes, goals per team, mean and blue return, episode length in seconds), `learn/` (policy and value loss, entropy, approx KL, clip fraction, explained variance, gradient norms, epochs run) and `reward/<name>` per reward component. The run config holds the whole config file plus resolved values (seed, agents, network sizes, GPU).

Optimizer work is reported separately: `learn/policy_epochs`, `learn/value_epochs`,
`learn/policy_minibatches` and `learn/value_minibatches` replace the ambiguous
`learn/epochs` and `learn/minibatches`. Epoch counts mean epochs with at least one counted
minibatch. W&B averages these per-iteration counts within a logging window; the console
summary sums them over its window. The dashboard's `ep` and `mb` pairs are actor/critic.
A high SPS during a KL-stopped iteration is not evidence of faster learning.
Separate mode counts optimizer submissions; shared mode counts accepted joint updates for both
heads. Both shared gradient-norm metrics describe the same joint norm, not two independent norms.
Epoch-level checks do not roll back earlier updates.

---

## The desktop app: `gui`

A desktop app for everything above: edit configs, start, watch and stop training, compare runs, and run play, eval and bench without a terminal. It is a [Tauri](https://tauri.app) app: the back end is a crate in this workspace (`apps/gui`), the front end (Svelte, in `apps/gui/ui`) needs Node.js to build.

**Installer (Windows).** One setup `.exe` for another machine (or your own):

```sh
cd apps/gui/ui && npm install && npm run installer
# -> target/release/bundle/nsis/rlf_0.1.0_x64-setup.exe
```

Running it installs the app for the current user (no administrator rights), with a Start menu entry and, on its last page, a desktop shortcut. The rlf files (crates, apps, configs) are packed inside the app; on first start it puts them in `%APPDATA%\rlf`, where they are built, trained and edited. A newer app updates them on request (Settings or setup) and keeps every file you changed. The setup check can install Rust, the C++ Build Tools and the CUDA toolkit (via rustup and winget) and import collision meshes from a folder.

**Updates.** The app checks GitHub for a newer release when it starts and every few hours, and offers it in a popup (Settings > Check for updates does it on demand). Updating downloads the new installer, checks its signature, installs it and restarts; the new version then brings the rlf files in `%APPDATA%\rlf` up to date, keeping files you edited.

To publish a release, push a version tag. The `Release` workflow (`.github/workflows/release.yml`) builds the installer on Windows, signs it and publishes it with the update info (`latest.json`):

```sh
git tag v0.2.0 -m "What changed (shown in the update popup)"
git push origin v0.2.0
```

This needs, once: the repository to be public (installed apps download releases without logging in), and the updater's private key as the secret `TAURI_SIGNING_PRIVATE_KEY` (`gh secret set TAURI_SIGNING_PRIVATE_KEY < ~/.tauri/rlf-updater.key`). Its public half is in `apps/gui/tauri.conf.json`. Keep a backup of the private key: without it, installed apps accept no further updates.

**From this checkout**, the app uses the checkout itself instead:

```sh
cd apps/gui/ui && npm install && npm run build   # once, and after changing the front end
cargo run --release -p gui
```

On first start a setup check walks through what training needs on the machine and fixes what it can: the rlf folder, Rust, the MSVC host compiler, the CUDA toolkit, the GPU (and the `RLF_CUDA_ARCH` that matches it), collision meshes, the RocketSim viewer, wandb (optional) and the built apps. Settings > Run setup again repeats it.

| Page | What it does |
|---|---|
| Runs | Every checkpoint folder, live or finished, whether started from the app or a terminal. Per run: a summary, charts of the game, learning, rewards and speed (x axis in steps, iterations or training time, with smoothing), the console, snapshots, evaluations, the config it ran with, and its notes. Save now, save and stop, force quit, resume. |
| Compare | Up to 8 runs on shared axes |
| Configs | A form for every config key with its default and meaning, checks for what `train` would reject (unknown keys, shared-trunk constraints, team sizes) and likely mistakes (minibatch larger than the rollout, two configs sharing a checkpoint folder), derived numbers (agents, samples and gradient steps per iteration), and a raw TOML view. Saving keeps comments and layout. |
| Play, Evaluate, Benchmarks | Forms for `play`, `eval` and `bench`, with their output. Eval reports go to the candidate's `evals/` folder and are listed per run. |
| Code | An editor for the rlf files: file tree, tabs, syntax highlighting (Rust, TOML, CUDA, Python), find and replace, search across files, new / rename / delete. Build from there; compiler errors in any output are links to the line. |
| Build | `cargo build --release` of the apps, showing which are missing or older than the source |

Training started from the app runs as its own process with its output in `train.log`, so it keeps going through an app update; closing the app asks every run that is training to save and stop. The app finds runs again from the checkpoint folder. Charts come from `metrics.jsonl`, so runs started from a terminal show up too. Play, eval, bench and builds end with the app.

Front-end work with hot reload: run `npm run dev` in `apps/gui/ui`, then `cargo run -p gui --no-default-features` (the window then loads the dev server instead of the built files).

---

## Watching a policy: `play`

```sh
cargo run --release -p play -- [checkpoint_dir] [options]
```

`play` runs the policy on the CPU (no GPU needed at runtime) and streams the game to `rocketsim-viewer` in real time. It starts the viewer if one isn't already running; set `ROCKETSIM_VIEWER` to point at the executable if it's not on `PATH`.

| Option | Default | Meaning |
|---|---|---|
| `checkpoint_dir` | `checkpoints/soccar_1v1` | Checkpoint to load |
| `--mode` | `soccar` | Game mode |
| `--blue`, `--orange` | `1`, `1` | Team sizes |
| `--greedy` | off | Take the most likely action instead of sampling |
| `--speed` | `1.0` | Playback speed |
| `--tick-skip` | `8` | Should match the training config |
| `--episode-secs` | `300` | Start a new kickoff after this long |
| `--reload-secs` | `10` | How often to check the checkpoint for changes |
| `--meshes` | `collision_meshes` | Mesh folder |
| `--camera` | `follow1` | `follow1`, `birds`, `director`, `auto1` or `free` |

How it behaves:
- **Live reload**: when `policy.mlp` changes on disk, the new policy is loaded, so you can watch a training run improve.
- **Take over a car**: press any driving key in the viewer while following a car, and you drive it. Control returns to the policy 2 s after you stop.
- **Viewer actions**: *reset* starts a new kickoff, *launch* sends the ball up, *dribble* drops the ball onto your car.
- After a goal the game runs on for 2 s before the next kickoff. Goals and the score are printed to the terminal.

---

## Benchmarks: `bench`

```sh
cargo run --release -p bench -- <command> [--key value ...]
```

| Command | Measures | Options (defaults) |
|---|---|---|
| `sim` | Raw RocketSim ticks/s with random controls | `--mode soccar` (also `void`), `--team-size 1`, `--arenas 256`, `--tick-skip 8`, `--seconds 10`, `--threads`, `--meshes` |
| `env` | Full `EnvPool` steps/s (physics + obs + rewards + resets) | `--mode`, `--team-size 1`, `--arenas 512`, `--seconds 6`, `--threads`, `--meshes` |
| `nn` | CPU MLP forward / backward / Adam samples/s | `--batch 16384`, `--seconds 3`, `--threads` |
| `gpu` | GPU MLP forward / forward+backward+Adam samples/s | `--batch 16384`, `--seconds 3` |
| `contention` | Inference latency while training runs on another stream | none |
| `kernels` | GEMM throughput at the shapes a training minibatch runs | `--rows 32768`, `--shapes` |
| `learner` | Synthetic two-network minibatch replay, with and without per-kernel timing synchronization | `--rows 25600`, `--width 1024`, `--depth 4`, `--reps 6` |
| `ppo` | Production trainer on seeded CartPole: interactions and time to the training episode-length threshold | `--seeds 5`, `--iterations 80`, `--shared 0`, `--shared-value-coef 1`, `--continue-critic 0`, `--fresh-gae 0`, `--epochs 8`, `--minibatch 2048`, `--agents 64`, `--steps 128`, `--width 64`, `--depth 2` |
| `shared` | Shared-trunk versus separate actor/critic under the same synchronous reference PPO loop | `--shared 0\|1`, `--env cartpole\|soccar`, `--seeds 5`, `--iterations 80`, `--width 64`, `--depth 2`, `--value-coef 1`, `--eval-steps`, `--measure-only 0`, `--reps 20` |

`bench ppo --shared 1` exercises the real production path. In contrast, `bench shared` remains
an isolated synchronous reference experiment, not a training checkpoint format. Its alternatives
use host PPO losses: shared mode combines actor and weighted value gradients before one joint
clip/Adam step; separate mode clips and optimizes independently. Every hidden layer is shared
in the shared alternative. Both stop on KL. Its `--target-kl` is the direct rejection threshold.
Held-out evaluation freezes normalization, uses independent seeds and reports unfinished
episodes as censored.

```sh
# Same five seeds and fixed training budget, different actor/critic architecture
cargo run --release -p bench -- shared --shared 0 --seeds 5 --iterations 80
cargo run --release -p bench -- shared --shared 1 --seeds 5 --iterations 80

# Production-sized network work only; repeat with --shared 1
cargo run --release -p bench -- shared --shared 0 --env soccar --width 1024 --depth 4 --minibatch 25600 --measure-only 1 --reps 12

# Independent learning variants and sample-reuse/minibatch sweeps
cargo run --release -p bench -- ppo --fresh-gae 1 --continue-critic 1 --seeds 5
cargo run --release -p bench -- ppo --epochs 4 --minibatch 1024 --seeds 5

# Real GPU-resident shared trainer, with and without current-critic targets
cargo run --release -p bench -- ppo --shared 1 --seeds 5
cargo run --release -p bench -- ppo --shared 1 --fresh-gae 1 --seeds 5
```

The network-only probe includes host input/output/gradient transfers but excludes physics and PPO
loss evaluation; fixed output gradients measure compute cost, not learning quality. The Soccar
reference experiment prints its reward and termination settings, which differ from the production
config. Do not compare its reported throughput directly with `train` SPS, or treat self-play goals
as an opponent win rate. CartPole results likewise do not establish Rocket League playing strength.

---

## How it works

### Environment

`EnvPool` owns many RocketSim `Arena`s and steps them in parallel with rayon. Agents are numbered arena by arena, blue cars first, and every agent is one row in the batch.

Per step, for each arena:
1. Each car's action index is mapped to `CarControls` by the `ActionParser`.
2. The arena advances `tick_skip` physics ticks. Events (ball touches, demos, bumps, boost pickups) are recorded into `GameState`. A goal stops the ticking early.
3. The `RewardFn` writes one reward per car.
4. Every `TerminalCondition` is checked; *terminated* wins over *truncated*. On truncation the final observation is saved to `final_obs` for value bootstrapping.
5. If the episode ended, it is logged (length, returns, scorer) and the arena is reset through the `StateSetter`. Auto-reset means `obs` always holds the observation the agent acts on next.

Each arena gets its own clone of the reward, terminal and setter prototypes (they keep per-episode state) and its own RNG stream forked from the seed. RocketSim's internal RNG is seeded too, so a fixed seed reproduces a run bit for bit.

**Observations** (`DefaultObs`, 360 floats). One layout serves every mode and team size up to 3v3, always from the acting car's team perspective:

| Block | Size |
|---|---|
| Mode one-hot | 5 |
| Ball position, velocity, angular velocity | 9 |
| Heatseeker target direction, Dropshot charge level and target direction | 3 |
| Boost pad active flags (padded to 34) | 34 |
| Dropshot tiles, own side then opponent side (0 / 0.5 / 1) | 140 |
| Own previous controls | 8 |
| Self: position, velocity, angular velocity, forward, up, boost, on ground, has flip, demoed, supersonic, then ball position and velocity in the car's local frame | 26 |
| 2 ally slots + 3 opponent slots, nearest first: present flag, car features, position and velocity relative to self in the local frame | 5 × 27 |

Orange sees the field rotated 180° about Z, so both teams always attack +Y. Boost pads and Dropshot tiles are reordered to their mirrored partners, so each slot means the same place relative to the car's own goal. Missing slots are zero. Positions and velocities are scaled by 1/2300, angular velocity by 1/π, and boost by 1/100.

**Actions** (`DiscreteActions`, 90 actions). A fixed, de-duplicated table:
- **Ground (24)**: throttle × steer × handbrake, with boost only at full throttle. Steer doubles as yaw.
- **Air (66)**: pitch × yaw × roll × jump × boost. A jump uses only pitch and roll, since they set the flip direction. Pure-yaw inputs are left to the ground set. Throttle follows boost so wheels keep driving on contact.

**Game modes**: `ModeInfo` holds per-mode geometry: field extent, floor height, goal targets, the boost pad mirror table and the spawn area. Soccar, Heatseeker and Snowday use the soccar meshes; Hoops and Dropshot have their own.

### PPO

Standard clipped-surrogate PPO (Schulman et al. 2017), with separate MLPs by default or an optional shared trunk:

- **Initialization**: orthogonal with gain √2 for hidden layers. The policy output uses gain 0.01, giving a near-uniform initial action distribution; the value output uses 1.0.
- **Policy loss**: `−mean(min(r·A, clip(r, 1±ε)·A)) − ent_coef·mean(H)`, with gradients derived by hand with respect to the logits. They are checked against finite differences in f64.
- **Value loss**: `½·mean((V − R)²)`, without value clipping.
- **GAE**: `A_t = δ_t + γλ(1 − d_t)A_{t+1}` computed backward over the rollout, with returns `R = A + V`.
- **Truncation**: when an episode is cut by a timeout, `γ·V(final_obs)` is added to the last reward and the step is marked done. This treats the cut as "the future would have been worth V" rather than "the future is worth 0".
- **Reward scaling**: rewards are divided by the running RMS of each agent's discounted return. RMS rather than std, so a constant reward doesn't divide by ~0.
- **Observation normalization**: running per-feature mean and std (merged exactly across parallel chunks), applied as `clip((x − μ)/max(σ, 0.1), ±10)`. The std floor keeps features that were constant so far (the ally slots of a 1v1 run) from being blown up to the clip when they start varying. The statistics count at most the last ~10M samples (older ones are weighted down), so they follow the current arena mix, e.g. after adding 2v2 to a 1v1 run.
- **Early stopping**: checked approximate KL above 1.5 × `target_kl` stops further actor updates. `kl_check_minibatch` checks before updates; otherwise checking happens after each epoch. With separate networks, `continue_critic_after_kl` can leave the remaining fixed-target critic budget intact. Shared mode stops both heads and the trunk. Nonfinite rejection never permits critic-only continuation.
- **Gradient safety**: gradients are clipped per network or jointly in shared mode. A nonfinite-gradient rejection preserves parameters, moments **and Adam's accepted-step count**; the following valid update does not consume a missing step's bias correction. Shared updates also reject nonfinite policy/value loss statistics on the GPU.

### The training loop and its parallelism

The trainer is split into a **`Collector`**, which steps the envs and acts with an inference-only copy of the networks, and a **`Learner`**, which owns the trainable networks and their optimizers.

**Overlap** (`overlap = true`):

```
iteration k:   ┌ worker thread: collect rollout k+1 (CPU physics + GPU inference) ┐
               └ main thread:   train on rollout k (GPU)                           ┘
               then sync the collector's network copy from the learner
```

An iteration costs approximately max(collect, train) instead of their sum. Rollout k+1 is collected by the policy from before update k. Stored behavior log-probabilities provide the action importance ratios, but do not eliminate policy lag or its learning tradeoffs; KL checks monitor that drift.

**Pipelining** (`pipeline = true`) splits the arenas into halves A and B at an arena boundary:

```
GPU:  infer A │ infer B  │ infer A  │ infer B  │ ...
CPU:          │ step A   │ step B   │ step A   │ ...
```

While the CPU steps one half with its fresh actions, the GPU computes the other half's actions.

**Per step on the GPU** (a single host wait per half-step):
1. Raw observations are copied into pinned memory and uploaded by DMA, together with the current normalization mean and 1/std.
2. A kernel normalizes them straight into the GPU rollout buffer.
3. The policy forward pass runs.
4. A kernel samples the actions with per-agent xoshiro256++ streams (the same generator as the CPU) and writes actions and log-probs into the rollout.
5. Only the actions are downloaded, into pinned memory.

With `cuda_graphs = true`, steps 1–5 for each half are recorded once (on the second run, when every buffer has its final size) and replayed as a single graph launch instead of ~14 separate submissions. If capture fails, the trainer notes it and falls back to normal launches.

**Value targets**: separate mode evaluates the frozen collector critic in 16k-row chunks after
collection. Shared mode already produces values alongside action logits, so it reuses those
values and runs only the missing truncation/last-state forwards. Shared bootstrap batches stay
within a warmed inference batch to preserve captured workspace addresses. With `fresh_gae`,
the collector retains scaled rewards and historically normalized bootstrap observations; the
learner prepares targets once using its current critic before optimization. Shared fresh mode
does not store/copy the stale collection values it will replace. True terminations never bootstrap.

**Training** never copies observations back to the host. Each minibatch is gathered on the GPU from the rollout using a shuffled index buffer. Forward, loss, backward, gradient-norm/clip/finite gate and Adam run on the GPU. Statistics are downloaded once per epoch; optional pre-minibatch KL checks additionally download the policy statistics before backward/Adam. Actor and critic losses are sample-weighted independently when their accepted update counts differ.

**GPU scheduling**: every OS thread gets its own non-blocking CUDA stream, so collection and training run concurrently on the GPU. While both are active, the collector uses high-priority streams and the learner submits in finer-grained chunks, so latency-bound inference isn't stuck behind a long training queue.

### Neural networks and CUDA

**`rlf-nn` (CPU)**: an MLP whose parameters live in one flat buffer (per layer: `W` row-major `out × in`, then `b`), so the optimizer, clipping and checkpoints each work on a single slice. The backward pass is written by hand. Activation derivatives are computed from the outputs (valid for ReLU, LeakyReLU and tanh). The GEMM is a parallel, FMA-based kernel. The CPU path is used by `play`, by tests as the reference, and by `bench nn`.

**`rlf-cuda` (GPU)**:
- `driver.rs`: minimal hand-written CUDA driver API bindings (context, module, memory, streams, launches, graph capture). There is no `cudarc` or CUDA runtime dependency. `DeviceBuffer<T>` (4-byte elements) and pinned `HostBuffer<T>` provide synchronous and explicitly-unsafe async transfers.
- `kernels/nn.cu`: tiled GEMM in all four transpose layouts, with 128×64 and 128×128 tiles at 256 or 512 threads. Aligned Tn weight gradients use direct 16-byte asynchronous global-to-shared copies on compute capability 8.0+, preserving the same two stages, FMA/fold order and reductions; unsupported alignment uses register staging. There is deterministic split-k reduction for long inner dimensions, and fused epilogues (bias + activation in the forward; activation derivative + bias-gradient column sums in the backward). It also contains the elementwise, reduction, Adam, PPO loss, normalization and sampling kernels.
- `GpuMlp`: the same parameter layout and math as `rlf_nn::Mlp`, with device-resident activations for backprop.
- `GpuAdam`: the accepted-step counter lives on the GPU. Reusable windows of 1024 native CPU bias coefficients preserve the platform's exact `powi` rounding; ordinary updates have no host readback. Window exhaustion or a beta change synchronizes/refills the cache, while an LR change does not. Scalar preparation is fused into norm control in the production path. Optimizer graph replay beyond its captured window or after replacement is unsupported and fails rather than using stale coefficients; collection/inference graphs are unaffected.

### Numerical precision

Everything is f32, with the error controlled rather than ignored:
- Reductions use `CompSum`, a double-word compensated sum, on CPU and GPU. GEMM uses ordered blocked FP32 FMAs and compensated split-K reduction. Async staging changes data movement, not the arithmetic or its order.
- GAE uses one fused multiply-add per step. Because γλ < 1, earlier errors are damped, so the error stays at a few ulps regardless of rollout length.
- Log-softmax subtracts the max and sums compensated, so it is accurate for any logit range. Sampling scales the uniform draw by the actual probability total, so inverse-CDF sampling is exact even when probabilities sum to 1 ± ε.
- GPU kernels that must match the CPU use explicit `_rn` intrinsics. Finite normalization, sampling, Adam and gradient clipping match their CPU counterparts bit for bit. Adam coefficients are computed with native host `powi`: replacing it with a different GPU power algorithm can change rounding, even when both return f32.

---

## Extending

The environment is assembled from trait objects in `EnvComponents`:

```rust
let components = EnvComponents {
    obs: Arc::new(DefaultObs),
    actions: Arc::new(DiscreteActions::new()),
    reward: Box::new(CombinedReward::new(vec![
        (Box::new(GoalReward::default()), 10.0),
        (Box::new(MyReward), 0.2),
    ]).with_team_shaping(0.0, 1.0)),
    terminals: vec![Box::new(GoalScored), Box::new(Timeout::new(4500))],
    setter: Box::new(KickoffSetter),
};
let pool = EnvPool::new(&configs, components, "collision_meshes", seed)?;
let mut trainer = Trainer::new(pool, PpoConfig::default(), &Gpu::new(0)?);
loop { let stats = trainer.iterate(); /* ... */ }
```

**Custom reward**: implement `RewardFn` on a `Clone` type. Each arena gets its own clone, so per-episode state (like `prev` in `BoostPickupReward`) is safe.

```rust
#[derive(Clone, Default)]
struct MyReward;
impl RewardFn for MyReward {
    fn name(&self) -> &str { "mine" }                    // column name in logs/CSV
    fn reset(&mut self, state: &GameState, info: &ModeInfo) {}
    fn compute(&mut self, state: &GameState, info: &ModeInfo, out: &mut [f32]) {
        for (o, car) in out.iter_mut().zip(&state.cars) { /* one value per car */ }
    }
}
```

The other extension points follow the same pattern:

| Trait | Implement | Built-ins |
|---|---|---|
| `ObsBuilder` | `obs_dim`, `build(state, info, car, out)` | `DefaultObs` |
| `ActionParser` | `num_actions`, `parse(action, state, car)` | `DiscreteActions` |
| `TerminalCondition` | `reset`, `check → Option<Done::{Terminated, Truncated}>` | `GoalScored`, `Timeout`, `NoTouchTimeout` |
| `StateSetter` | `reset(arena, info, rng)` | `KickoffSetter`, `RandomSetter`, `WeightedSetter` |

Changing the observation or action space changes the network's input or output size, so it needs a fresh run (or a new `checkpoint_dir`). The `train` binary currently wires up `DefaultObs`, `DiscreteActions` and the reward components listed above. New components must be added to `apps/train/src/main.rs` (`build_reward` and the `Rewards` struct) to be configurable from TOML.

**Non-Rocket-League environments**: the trainer is generic over the `VecEnv` trait (batched step with auto-reset). Implementing `split_point` and `step_range` is optional and enables pipelining. `rlf_ppo::cartpole::CartPole` is a complete, minimal example.

---

## Testing

```sh
cargo test --release            # everything
cargo test -p rlf-nn            # CPU-only crates
cargo test -p rlf-ppo --test learn -- --nocapture   # watch PPO learn CartPole
```

| Suite | What it checks | Needs |
|---|---|---|
| `nn/tests/precision.rs` | GEMM and MLP forward/backward against an f64 reference and finite differences, long-K precision, orthogonal init, Adam formula, bit-exact checkpoint round trip | — |
| `cuda/tests/parity.rs` | Every GEMM layout and tile size against f64; GPU MLP vs CPU; fused epilogue = separate passes; determinism; Adam, gradient norm and clipping bit-identical to the CPU; stream cleanup | GPU |
| `env/tests/env.rs` | Action table validity, pad mirror involution, mirrored goals, team-symmetric kickoff observations, goal detection and attribution, truncation with `final_obs`, same seed gives a bit-identical run, zero-sum shaping, finite observations in every mode | meshes in `collision_meshes/` |
| `ppo/tests/gpu_collect.rs`, `gpu_loss.rs` | GPU normalization and sampling bit-identical to the CPU (including the RNG stream advancing identically); GPU loss stats and gradients equal the CPU's | GPU |
| `ppo/tests/learn.rs` | PPO solves CartPole (mean episode length ≥ 450) plain, with overlap, and with overlap + pipeline; checkpoint round trip restores the policy exactly; CUDA graphs don't change results | GPU |
| unit tests in `ppo` | Policy-loss finite differences, GAE reference, independent KL stopping and sample-weighted statistics, fresh-critic historical bootstraps and no-lag equivalence, distribution boundaries | GPU for trainer tests |
| `bench` shared-network tests | CPU/GPU shared gradients and Adam moments, finite differences, value-gradient interference with actor, timeout normalization and termination precedence | GPU for network tests |
| `cuda/tests/adam_clock.rs`, CUDA scalar tests | Rejected-step clock preservation, valid recovery, native coefficient parity, refill boundaries, beta/LR changes and large restored clocks | GPU |
| `ppo` shared trainer and checkpoint tests | Joint gradients, KL/nonfinite freeze, graph/pipeline/fresh-GAE behavior, shared optimizer roundtrip, mode rejection without mutation and ordinary inference exports | GPU |
| `ppo/tests/checkpoint_cpu.rs` | Shared and legacy inference exports load without the GPU feature; malformed state is rejected | — |

GPU tests print a note and pass when no CUDA device is available. Building them still requires the CUDA toolkit.

---

## Known limitations

- **CUDA only for training**: training needs an NVIDIA GPU. CPU-only checkpoint/inference loading is supported without the `gpu` feature.
- **Discrete actions, MLPs only**: no continuous actions, recurrent policies or attention over cars.
- **Single shared policy**: every agent and team uses the same, current policy. There is no opponent pool or self-play against past versions.
- **Resuming isn't trajectory-bit-reproducible**: networks, optimizers, normalization and RNG streams are restored, but arena state and the reward scaler's per-agent running returns restart with the new environments.
- **`target-cpu=native`** binaries are tied to the CPU family they were built on.
