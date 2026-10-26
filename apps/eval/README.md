# Fixed-opponent evaluation

Build and run from the workspace root:

```powershell
cargo build --release -p eval
target\release\eval.exe checkpoints\candidate checkpoints\opponent --pairs 64 --seconds 60 --seed 1 --output target\evaluation\candidate-v-opponent.toml
target\release\eval.exe checkpoints\candidate random --pairs 64 --seconds 60 --seed 1 --output target\evaluation\candidate-v-random.toml
```

The candidate and opponent are loaded once, with their own frozen observation
normalizers. The evaluator never trains, reloads, or saves either checkpoint.
Different network widths are supported if observation and action dimensions match.
The report fingerprints the loaded actor and normalization with SHA256.

Each pair plays two 1v1 games, swapping the candidate's side. Both legs start from
the same arena seeds and use the same per-car action RNG streams. Default actions
are sampled from each policy; `--greedy` makes checkpoint policies greedy. The
uniform-random baseline remains random. Keep action selection fixed across comparisons.

Games have a fixed decision budget: 60 nominal seconds at `--tick-skip 6` means
1,200 decisions. A goal can end a decision before all six physics ticks execute.
Goals reset the arena, but the game clock and score continue. The default
`--no-touch-seconds 10` also resets stalled arenas without awarding a goal; set it
to `0` to disable that reset. Wins, draws and losses are determined by the goal
totals at the end of the decision budget, not by shaped training reward.

`--starts mixed` samples kickoffs and random field states with equal weight at
every arena reset. `--starts kickoff` and `--starts random` select one distribution.
The protocol, seed, source model metadata, raw per-game scores, reset counts and
aggregate results are written to a new TOML report. Existing reports are not overwritten.

The reported **win rate** is wins divided by all games. **Score** counts a draw as
half a win. Neither is an Elo rating or an across-training-seed confidence interval.
Inspect per-side results and draw rates; use multiple training seeds, several fixed
opponents and held-out scenarios before claiming improved learning. Run evaluation
separately from throughput measurements to avoid competing for the GPU.

Use `--help` for all options. Frozen opponent directories should be completed snapshots,
not directories that another trainer is currently rewriting.
