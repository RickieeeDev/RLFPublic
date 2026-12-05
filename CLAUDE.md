# rlf: notes for Claude

The README covers the framework, the config keys and the desktop app's pages. These notes are
what it doesn't: how the pieces were put together and the things that are easy to get wrong.

## Machines

- Training runs on the owner's Windows PC with an NVIDIA GPU (`train.exe`, CUDA, MSVC).
- Development also happens on a Mac without CUDA. There, `cargo check -p train` needs a stub
  CUDA toolkit: a `CUDA_PATH` folder whose `bin/nvcc` just writes an empty file to its `-o`
  argument. Never commit such a stub.
- `.cargo/config.toml` sets `target-cpu=native`: right for the apps people build on their own
  machine, wrong for anything distributed (see Releases).

## Desktop app (`apps/gui`)

- Tauri 2. Rust back end in `apps/gui/src`, Svelte 5 + TypeScript front end in `apps/gui/ui`
  (uPlot charts, CodeMirror 6 editor). Front-end checks: `npx svelte-check --threshold error`
  in `apps/gui/ui`. Back-end tests: `cargo test -p gui`.
- The `custom-protocol` feature is on by default, so a plain `cargo build` serves the built front
  end. For hot reload: `npm run dev` in `ui`, then `cargo run -p gui --no-default-features`.
- `build.rs` packs the workspace (crates, configs, apps except `gui`) into the executable. On
  first start the app copies it to `%APPDATA%\rlf` (the app data folder) and uses it as the
  workspace, unless it runs from inside a checkout, which it then uses instead. A manifest
  (`.rlf-manifest.json`) records hashes, so updates replace only files the user hasn't edited.
- Training started from the app is a detached process logging to `train.log` in the checkpoint
  folder, so it survives an app update. Closing the app writes STOP into every training run's folder
  (`runs::stop_all`), so they save and exit. The app finds runs again through `metrics.jsonl`
  (written by `apps/train/src/history.rs`) and the process id in its `start` line.
- `train` also reacts to files in the checkpoint folder: `STOP` saves and exits, `SAVE` saves and
  keeps going.
- Editor file access goes through `apps/gui/src/files.rs`, which refuses paths outside the
  workspace. Keep it that way.

## Releases and updates

- Releases live on `RickieeeDev/RLFPublic` (this repo). The old private repo `RickieeeDev/rlf`
  is no longer the target.
- `.github/workflows/release.yml`: pushing a tag `vX.Y.Z` builds the Windows installer, signs it
  and publishes it with `latest.json`. The version comes from the tag (written into
  `apps/gui/tauri.conf.json` during the build). It builds with `RUSTFLAGS=-C
  target-cpu=x86-64-v2` so the app runs on other CPUs.
- Pushes to `main` run the same build without publishing: a tag's run can only reuse caches made
  on its own tag or on the default branch, so this keeps the Rust cache warm for releases. Each
  such push costs Windows Actions minutes.
- The app checks `https://github.com/RickieeeDev/RLFPublic/releases/latest/download/latest.json`.
  That only works while the repo is public; while private, installed apps silently find nothing.
- Updates are signed. The private key is `~/.tauri/rlf-updater.key` on the owner's Mac (empty
  password) and the repo secret `TAURI_SIGNING_PRIVATE_KEY`; the public key is in
  `tauri.conf.json`. Losing the private key means installed apps can't be updated anymore.
  Never print, copy or commit it.
- Tags so far: `v0.1.1`, `v0.1.2` (test releases).
