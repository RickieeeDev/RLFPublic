//! Throughput benchmarks.
//!
//!   bench sim [--mode soccar|hoops|heatseeker|snowday|dropshot|void] [--team-size N] [--arenas N]
//!             [--tick-skip N] [--seconds S] [--threads N] [--meshes DIR]
//!   bench nn  [--batch N] [--seconds S] [--threads N]
//!   bench gpu [--batch N] [--seconds S]
//!   bench ppo [--seeds N] [--iterations N] [--adaptive 0|1] [--kl-minibatch 0|1]
//!             [--continue-critic 0|1] [--fresh-gae 0|1]
//!             [--shared 0|1] [--shared-value-coef F]
//!             [--agents N] [--steps N] [--epochs N] [--minibatch N] [--width N] [--depth N]
//!   bench env [--mode M] [--team-size N] [--arenas N] [--seconds S] [--threads N] [--meshes DIR]
//!   bench tensor [--m N] [--n N] [--k N] [--reps N]
//!   bench cublas [--rows N] [--width N] [--depth N] [--obs N] [--actions N] [--reps N]
//!   bench shared [--shared 0|1] [--env cartpole|soccar] [--seeds N] [--iterations N]
//!                [--width N] [--depth N] [--value-coef F] [--measure-only 0|1] [--reps N]

mod shared;
mod shared_network;

use rayon::prelude::*;
use rlf_common::Rng;
use rlf_nn::gemm::gemm_nt;
use rlf_nn::{Activation, Adam, Mlp, Workspace, init};
use rocketsim::{Arena, CarBodyConfig, CarControls, GameMode, Team};
use std::collections::HashMap;
use std::time::{Duration, Instant};

// All reporting math is f32, like the rest of the framework

struct Args(HashMap<String, String>);

impl Args {
    fn parse(raw: &[String]) -> Self {
        let mut map = HashMap::new();
        let mut it = raw.iter();
        while let Some(k) = it.next() {
            let key = k.strip_prefix("--").unwrap_or_else(|| panic!("unexpected argument {k}"));
            let val = it.next().unwrap_or_else(|| panic!("missing value for --{key}"));
            map.insert(key.to_string(), val.clone());
        }
        Self(map)
    }

    fn get<T: std::str::FromStr>(&self, key: &str, default: T) -> T {
        match self.0.get(key) {
            Some(v) => v.parse().unwrap_or_else(|_| panic!("invalid value for --{key}: {v}")),
            None => default,
        }
    }
}

fn parse_mode(s: &str) -> GameMode {
    match s.to_ascii_lowercase().as_str() {
        "soccar" => GameMode::Soccar,
        "hoops" => GameMode::Hoops,
        "heatseeker" => GameMode::Heatseeker,
        "snowday" => GameMode::Snowday,
        "dropshot" => GameMode::Dropshot,
        "void" | "thevoid" => GameMode::TheVoid,
        _ => panic!("unknown mode {s}"),
    }
}

fn random_controls(rng: &mut Rng) -> CarControls {
    CarControls {
        throttle: rng.range_f32(-1.0, 1.0),
        steer: rng.range_f32(-1.0, 1.0),
        pitch: rng.range_f32(-1.0, 1.0),
        yaw: rng.range_f32(-1.0, 1.0),
        roll: rng.range_f32(-1.0, 1.0),
        jump: rng.next_f32() < 0.1,
        boost: rng.next_f32() < 0.3,
        handbrake: rng.next_f32() < 0.1,
    }
}

fn bench_sim(args: &Args) {
    let mode = parse_mode(&args.get("mode", "soccar".to_string()));
    let team_size: usize = args.get("team-size", 1);
    let n_arenas: usize = args.get("arenas", 256);
    let tick_skip: usize = args.get("tick-skip", 8);
    let seconds: f32 = args.get("seconds", 10.0);
    // Episodes are cut after this many decisions, like a training timeout
    let max_steps: u32 = args.get("max-steps", 600);

    if mode != GameMode::TheVoid {
        let dir: String = args.get("meshes", "collision_meshes".to_string());
        // Hoops and Dropshot have their own meshes, the other modes use soccar's
        let sub = match mode {
            GameMode::Hoops => "hoops",
            GameMode::Dropshot => "dropshot",
            _ => "soccar",
        };
        if !std::path::Path::new(&dir).join(sub).is_dir() {
            eprintln!("Missing '{dir}/{sub}' collision meshes for {mode:?}. Dump them with RLArenaCollisionDumper.");
            std::process::exit(1);
        }
        if let Err(e) = rocketsim::init(&dir, true) {
            eprintln!("Could not load collision meshes from '{dir}': {e}\nDump them with RLArenaCollisionDumper, or use --mode void.");
            std::process::exit(1);
        }
    }

    let mut seeder = Rng::new(0xBE7C);
    let mut arenas: Vec<(Arena, Rng, u32)> = (0..n_arenas)
        .map(|i| {
            let mut arena = Arena::new(mode);
            for _ in 0..team_size {
                arena.add_car(Team::Blue, CarBodyConfig::OCTANE);
                arena.add_car(Team::Orange, CarBodyConfig::OCTANE);
            }
            arena.reset_to_random_kickoff(Some(i as u64));
            (arena, seeder.fork(i as u64), 0)
        })
        .collect();
    let cars = team_size * 2;

    println!("sim bench: {mode:?} {team_size}v{team_size}, {n_arenas} arenas, tick skip {tick_skip}, {} threads", rayon::current_num_threads());
    // Warm up caches and the thread pool
    let run = |arenas: &mut Vec<(Arena, Rng, u32)>| {
        arenas.par_iter_mut().map(|(arena, rng, steps)| {
            for c in 0..cars {
                arena.set_car_controls(c, random_controls(rng));
            }
            for _ in 0..tick_skip {
                arena.step_tick();
            }
            *steps += 1;
            if arena.is_ball_scored() || *steps >= max_steps {
                arena.reset_to_random_kickoff(None);
                *steps = 0;
                1u64
            } else {
                0
            }
        }).sum::<u64>()
    };
    for _ in 0..10 {
        run(&mut arenas);
    }

    let start = Instant::now();
    let (mut iters, mut resets) = (0u64, 0u64);
    while start.elapsed() < Duration::from_secs_f32(seconds) {
        resets += run(&mut arenas);
        iters += 1;
    }
    let dt = start.elapsed().as_secs_f32();
    let ticks = iters as f32 * n_arenas as f32 * tick_skip as f32;
    let env_steps = iters as f32 * n_arenas as f32;
    println!("  arena ticks/s : {:>12.0}", ticks / dt);
    println!("  env steps/s   : {:>12.0}  (one decision per arena)", env_steps / dt);
    println!("  agent steps/s : {:>12.0}  (env steps x {cars} cars)", env_steps * cars as f32 / dt);
    println!("  game time     : {:>12.0}x real time", ticks / 120.0 / dt);
    println!("  episodes reset: {resets}");
    if mode == GameMode::TheVoid {
        println!("  note: TheVoid has no arena collision, so real modes will be slower");
    }
}

fn bench_nn(args: &Args) {
    let batch: usize = args.get("batch", 16384);
    let seconds: f32 = args.get("seconds", 3.0);
    let mut rng = Rng::new(1);
    println!("nn bench: {} threads", rayon::current_num_threads());

    // Raw GEMM
    let (m, n, k) = (batch.min(8192), 1024, 1024);
    let a: Vec<f32> = (0..m * k).map(|_| rng.range_f32(-1.0, 1.0)).collect();
    let b: Vec<f32> = (0..n * k).map(|_| rng.range_f32(-1.0, 1.0)).collect();
    let mut c = vec![0.0f32; m * n];
    gemm_nt(&a, &b, &mut c, m, n, k, None, false);
    let start = Instant::now();
    let mut reps = 0;
    while start.elapsed().as_secs_f32() < seconds {
        gemm_nt(&a, &b, &mut c, m, n, k, None, false);
        reps += 1;
    }
    let gflops = 2.0 * (m * n * k) as f32 * reps as f32 / start.elapsed().as_secs_f32() / 1e9;
    println!("  gemm {m}x{n}x{k}: {gflops:.1} GFLOP/s");

    // Policy-sized MLP, forward only (rollout inference) and forward+backward+Adam (training)
    let dims = [256, 1024, 1024, 512, 90];
    let mut mlp = Mlp::new(&dims, Activation::Relu, Activation::Identity);
    init::init_orthogonal(&mut mlp, 2f32.sqrt(), 0.01, &mut rng);
    let x: Vec<f32> = (0..batch * dims[0]).map(|_| rng.range_f32(-1.0, 1.0)).collect();
    let d: Vec<f32> = (0..batch * dims[4]).map(|_| rng.range_f32(-1.0, 1.0) / batch as f32).collect();
    let mut ws = Workspace::default();
    let mut grads = vec![0.0; mlp.num_params()];
    let mut adam = Adam::new(mlp.num_params(), 3e-4);
    println!("  mlp {dims:?}: {:.2}M params, batch {batch}", mlp.num_params() as f32 / 1e6);

    mlp.forward(&x, batch, &mut ws);
    let start = Instant::now();
    let mut reps = 0;
    while start.elapsed().as_secs_f32() < seconds {
        mlp.forward(&x, batch, &mut ws);
        reps += 1;
    }
    let dt = start.elapsed().as_secs_f32() / reps as f32;
    println!("  forward          : {:>10.0} samples/s ({:.1} ms/batch)", batch as f32 / dt, dt * 1e3);

    let start = Instant::now();
    let mut reps = 0;
    while start.elapsed().as_secs_f32() < seconds {
        mlp.forward(&x, batch, &mut ws);
        mlp.backward(&mut ws, &d, &mut grads, false, false);
        adam.step(mlp.params_mut(), &grads);
        reps += 1;
    }
    let dt = start.elapsed().as_secs_f32() / reps as f32;
    println!("  fwd+bwd+adam     : {:>10.0} samples/s ({:.1} ms/batch)", batch as f32 / dt, dt * 1e3);
}

fn bench_env(args: &Args) {
    use rlf_env::reward::{BallToGoalReward, FaceBallReward, GoalReward, TouchBallReward, VelocityToBallReward};
    use rlf_env::*;
    use std::sync::Arc;

    let mode_name: String = args.get("mode", "soccar".to_string());
    let mode = parse_mode(&mode_name).unwrap_or_else(|| panic!("unknown mode {mode_name}"));
    let team_size: usize = args.get("team-size", 1);
    let n_arenas: usize = args.get("arenas", 512);
    let seconds: f32 = args.get("seconds", 6.0);
    let dir: String = args.get("meshes", "collision_meshes".to_string());

    let reward = CombinedReward::new(vec![
        (Box::new(GoalReward::default()), 10.0),
        (Box::new(TouchBallReward::default()), 0.5),
        (Box::new(VelocityToBallReward), 0.05),
        (Box::new(BallToGoalReward), 0.1),
        (Box::new(FaceBallReward), 0.01),
    ])
    .with_team_shaping(0.0, 1.0);
    let comps = EnvComponents {
        obs: Arc::new(DefaultObs),
        actions: Arc::new(DiscreteActions::new()),
        reward: Box::new(reward),
        terminals: vec![Box::new(GoalScored), Box::new(NoTouchTimeout::new(450)), Box::new(Timeout::new(3600))],
        setter: Box::new(WeightedSetter::new(vec![(Box::new(KickoffSetter), 1.0), (Box::new(RandomSetter::default()), 1.0)])),
    };
    let configs = vec![EnvConfig::new(mode, team_size, team_size); n_arenas];
    let mut pool = match EnvPool::new(&configs, comps, &dir, 1) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    let mut buf = pool.new_buffers();
    pool.reset(&mut buf.obs);
    let mut rng = Rng::new(3);
    let na = pool.num_actions() as u64;
    let mut actions = vec![0u32; pool.num_agents()];
    println!("env bench: {mode:?} {team_size}v{team_size}, {n_arenas} arenas, {} agents, obs dim {}, {} actions, {} threads", pool.num_agents(), pool.obs_dim(), na, rayon::current_num_threads());

    let mut run = |pool: &mut EnvPool, buf: &mut StepBuffers| {
        // Change each agent's action every 4 steps, roughly like a policy would
        for a in actions.iter_mut() {
            if rng.below(4) == 0 {
                *a = rng.below(na) as u32;
            }
        }
        pool.step(&actions, buf);
        buf.episodes.len()
    };
    for _ in 0..20 {
        run(&mut pool, &mut buf);
    }
    let start = Instant::now();
    let (mut iters, mut episodes) = (0u64, 0usize);
    while start.elapsed() < Duration::from_secs_f32(seconds) {
        episodes += run(&mut pool, &mut buf);
        iters += 1;
    }
    let dt = start.elapsed().as_secs_f32();
    println!("  agent steps/s : {:>12.0}  (sim + rewards + obs + resets)", iters as f32 * pool.num_agents() as f32 / dt);
    println!("  episodes      : {episodes}");
    for (name, mean) in pool.drain_reward_stats().means() {
        println!("  reward {name:<13}: {mean:>9.5} mean per agent step");
    }
}

fn bench_gpu(args: &Args) {
    use rlf_cuda::ops::{self, GpuAdam, Layout, Scratch};
    use rlf_cuda::{DeviceBuffer, Gpu, GpuMlp};

    let batch: usize = args.get("batch", 16384);
    let seconds: f32 = args.get("seconds", 3.0);
    let g = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("no CUDA GPU: {e}");
            std::process::exit(1);
        }
    };
    println!("gpu bench: {} ({} SMs)", g.name, g.sm_count);
    let mut rng = Rng::new(1);
    let mut s = Scratch::new(&g);

    let timed = |f: &mut dyn FnMut()| {
        f();
        g.sync();
        let start = Instant::now();
        let mut reps = 0u32;
        while start.elapsed().as_secs_f32() < seconds {
            f();
            g.sync();
            reps += 1;
        }
        start.elapsed().as_secs_f32() / reps as f32
    };

    for (layout, m, n, k) in [(Layout::Nt, 8192, 1024, 1024), (Layout::Nn, 8192, 1024, 1024), (Layout::Tn, 1024, 1024, 8192)] {
        let a = DeviceBuffer::from_slice(&g, &(0..m * k).map(|_| rng.range_f32(-1.0, 1.0)).collect::<Vec<f32>>());
        let b = DeviceBuffer::from_slice(&g, &(0..n * k).map(|_| rng.range_f32(-1.0, 1.0)).collect::<Vec<f32>>());
        let c = DeviceBuffer::<f32>::zeros(&g, m * n);
        let dt = timed(&mut || ops::gemm(&g, &mut s, layout, m, n, k, a.ptr(), b.ptr(), c.ptr(), None, false, Activation::Identity));
        println!("  gemm {layout:?} {m}x{n}x{k}: {:.2} TFLOP/s", 2.0 * (m * n * k) as f32 / dt / 1e12);
    }

    let dims = [360, 1024, 1024, 512, 90];
    let mut mlp = Mlp::new(&dims, Activation::Relu, Activation::Identity);
    init::init_orthogonal(&mut mlp, 2f32.sqrt(), 0.01, &mut rng);
    let mut gm = GpuMlp::from_cpu(&g, &mlp);
    println!("  mlp {dims:?}: {:.2}M params, batch {batch}", mlp.num_params() as f32 / 1e6);
    let x_host: Vec<f32> = (0..batch * dims[0]).map(|_| rng.range_f32(-1.0, 1.0)).collect();
    let mut out_host = vec![0.0f32; batch * dims[4]];
    let mut x = DeviceBuffer::from_slice(&g, &x_host);

    let dt = timed(&mut || {
        gm.forward(&x, batch);
    });
    println!("  forward (on GPU)           : {:>10.0} samples/s ({:.2} ms/batch)", batch as f32 / dt, dt * 1e3);
    let dt = timed(&mut || {
        x.upload(&x_host);
        gm.forward(&x, batch).download(&mut out_host);
    });
    println!("  forward + host copies      : {:>10.0} samples/s ({:.2} ms/batch)", batch as f32 / dt, dt * 1e3);

    let d = DeviceBuffer::from_slice(&g, &(0..batch * dims[4]).map(|_| rng.range_f32(-1.0, 1.0) / batch as f32).collect::<Vec<f32>>());
    let mut grads = DeviceBuffer::zeros(&g, gm.num_params());
    let mut adam = GpuAdam::new(&g, gm.num_params(), 3e-4);
    let dt = timed(&mut || {
        gm.forward(&x, batch);
        gm.backward(&d, &mut grads, false);
        adam.step(&g, &mut gm.params, &grads);
    });
    println!("  fwd + bwd + adam           : {:>10.0} samples/s ({:.2} ms/batch)", batch as f32 / dt, dt * 1e3);
}

fn bench_contention(_args: &Args) {
    use rlf_cuda::ops::{self, GpuAdam, Scratch};
    use rlf_cuda::{DeviceBuffer, Gpu, GpuMlp, HostBuffer};
    use std::sync::atomic::{AtomicBool, Ordering};

    let g = Gpu::new(0).expect("CUDA GPU");
    let mut rng = Rng::new(1);
    let make = |rng: &mut Rng, out: usize| {
        let mut m = Mlp::new(&[360, 512, 512, out], Activation::LeakyRelu(0.01), Activation::Identity);
        init::init_orthogonal(&mut m, 2f32.sqrt(), 0.01, rng);
        m
    };
    let (infer_cpu, train_cpu) = (make(&mut rng, 90), make(&mut rng, 90));
    let stop = AtomicBool::new(false);

    // Inference like the collector: upload 1024 x 360 (pinned), forward, download logits (pinned)
    let run_infer = |label: &str, high: bool| {
        std::thread::scope(|s| {
            let h = s.spawn(|| {
                if high {
                    rlf_cuda::use_high_priority_streams();
                }
                let mut m = GpuMlp::from_cpu(&g, &infer_cpu);
                let mut x_host = HostBuffer::<f32>::new(Some(&g), 1024 * 360);
                x_host.iter_mut().enumerate().for_each(|(i, v)| *v = (i % 7) as f32 * 0.1);
                let mut x = DeviceBuffer::<f32>::zeros(&g, 1024 * 360);
                let mut out = HostBuffer::<f32>::new(Some(&g), 1024 * 90);
                let mut times = Vec::new();
                for i in 0..400 {
                    let t = Instant::now();
                    x.upload(&x_host);
                    m.forward(&x, 1024).download(&mut out);
                    if i >= 50 {
                        times.push(t.elapsed().as_secs_f32() * 1e3);
                    }
                }
                times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                times
            });
            let t = h.join().unwrap();
            println!("  {label:<34} median {:.3} ms  p90 {:.3} ms", t[t.len() / 2], t[t.len() * 9 / 10]);
        });
    };

    println!("inference latency (1024 x [360,512,512,90], upload + forward + download):");
    run_infer("idle GPU", false);
    // Background training-like load on another thread; `sync_each` makes it wait after every
    // phase, so it never has more than one phase of work queued
    for (rows, sync_each) in [(51200, false), (51200, true), (12800, true)] {
        stop.store(false, Ordering::Relaxed);
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut m = GpuMlp::from_cpu(&g, &train_cpu);
                let x = DeviceBuffer::<f32>::from_slice(&g, &vec![0.1f32; rows * 360]);
                let d = DeviceBuffer::<f32>::from_slice(&g, &vec![1e-4f32; rows * 90]);
                let mut grads = DeviceBuffer::<f32>::zeros(&g, m.num_params());
                let mut adam = GpuAdam::new(&g, m.num_params(), 1e-4);
                let mut sc = Scratch::new(&g);
                let mut iters = 0u32;
                let t = Instant::now();
                while !stop.load(Ordering::Relaxed) {
                    m.forward(&x, rows);
                    if sync_each { g.sync(); }
                    m.backward(&d, &mut grads, false);
                    if sync_each { g.sync(); }
                    let n = grads.len();
                    ops::norm(&g, &mut sc, n, grads.ptr());
                    adam.step(&g, &mut m.params, &grads);
                    g.sync();
                    iters += 1;
                }
                println!("    (training thread: {:.1} ms per step)", t.elapsed().as_secs_f32() * 1e3 / iters as f32);
            });
            std::thread::sleep(Duration::from_millis(300));
            run_infer(&format!("training {rows} rows, sync each phase {sync_each}"), true);
            stop.store(true, Ordering::Relaxed);
        });
    }
}

/// GEMM throughput at the shapes one training minibatch runs (policy net 360-512-512-90)
fn bench_kernels(args: &Args) {
    use rlf_cuda::ops::{self, Layout, Scratch};
    use rlf_cuda::{DeviceBuffer, Gpu};
    let rows: usize = args.get("rows", 32768);
    let g = Gpu::new(0).expect("CUDA GPU");
    let mut s = Scratch::new(&g);
    let mut rng = Rng::new(1);
    let custom: Option<String> = args.0.get("shapes").cloned();
    let mut shapes: Vec<(&str, Layout, usize, usize, usize)> = vec![
        ("fwd  L1  X.W^T", Layout::Nt, rows, 512, 360),
        ("fwd  L2", Layout::Nt, rows, 512, 512),
        ("fwd  L3", Layout::Nt, rows, 90, 512),
        ("dX   L3  dZ.W", Layout::Nn, rows, 512, 90),
        ("dX   L2", Layout::Nn, rows, 512, 512),
        ("dW   L3  dZ^T.X", Layout::Tn, 90, 512, rows),
        ("dW   L2", Layout::Tn, 512, 512, rows),
        ("dW   L1", Layout::Tn, 512, 360, rows),
    ];
    // --shapes "nt:512x512x32768,tn:512x512x32768": compare layouts at any shapes
    if let Some(spec) = &custom {
        shapes.clear();
        for item in spec.split(',') {
            let (l, dims) = item.split_once(':').expect("layout:MxNxK");
            let d: Vec<usize> = dims.split('x').map(|v| v.parse().expect("number")).collect();
            let layout = match l {
                "nt" => Layout::Nt,
                "nn" => Layout::Nn,
                "tn" => Layout::Tn,
                "tt" => Layout::Tt,
                _ => panic!("layout nt|nn|tn|tt"),
            };
            shapes.push(("custom", layout, d[0], d[1], d[2]));
        }
    }
    let (mut total_ms, mut total_flop) = (0.0f32, 0.0f32);
    for (name, layout, m, n, k) in shapes {
        let a = DeviceBuffer::from_slice(&g, &(0..m * k).map(|_| rng.range_f32(-1.0, 1.0)).collect::<Vec<f32>>());
        let b = DeviceBuffer::from_slice(&g, &(0..n * k).map(|_| rng.range_f32(-1.0, 1.0)).collect::<Vec<f32>>());
        let c = DeviceBuffer::<f32>::zeros(&g, m * n);
        let run = |s: &mut Scratch| ops::gemm(&g, s, layout, m, n, k, a.ptr(), b.ptr(), c.ptr(), None, false, Activation::Identity);
        for _ in 0..3 {
            run(&mut s);
        }
        g.sync();
        let reps = 50;
        let t = Instant::now();
        for _ in 0..reps {
            run(&mut s);
        }
        g.sync();
        let ms = t.elapsed().as_secs_f32() * 1e3 / reps as f32;
        let flop = 2.0 * (m * n * k) as f32;
        total_ms += ms;
        total_flop += flop;
        println!("  {name:<18} {layout:?} {m:>6}x{n:>4}x{k:>6}  {ms:>7.3} ms  {:>6.2} TFLOP/s", flop / ms / 1e9);
    }
    println!("  total              {total_ms:.3} ms  {:.2} TFLOP/s", total_flop / total_ms / 1e9);
}

/// Our GEMM against cuBLAS SGEMM (plain f32, no tensor cores) at the shapes of one PPO minibatch
/// update: speed per shape, and the error of each against a near-exact reference (FMA-exact
/// products summed in a double-word accumulator) on sampled output entries. cuBLAS runs on our
/// stream, so both are timed the same way. Bias and activation are off for both (cuBLAS has
/// neither), so this compares the matrix multiply alone.
fn bench_cublas(args: &Args) {
    use cudarc::cublas::sys::{self as cb, cublasOperation_t::{CUBLAS_OP_N as N, CUBLAS_OP_T as T}};
    use rlf_common::CompSum;
    use rlf_cuda::ops::{self, Layout, Scratch};
    use rlf_cuda::{DeviceBuffer, Gpu};

    let rows: usize = args.get("rows", 25600);
    let width: usize = args.get("width", 1024);
    let depth: usize = args.get("depth", 4);
    let (obs, acts): (usize, usize) = (args.get("obs", 360), args.get("actions", 90));
    let reps: usize = args.get("reps", 30);
    let g = Gpu::new(0).expect("CUDA GPU");
    let mut s = Scratch::new(&g);
    let mut rng = Rng::new(1);

    let mut handle: cb::cublasHandle_t = std::ptr::null_mut();
    // SAFETY: valid out-pointer; the primary context (shared with cuBLAS) is current after raw_stream
    unsafe {
        let stream = g.raw_stream();
        let st = cb::cublasCreate_v2(&mut handle);
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            eprintln!("cuBLAS not available ({st:?}): is the CUDA toolkit's bin folder on PATH?");
            std::process::exit(1);
        }
        assert_eq!(cb::cublasSetStream_v2(handle, stream as cb::cudaStream_t), cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS);
        // Plain f32 FMA math: no TF32 tensor cores
        assert_eq!(cb::cublasSetMathMode(handle, cb::cublasMath_t::CUBLAS_PEDANTIC_MATH), cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS);
    }

    // (name, layout, m, n, k, times per update over both networks)
    let w = width;
    let mut shapes = vec![
        ("fwd  first", Layout::Nt, rows, w, obs, 2),
        ("fwd  hidden", Layout::Nt, rows, w, w, 2 * (depth - 1)),
        ("fwd  policy out", Layout::Nt, rows, acts, w, 1),
        ("dX   hidden", Layout::Nn, rows, w, w, 2 * (depth - 1)),
        ("dX   policy out", Layout::Nn, rows, w, acts, 1),
        ("dW   first", Layout::Tn, w, obs, rows, 2),
        ("dW   hidden", Layout::Tn, w, w, rows, 2 * (depth - 1)),
        ("dW   policy out", Layout::Tn, acts, w, rows, 1),
    ];
    shapes.retain(|sh| sh.5 > 0);
    println!("our GEMM vs cuBLAS SGEMM (f32, no tensor cores) on {}: {rows} rows, hidden {depth}x{width}, obs {obs}, {acts} actions", g.name);
    println!("  error = worst |C - exact| / sum|a*b| over 256 sampled entries, in units of f32 rounding (2^-24)");
    println!("  {:<16} {:<3} {:>18}  {:>9} {:>9} {:>7}  {:>9} {:>9}", "shape", "", "m x n x k", "ours ms", "cuBLAS ms", "ratio", "ours err", "cuBLAS err");

    let (mut ours_total, mut theirs_total) = (0.0f32, 0.0f32);
    for (name, layout, m, n, k, count) in shapes {
        let a_host: Vec<f32> = (0..m * k).map(|_| rng.range_f32(-1.0, 1.0)).collect();
        let b_host: Vec<f32> = (0..n * k).map(|_| rng.range_f32(-1.0, 1.0)).collect();
        let a = DeviceBuffer::from_slice(&g, &a_host);
        let b = DeviceBuffer::from_slice(&g, &b_host);
        let c_ours = DeviceBuffer::<f32>::zeros(&g, m * n);
        let c_blas = DeviceBuffer::<f32>::zeros(&g, m * n);

        // Row-major C (m x n) is column-major C^T (n x m) = op(B)^T . op(A)^T
        let (ta, tb, lda, ldb) = match layout {
            Layout::Nt => (T, N, k, k),
            Layout::Nn => (N, N, n, k),
            Layout::Tn => (N, T, n, m),
            Layout::Tt => (T, T, k, m),
        };
        let (one, zero) = (1.0f32, 0.0f32);
        let blas = || {
            // SAFETY: buffers hold the sizes the layout implies; handle and stream are valid
            let st = unsafe {
                cb::cublasSgemm_v2(handle, ta, tb, n as i32, m as i32, k as i32, &one, b.ptr() as *const f32, lda as i32, a.ptr() as *const f32, ldb as i32, &zero, c_blas.ptr() as *mut f32, n as i32)
            };
            assert_eq!(st, cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS);
        };
        let ours = |s: &mut Scratch| ops::gemm(&g, s, layout, m, n, k, a.ptr(), b.ptr(), c_ours.ptr(), None, false, Activation::Identity);

        let time = |f: &mut dyn FnMut()| {
            for _ in 0..3 {
                f();
            }
            g.sync();
            let t = Instant::now();
            for _ in 0..reps {
                f();
            }
            g.sync();
            t.elapsed().as_secs_f32() * 1e3 / reps as f32
        };
        let ms_ours = time(&mut || ours(&mut s));
        let ms_blas = time(&mut || blas());

        let (mut co, mut cbl) = (vec![0.0f32; m * n], vec![0.0f32; m * n]);
        c_ours.download(&mut co);
        c_blas.download(&mut cbl);
        let a_at = |i: usize, p: usize| if matches!(layout, Layout::Tn | Layout::Tt) { a_host[p * m + i] } else { a_host[i * k + p] };
        let b_at = |p: usize, j: usize| if matches!(layout, Layout::Nt | Layout::Tt) { b_host[j * k + p] } else { b_host[p * n + j] };
        let (mut err_ours, mut err_blas) = (0.0f32, 0.0f32);
        for _ in 0..256 {
            let (i, j) = (rng.below(m as u64) as usize, rng.below(n as u64) as usize);
            let (mut exact, mut scale) = (CompSum::default(), CompSum::default());
            for p in 0..k {
                let (x, y) = (a_at(i, p), b_at(p, j));
                let prod = x * y;
                exact.add(prod);
                exact.add(x.mul_add(y, -prod));
                scale.add(prod.abs());
            }
            let unit = scale.value() * f32::EPSILON * 0.5;
            err_ours = err_ours.max((co[i * n + j] - exact.value()).abs() / unit);
            err_blas = err_blas.max((cbl[i * n + j] - exact.value()).abs() / unit);
        }

        ours_total += ms_ours * count as f32;
        theirs_total += ms_blas * count as f32;
        let ord = |l: Layout| format!("{l:?}");
        println!(
            "  {name:<16} {:<3} {:>18}  {ms_ours:>9.3} {ms_blas:>9.3} {:>6.2}x  {err_ours:>9.2} {err_blas:>9.2}",
            ord(layout),
            format!("{m}x{n}x{k}"),
            ms_ours / ms_blas
        );
    }
    println!("  one minibatch update (both networks, GEMMs only): ours {ours_total:.2} ms, cuBLAS {theirs_total:.2} ms ({:.2}x)", ours_total / theirs_total);
    // SAFETY: created above; nothing queued on it is still running after the last sync
    unsafe { cb::cublasDestroy_v2(handle) };
}

/// Tensor-core throughput through cuBLAS at one GEMM shape: int8 inputs with exact int32
/// accumulation (the building block of error-free split schemes), and TF32 for reference. Only
/// speed: the inputs are random bits.
fn bench_tensor(args: &Args) {
    use cudarc::cublas::sys::{self as cb, cublasOperation_t::{CUBLAS_OP_N as N, CUBLAS_OP_T as T}};
    use rlf_cuda::{DeviceBuffer, Gpu};
    let (m, n, k): (usize, usize, usize) = (args.get("m", 25600), args.get("n", 1024), args.get("k", 1024));
    let reps: usize = args.get("reps", 30);
    let g = Gpu::new(0).expect("CUDA GPU");
    let mut rng = Rng::new(3);
    let mut handle: cb::cublasHandle_t = std::ptr::null_mut();
    // SAFETY: valid out-pointer; the shared primary context is current after raw_stream
    unsafe {
        let stream = g.raw_stream();
        assert_eq!(cb::cublasCreate_v2(&mut handle), cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS);
        assert_eq!(cb::cublasSetStream_v2(handle, stream as cb::cudaStream_t), cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS);
    }
    let words = |len: usize, rng: &mut Rng| -> Vec<u32> { (0..len).map(|_| rng.next_u64() as u32 & 0x3f3f_3f3f).collect() };
    // Int8 operands (4 per word), int32 output
    let a8 = DeviceBuffer::from_slice(&g, &words(m * k / 4, &mut rng));
    let b8 = DeviceBuffer::from_slice(&g, &words(n * k / 4, &mut rng));
    let c32 = DeviceBuffer::<u32>::zeros(&g, m * n);
    let af = DeviceBuffer::from_slice(&g, &(0..m * k).map(|_| rng.range_f32(-1.0, 1.0)).collect::<Vec<f32>>());
    let bf = DeviceBuffer::from_slice(&g, &(0..n * k).map(|_| rng.range_f32(-1.0, 1.0)).collect::<Vec<f32>>());
    let cf = DeviceBuffer::<f32>::zeros(&g, m * n);
    let time = |f: &mut dyn FnMut() -> cb::cublasStatus_t| -> Option<f32> {
        if f() != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return None;
        }
        g.sync();
        let t = Instant::now();
        for _ in 0..reps {
            f();
        }
        g.sync();
        Some(t.elapsed().as_secs_f32() * 1e3 / reps as f32)
    };
    let ops = 2.0 * (m * n * k) as f32;
    let report = |name: &str, ms: Option<f32>| match ms {
        Some(ms) => println!("  {name:<34} {ms:>7.3} ms  {:>7.1} T(FL)OP/s", ops / ms / 1e9),
        None => println!("  {name:<34} not supported"),
    };
    println!("tensor cores via cuBLAS on {}: C ({m} x {n}) = A ({m} x {k}) . B^T", g.name);
    let (one_i, zero_i) = (1i32, 0i32);
    let (one_f, zero_f) = (1.0f32, 0.0f32);
    // Column-major view: C^T (n x m) = B (n x k) . A^T, both operands k-contiguous ("TN")
    report("int8 x int8 -> int32 (exact)", time(&mut || unsafe {
        cb::cublasGemmEx(handle, T, N, n as i32, m as i32, k as i32, &one_i as *const i32 as *const _, b8.ptr() as *const _, cb::cudaDataType::CUDA_R_8I, k as i32,
            a8.ptr() as *const _, cb::cudaDataType::CUDA_R_8I, k as i32, &zero_i as *const i32 as *const _, c32.ptr() as *mut _, cb::cudaDataType::CUDA_R_32I, n as i32,
            cb::cublasComputeType_t::CUBLAS_COMPUTE_32I, cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT)
    }));
    for (name, ct) in [("f32 via TF32 tensor cores", cb::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32), ("f32 plain (CUDA cores)", cb::cublasComputeType_t::CUBLAS_COMPUTE_32F_PEDANTIC)] {
        report(name, time(&mut || unsafe {
            cb::cublasGemmEx(handle, T, N, n as i32, m as i32, k as i32, &one_f as *const f32 as *const _, bf.ptr() as *const _, cb::cudaDataType::CUDA_R_32F, k as i32,
                af.ptr() as *const _, cb::cudaDataType::CUDA_R_32F, k as i32, &zero_f as *const f32 as *const _, cf.ptr() as *mut _, cb::cudaDataType::CUDA_R_32F, n as i32,
                ct, cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT)
        }));
    }
    // SAFETY: created above; everything queued on it has finished after the last sync
    unsafe { cb::cublasDestroy_v2(handle) };
}

/// Replays one PPO minibatch update (policy + value) kernel by kernel and times each kind of
/// work, with a sync after every kernel. The total without syncs is measured too.
fn bench_learner(args: &Args) {
    use rlf_cuda::ops::{self, GpuAdam, Layout, Scratch};
    use rlf_cuda::{DeviceBuffer, Gpu};
    use std::collections::BTreeMap;

    let rows: usize = args.get("rows", 25600);
    let width: usize = args.get("width", 1024);
    let depth: usize = args.get("depth", 4);
    let reps: usize = args.get("reps", 6);
    let (obs, acts) = (360usize, 90usize);
    let g = Gpu::new(0).expect("CUDA GPU");
    let mut rng = Rng::new(1);
    let mut s = Scratch::new(&g);

    struct Net {
        dims: Vec<usize>,
        params: DeviceBuffer<f32>,
        grads: DeviceBuffer<f32>,
        adam: GpuAdam,
        acts: Vec<DeviceBuffer<f32>>,
        ranges: Vec<(usize, usize)>,
    }
    let make = |rng: &mut Rng, out: usize| {
        let mut dims = vec![obs];
        dims.extend(std::iter::repeat_n(width, depth));
        dims.push(out);
        let mut m = Mlp::new(&dims, Activation::LeakyRelu(0.01), Activation::Identity);
        init::init_orthogonal(&mut m, 2f32.sqrt(), 0.01, rng);
        let ranges = (0..m.num_layers()).map(|l| (m.layer_ranges(l).0.start, m.layer_ranges(l).1.start)).collect();
        let acts = dims.iter().map(|&d| DeviceBuffer::zeros(&g, rows * d)).collect();
        Net { params: DeviceBuffer::from_slice(&g, m.params()), grads: DeviceBuffer::zeros(&g, m.num_params()), adam: GpuAdam::new(&g, m.num_params(), 1e-4), dims, acts, ranges }
    };
    let mut nets = [make(&mut rng, acts), make(&mut rng, 1)];
    let total_params: usize = nets.iter().map(|n| n.params.len()).sum();
    println!("learner bench: {rows} rows, hidden {depth}x{width}, {:.2}M params total", total_params as f32 / 1e6);

    // Rollout-sized sources for the gathers
    let pool = rows * 4;
    let src_obs = DeviceBuffer::from_slice(&g, &(0..pool * obs).map(|_| rng.range_f32(-1.0, 1.0)).collect::<Vec<f32>>());
    let src1 = DeviceBuffer::from_slice(&g, &(0..pool).map(|_| rng.range_f32(-1.0, 1.0)).collect::<Vec<f32>>());
    let src_act = DeviceBuffer::from_slice(&g, &(0..pool).map(|i| (i % acts) as u32).collect::<Vec<u32>>());
    let mut order: Vec<u32> = (0..pool as u32).collect();
    rng.shuffle(&mut order);
    let idx = DeviceBuffer::from_slice(&g, &order[..rows]);
    let mb_obs = DeviceBuffer::<f32>::zeros(&g, rows * obs);
    let (mb_act, mb_logp, mb_adv, mb_ret) = (DeviceBuffer::<u32>::zeros(&g, rows), DeviceBuffer::<f32>::zeros(&g, rows), DeviceBuffer::<f32>::zeros(&g, rows), DeviceBuffer::<f32>::zeros(&g, rows));
    let d_logits = DeviceBuffer::<f32>::zeros(&g, rows * acts);
    let d_v = DeviceBuffer::<f32>::zeros(&g, rows);
    let (mut delta, mut delta_prev) = (DeviceBuffer::<f32>::zeros(&g, rows * width.max(acts)), DeviceBuffer::<f32>::zeros(&g, rows * width.max(acts)));

    let act = Activation::LeakyRelu(0.01);
    let mut times: BTreeMap<&'static str, f32> = BTreeMap::new();
    let mut run = |timed: bool, times: &mut BTreeMap<&'static str, f32>| {
        let mut t = Instant::now();
        let mut mark = |name: &'static str, times: &mut BTreeMap<&'static str, f32>| {
            if timed {
                g.sync();
                *times.entry(name).or_insert(0.0) += t.elapsed().as_secs_f32() * 1e3;
                t = Instant::now();
            }
        };
        ops::gather_rows(&g, rows, obs, idx.ptr(), src_obs.ptr(), mb_obs.ptr());
        for (src, dst) in [(src_act.ptr(), mb_act.ptr()), (src1.ptr(), mb_logp.ptr()), (src1.ptr(), mb_adv.ptr()), (src1.ptr(), mb_ret.ptr())] {
            ops::gather_rows(&g, rows, 1, idx.ptr(), src, dst);
        }
        mark("gather", times);
        for (k, net) in nets.iter_mut().enumerate() {
            let n_layers = net.dims.len() - 1;
            net.acts[0].copy_from(&mb_obs, rows * obs);
            mark("forward (input copy)", times);
            for l in 0..n_layers {
                let (i, o) = (net.dims[l], net.dims[l + 1]);
                let (w, b) = net.ranges[l];
                let a = if l + 1 == n_layers { Activation::Identity } else { act };
                ops::gemm(&g, &mut s, Layout::Nt, rows, o, i, net.acts[l].ptr(), net.params.at(w), net.acts[l + 1].ptr(), Some(net.params.at(b)), false, a);
                mark("forward gemm", times);
            }
            let out = net.acts[n_layers].ptr();
            if k == 0 {
                ops::ppo_policy_loss(&g, &mut s, rows, acts, out, mb_act.ptr(), mb_logp.ptr(), mb_adv.ptr(), 0.2, 0.01, d_logits.ptr());
                delta.copy_from(&d_logits, rows * acts);
            } else {
                ops::ppo_value_loss(&g, &mut s, rows, out, mb_ret.ptr(), d_v.ptr());
                delta.copy_from(&d_v, rows);
            }
            mark("loss (+ stats download)", times);
            // Same structure as GpuMlp::backward: hidden-layer derivative and bias gradient fused
            // into the dX GEMM of the layer above
            let mut db_done = false;
            for l in (0..n_layers).rev() {
                let (i, o) = (net.dims[l], net.dims[l + 1]);
                let (w, b) = net.ranges[l];
                if l + 1 == n_layers {
                    ops::act_backward(&g, rows * o, Activation::Identity, net.acts[l + 1].ptr(), delta.ptr());
                    mark("act backward (output)", times);
                }
                ops::gemm(&g, &mut s, Layout::Tn, o, i, rows, delta.ptr(), net.acts[l].ptr(), net.grads.at(w), None, false, Activation::Identity);
                mark("dW gemm (Tn)", times);
                if !db_done {
                    ops::col_sums(&g, &mut s, rows, o, delta.ptr(), net.grads.at(b), false);
                    mark("db col sums (output)", times);
                }
                db_done = false;
                if l > 0 {
                    let ep = ops::Epilogue { grad_of: Some((net.acts[l].ptr(), act)), col_sums: Some((net.grads.at(net.ranges[l - 1].1), false)), ..Default::default() };
                    ops::gemm_ex(&g, &mut s, Layout::Nn, rows, i, o, delta.ptr(), net.params.at(w), delta_prev.ptr(), None, false, Activation::Identity, ep);
                    std::mem::swap(&mut delta, &mut delta_prev);
                    mark("dX gemm + fused act/db", times);
                    db_done = true;
                }
            }
            let n = net.grads.len();
            let norm = ops::norm(&g, &mut s, n, net.grads.ptr());
            mark("grad norm (+ download)", times);
            if norm > 0.5 {
                ops::scale(&g, n, 0.5 / norm, net.grads.ptr());
            }
            net.adam.step(&g, &mut net.params, &net.grads);
            mark("clip + adam", times);
        }
        g.sync();
    };

    run(false, &mut times);
    times.clear();
    let t0 = Instant::now();
    for _ in 0..reps {
        run(false, &mut times);
    }
    let untimed = t0.elapsed().as_secs_f32() * 1e3 / reps as f32;
    for _ in 0..reps {
        run(true, &mut times);
    }
    let timed_total: f32 = times.values().sum::<f32>() / reps as f32;
    println!("  one minibatch: {untimed:.2} ms (no syncs)   {timed_total:.2} ms (sync after every kernel)");
    let mut v: Vec<_> = times.into_iter().collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    for (name, ms) in v {
        let ms = ms / reps as f32;
        println!("  {name:<24} {ms:>8.2} ms  {:>5.1}%", 100.0 * ms / timed_total);
    }
    let flop = 6.0 * total_params as f32 * rows as f32;
    println!("  matmul work {:.2} TFLOP -> {:.1} TFLOP/s effective over the whole minibatch", flop / 1e12, flop / untimed / 1e9);
}

/// Repeatable sample-efficiency check on CartPole; report both samples and wall time.
fn bench_ppo(args: &Args) {
    use rlf_cuda::Gpu;
    use rlf_ppo::{AdaptiveLr, PpoConfig, Trainer, cartpole::CartPole};
    let seeds: usize = args.get("seeds", 5);
    let iterations: usize = args.get("iterations", 80);
    let adaptive = args.get("adaptive", 0u32) != 0;
    let kl_minibatch = args.get("kl-minibatch", 1u32) != 0;
    let continue_critic = args.get("continue-critic", 0u32) != 0;
    let fresh_gae = args.get("fresh-gae", 0u32) != 0;
    let shared_network = args.get("shared", 0u32) != 0;
    let shared_value_coef = args.get("shared-value-coef", 1.0f32);
    let lr: f32 = args.get("policy-lr", 1e-3);
    let agents: usize = args.get("agents", 64);
    let steps: usize = args.get("steps", 128);
    let epochs: usize = args.get("epochs", 8);
    let minibatch: usize = args.get("minibatch", 2048);
    let width: usize = args.get("width", 64);
    let depth: usize = args.get("depth", 2);
    assert!(seeds > 0 && iterations > 0);
    let gpu = Gpu::new(0).expect("CUDA GPU");
    let mut solved_steps = Vec::new();
    let mut total_steps = 0u64;
    let mut total_seconds = 0.0f32;
    println!("PPO CartPole: {seeds} seeds, max {iterations} iterations, adaptive LR {adaptive}, minibatch KL {kl_minibatch}, continue critic {continue_critic}, fresh GAE {fresh_gae}, shared {shared_network}, shared value coefficient {shared_value_coef}");
    println!("  {agents} agents, horizon {steps}, {epochs} epochs, minibatch {minibatch}, hidden {depth}x{width}");
    for seed in 1..=seeds {
        let cfg = PpoConfig {
            steps_per_iter: steps, epochs, minibatch_size: minibatch, ent_coef: 0.0,
            policy_lr: lr, value_lr: if shared_network { lr } else { 1e-3 }, policy_hidden: vec![width; depth], value_hidden: vec![width; depth],
            activation: Activation::Tanh, seed: seed as u64, kl_check_minibatch: kl_minibatch,
            adaptive_policy_lr: adaptive.then_some(AdaptiveLr { min: lr * 0.1, max: lr * 3.0 }),
            continue_critic_after_kl: continue_critic, fresh_gae,
            shared_network, shared_value_coef,
            ..PpoConfig::default()
        };
        let mut trainer = Trainer::new(CartPole::new(agents, seed as u64), cfg, &gpu);
        let start = Instant::now();
        let (mut best, mut policy_updates, mut value_updates, mut stops) = (0.0f32, 0usize, 0usize, 0usize);
        for _ in 0..iterations {
            let stats = trainer.iterate();
            best = best.max(stats.mean_episode_length.unwrap_or(0.0));
            policy_updates += stats.policy_minibatches_run;
            value_updates += stats.value_minibatches_run;
            stops += stats.kl_stopped as usize;
            if best >= 450.0 { break; }
        }
        let elapsed = start.elapsed().as_secs_f32();
        total_steps += trainer.total_steps;
        total_seconds += elapsed;
        if best >= 450.0 { solved_steps.push(trainer.total_steps); }
        println!("  seed {seed}: best {best:.1}, {} steps, {elapsed:.2}s, {policy_updates} actor / {value_updates} critic updates, {stops} KL stops, LR {:.2e}{}",
            trainer.total_steps, trainer.learner.policy_lr(), if best >= 450.0 { " (solved)" } else { " (limit reached)" });
    }
    solved_steps.sort_unstable();
    println!("  solved {}/{seeds}; {:.0} overall steps/s", solved_steps.len(), total_steps as f32 / total_seconds);
    if !solved_steps.is_empty() {
        println!("  median steps to 450 among solved seeds: {}", solved_steps[solved_steps.len() / 2]);
    }
}

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let Some((cmd, rest)) = raw.split_first() else {
        eprintln!("usage: bench <sim|nn|gpu|env|contention|kernels|learner|cublas|tensor|ppo|shared> [--option value ...]");
        std::process::exit(2);
    };
    let args = Args::parse(rest);
    if let Some(t) = args.0.get("threads") {
        rayon::ThreadPoolBuilder::new().num_threads(t.parse().expect("--threads")).build_global().unwrap();
    }
    match cmd.as_str() {
        "sim" => bench_sim(&args),
        "nn" => bench_nn(&args),
        "env" => bench_env(&args),
        "gpu" => bench_gpu(&args),
        "contention" => bench_contention(&args),
        "kernels" => bench_kernels(&args),
        "learner" => bench_learner(&args),
        "cublas" => bench_cublas(&args),
        "tensor" => bench_tensor(&args),
        "ppo" => bench_ppo(&args),
        "shared" => shared::run(&args),
        _ => {
            eprintln!("unknown command {cmd}");
            std::process::exit(2);
        }
    }
}
