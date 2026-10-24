//! Throughput benchmarks.
//!
//!   bench sim [--mode soccar|hoops|heatseeker|snowday|dropshot|void] [--team-size N] [--arenas N]
//!             [--tick-skip N] [--seconds S] [--threads N] [--meshes DIR]
//!   bench nn  [--batch N] [--seconds S] [--threads N]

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

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let Some((cmd, rest)) = raw.split_first() else {
        eprintln!("usage: bench <sim|nn> [--option value ...]");
        std::process::exit(2);
    };
    let args = Args::parse(rest);
    if let Some(t) = args.0.get("threads") {
        rayon::ThreadPoolBuilder::new().num_threads(t.parse().expect("--threads")).build_global().unwrap();
    }
    match cmd.as_str() {
        "sim" => bench_sim(&args),
        "nn" => bench_nn(&args),
        _ => {
            eprintln!("unknown command {cmd}");
            std::process::exit(2);
        }
    }
}
