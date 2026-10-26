//! Watches (or plays against) a trained policy in the RocketSim viewer, in real time.
//!
//!   play [checkpoint_dir] [--mode soccar] [--blue 1] [--orange 1] [--greedy] [--speed 1.0]
//!        [--tick-skip 8] [--episode-secs 300] [--reload-secs 10] [--meshes collision_meshes]
//!        [--camera follow1|birds|director|auto1|free] [--config train.toml] [--no-rewards]
//!
//! Every car is driven by the policy, except a car you take over in the viewer. The policy is
//! reloaded whenever the checkpoint changes, so you can watch a training run improve live.
//!
//! A panel in the viewer shows each car's reward per component, computed as in training from the
//! training config: `--config`, or the copy the train app keeps in the checkpoint folder. That
//! config's tick_skip is also used unless `--tick-skip` is given.
//!
//! Needs `rocketsim-viewer` on PATH (cargo install --locked rocketsim_viewer --version 0.3.2).

mod rewards;

use rlf_common::Rng;
use rlf_env::{ActionParser, DefaultObs, DiscreteActions, GameState, ModeInfo, ObsBuilder, init_meshes, parse_mode};
use rlf_nn::Workspace;
use rlf_ppo::checkpoint::{Policy, change_marker, load_policy};
use rlf_ppo::dist::{argmax, log_softmax, sample};
use rocketsim::{Arena, ArenaConfig, CarBodyConfig, CarControls, GameMode, Team, Vec3A};
use rocketsim_vis::ArenaVisExt;
use rocketsim_vis::pace::TickPacer;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

const ACTION_RESET: u8 = 1;
const ACTION_DRIBBLE: u8 = 2;
const ACTION_LAUNCH: u8 = 4;
/// Ticks the game keeps running after a goal before the next kickoff
const GOAL_REPLAY_TICKS: u32 = 120 * 2;
/// A car you drove goes back to the policy after this many ticks without input
const HUMAN_HOLD_TICKS: u64 = 120 * 2;

/// Port the stock viewer listens on (and `ArenaVisExt` dials)
const VIEWER_PORT: u16 = 39201;

/// Starts `rocketsim-viewer` with its settings menu closed (with the menu open, the viewer ignores
/// the follow keys 1-8) unless one is already listening. `ArenaVisExt` then reuses it.
fn start_viewer(camera: &str) -> Option<std::process::Child> {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], VIEWER_PORT));
    let listening = || std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(200)).is_ok();
    if listening() {
        return None;
    }
    let exe = std::env::var_os("ROCKETSIM_VIEWER").unwrap_or_else(|| "rocketsim-viewer".into());
    let child = std::process::Command::new(&exe)
        .args([VIEWER_PORT.to_string().as_str(), camera, "--no-menu"])
        .spawn()
        .unwrap_or_else(|e| {
            fail(format!(
                "could not start rocketsim-viewer: {e}\n  install it with: cargo install --locked rocketsim_viewer --version 0.3.2\n  (or set ROCKETSIM_VIEWER to the viewer executable)"
            ))
        });
    let start = Instant::now();
    while !listening() {
        if start.elapsed() > Duration::from_secs(10) {
            fail("rocketsim-viewer did not start listening within 10 s");
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    Some(child)
}

/// Any key or button pressed. Following a car in the viewer also sends (neutral) controls for it,
/// so only real input takes a car over.
fn has_input(c: &CarControls) -> bool {
    c.throttle != 0.0 || c.steer != 0.0 || c.pitch != 0.0 || c.yaw != 0.0 || c.roll != 0.0 || c.jump || c.boost || c.handbrake
}

fn fail(msg: impl std::fmt::Display) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1);
}

struct Args {
    dir: PathBuf,
    opts: HashMap<String, String>,
    flags: Vec<String>,
}

impl Args {
    fn parse() -> Self {
        let mut dir = None;
        let (mut opts, mut flags) = (HashMap::new(), Vec::new());
        let raw: Vec<String> = std::env::args().skip(1).collect();
        let mut i = 0;
        while i < raw.len() {
            let a = &raw[i];
            if let Some(key) = a.strip_prefix("--") {
                if key == "greedy" || key == "no-rewards" {
                    flags.push(key.to_string());
                } else {
                    let v = raw.get(i + 1).unwrap_or_else(|| fail(format!("missing value for --{key}")));
                    opts.insert(key.to_string(), v.clone());
                    i += 1;
                }
            } else if dir.is_none() {
                dir = Some(PathBuf::from(a));
            } else {
                fail(format!("unexpected argument {a}"));
            }
            i += 1;
        }
        Self { dir: dir.unwrap_or_else(|| PathBuf::from("checkpoints/soccar_1v1")), opts, flags }
    }

    fn get<T: std::str::FromStr>(&self, key: &str, default: T) -> T {
        match self.opts.get(key) {
            Some(v) => v.parse().unwrap_or_else(|_| fail(format!("invalid value for --{key}: {v}"))),
            None => default,
        }
    }
}

/// Changes with every checkpoint save: the `latest` pointer (written after a complete snapshot),
/// or policy.mlp for checkpoints from before snapshots
fn modified(dir: &Path) -> Option<SystemTime> {
    std::fs::metadata(change_marker(dir)).and_then(|m| m.modified()).ok()
}

fn load(dir: &Path) -> Policy {
    load_policy(dir).unwrap_or_else(|e| fail(format!("loading checkpoint {}: {e}", dir.display())))
}

/// Picks every car's action: observation, normalization, policy forward (CPU), then greedy or sampled
fn decide(policy: &Policy, state: &GameState, info: &ModeInfo, obs: &DefaultObs, greedy: bool, rng: &mut Rng, ws: &mut Workspace) -> Vec<u32> {
    let (n, d) = (state.num_cars(), obs.obs_dim());
    let mut raw = vec![0.0f32; n * d];
    for (car, row) in raw.chunks_exact_mut(d).enumerate() {
        obs.build(state, info, car, row);
    }
    let mut x = vec![0.0f32; n * d];
    match &policy.obs_norm {
        Some(norm) => norm.apply(&raw, &mut x),
        None => x.copy_from_slice(&raw),
    }
    let logits = policy.mlp.forward(&x, n, ws);
    let na = policy.mlp.out_dim();
    let mut lp = vec![0.0f32; na];
    logits
        .chunks_exact(na)
        .map(|z| {
            log_softmax(z, &mut lp);
            (if greedy { argmax(&lp) } else { sample(&lp, rng) }) as u32
        })
        .collect()
}

/// After a reset: events from before it don't count, and the reward panel starts a new episode
fn new_episode(state: &mut GameState, panel: &mut Option<rewards::RewardPanel>) {
    state.clear_events();
    if let Some(p) = panel {
        p.new_episode();
    }
}

fn main() {
    let args = Args::parse();
    let mode_name: String = args.get("mode", "soccar".to_string());
    let mode = parse_mode(&mode_name).filter(|&m| m != GameMode::TheVoid).unwrap_or_else(|| fail(format!("unknown mode {mode_name}")));
    let (blue, orange): (usize, usize) = (args.get("blue", 1), args.get("orange", 1));
    if blue > 3 || orange > 3 || blue + orange == 0 {
        fail("teams need 0-3 cars each, at least one car");
    }
    let greedy = args.flags.iter().any(|f| f == "greedy");
    let speed: f32 = args.get("speed", 1.0);
    let explicit_config: Option<PathBuf> = args.opts.get("config").map(PathBuf::from);
    let settings = rewards::load_settings(&args.dir, explicit_config.as_deref()).unwrap_or_else(|e| fail(e));
    let tick_skip: u32 = args.get("tick-skip", settings.as_ref().and_then(|s| s.tick_skip).unwrap_or(8));
    let episode_ticks = (args.get::<f32>("episode-secs", 300.0) * 120.0) as u64;
    let reload_every = Duration::from_secs_f32(args.get("reload-secs", 10.0));
    let meshes: String = args.get("meshes", "collision_meshes".to_string());
    let camera: String = args.get("camera", "follow1".to_string());
    if speed <= 0.0 || tick_skip == 0 {
        fail("--speed and --tick-skip must be positive");
    }

    let mut policy = load(&args.dir);
    let obs = DefaultObs;
    let actions = DiscreteActions::new();
    if policy.mlp.in_dim() != obs.obs_dim() || policy.mlp.out_dim() != actions.num_actions() {
        fail(format!(
            "checkpoint expects {} observations and {} actions, this build has {} and {}",
            policy.mlp.in_dim(),
            policy.mlp.out_dim(),
            obs.obs_dim(),
            actions.num_actions()
        ));
    }

    init_meshes(&meshes, &[mode]).unwrap_or_else(|e| fail(e));
    let mut rng = Rng::new(SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64));
    let mut arena = Arena::new_with_config(ArenaConfig::new(mode).with_rng_seed(rng.next_u64()));
    for _ in 0..blue {
        arena.add_car(Team::Blue, CarBodyConfig::OCTANE);
    }
    for _ in 0..orange {
        arena.add_car(Team::Orange, CarBodyConfig::OCTANE);
    }
    arena.reset_to_random_kickoff(Some(rng.next_u64()));
    let info = ModeInfo::new(&arena);
    let mut state = GameState::new(&arena);
    // The viewer window stays open after this program exits; the next run reuses it
    let _viewer = start_viewer(&camera);
    if let Err(e) = arena.try_set_vis_enabled(true) {
        fail(format!(
            "could not start or reach rocketsim-viewer: {e}\n  install it with: cargo install --locked rocketsim_viewer --version 0.3.2\n  (or set ROCKETSIM_VIEWER to the viewer executable)"
        ));
    }

    let show_rewards = !args.flags.iter().any(|f| f == "no-rewards");
    let mut panel = settings.as_ref().filter(|_| show_rewards).map(|s| rewards::RewardPanel::new(&s.rewards, arena.debug_renderer()));
    let n_cars = blue + orange;
    println!("rlf play: {mode:?} {blue}v{orange}, {} actions, speed {speed}x", if greedy { "greedy" } else { "sampled" });
    println!("  checkpoint  {} (iteration {}, {:.1}M steps)", args.dir.display(), policy.iteration, policy.total_steps as f64 / 1e6);
    println!("  viewer      click the viewer window, press 1-{n_cars} to follow a car, 9 director cam, F free cam, Esc settings");
    println!("              press any driving key to take the followed car over (back to the policy 2s after you stop)");
    println!("              viewer reset = new kickoff, launch = ball up, dribble = ball onto your car");
    println!("  reload      the policy reloads when the checkpoint changes (checked every {:.0}s)", reload_every.as_secs_f32());
    match (&settings, show_rewards) {
        (Some(s), true) => println!("  rewards     panel in the viewer, from {} (tick skip {tick_skip})", s.source.display()),
        (Some(_), false) => println!("  rewards     panel off (--no-rewards)"),
        (None, _) => println!("  rewards     no panel: no train_config.toml in the checkpoint folder (train once with this build, or pass --config)"),
    }

    let mut ws = Workspace::default();
    let mut controls = vec![CarControls::default(); n_cars];
    let mut pacer = TickPacer::new(Duration::from_secs_f64(1.0 / 120.0 / speed as f64), 5);
    let (mut tick, mut since_kickoff) = (0u64, 0u64);
    let mut goal_countdown: Option<u32> = None;
    let mut score = [0u32; 2];
    // (car, tick of the last real input)
    let mut human: Option<(usize, u64)> = None;
    let mut last_mod = modified(&args.dir);
    let mut last_check = Instant::now();

    loop {
        for _ in 0..pacer.wait() {
            // A new policy decision every tick_skip ticks, from the state the cars see now
            if tick % tick_skip as u64 == 0 && goal_countdown.is_none() {
                state.refresh(&arena);
                // The reward of the step that just ended, as training computes it
                if let Some(p) = &mut panel {
                    p.step(&state, &info);
                }
                let acts = decide(&policy, &state, &info, &obs, greedy, &mut rng, &mut ws);
                for (car, &a) in acts.iter().enumerate() {
                    controls[car] = actions.parse(a, &state, car);
                }
                state.clear_events();
            }

            // A car you drive in the viewer uses your input instead of the policy
            let viewer = arena.latest_vis_controls().filter(|m| (m.car_index as usize) < n_cars);
            if let Some(m) = viewer.filter(|m| has_input(&m.controls)) {
                let car = m.car_index as usize;
                if human.map(|h| h.0) != Some(car) {
                    println!("  you are driving car {car} ({:?})", state.cars[car].team);
                }
                human = Some((car, tick));
            }
            if let Some((car, last)) = human {
                let switched = viewer.is_some_and(|m| m.car_index as usize != car);
                if tick - last > HUMAN_HOLD_TICKS || switched {
                    println!("  car {car} is back under policy control");
                    human = None;
                }
            }
            for (car, c) in controls.iter().enumerate() {
                let c = match (human, viewer) {
                    (Some((h, _)), Some(m)) if h == car && m.car_index as usize == car => m.controls,
                    // Driving but no fresh input this tick: release the controls
                    (Some((h, _)), None) if h == car => CarControls::default(),
                    _ => *c,
                };
                arena.set_car_controls(car, c);
            }

            let requests = arena.take_vis_actions();
            if requests & ACTION_RESET != 0 {
                arena.reset_to_random_kickoff(Some(rng.next_u64()));
                since_kickoff = 0;
                goal_countdown = None;
                new_episode(&mut state, &mut panel);
            }
            if requests & ACTION_LAUNCH != 0 {
                let v = Vec3A::new(rng.range_f32(-800.0, 800.0), rng.range_f32(-800.0, 800.0), 1800.0);
                arena.edit_ball_state(|b| b.phys.vel = v);
            }
            if requests & ACTION_DRIBBLE != 0 {
                let car = human.map_or(0, |h| h.0);
                let (pos, vel) = (arena.get_car_state(car).phys.pos, arena.get_car_state(car).phys.vel);
                arena.edit_ball_state(|b| {
                    b.phys.pos = pos + Vec3A::new(0.0, 0.0, 130.0);
                    b.phys.vel = vel;
                    b.phys.ang_vel = Vec3A::ZERO;
                });
            }

            for e in arena.step_tick() {
                state.record(e);
            }
            tick += 1;
            since_kickoff += 1;

            match goal_countdown {
                Some(0) => {
                    arena.reset_to_random_kickoff(Some(rng.next_u64()));
                    since_kickoff = 0;
                    goal_countdown = None;
                    new_episode(&mut state, &mut panel);
                }
                Some(t) => goal_countdown = Some(t - 1),
                None if arena.is_ball_scored() => {
                    // The ball ends on the side of the team that conceded (Blue defends -Y)
                    let scorer = if arena.get_ball_state().phys.pos.y > 0.0 { Team::Blue } else { Team::Orange };
                    score[scorer as usize] += 1;
                    println!("  GOAL {scorer:?}   blue {} - {} orange   ({:.1}s after kickoff)", score[0], score[1], since_kickoff as f32 / 120.0);
                    goal_countdown = Some(GOAL_REPLAY_TICKS);
                    // A goal ends training's step at once, with the goal in that step's reward
                    if let Some(p) = &mut panel {
                        state.refresh(&arena);
                        state.goal_scored_by = Some(scorer);
                        p.step(&state, &info);
                        state.clear_events();
                    }
                }
                None if since_kickoff >= episode_ticks => {
                    println!("  no goal for {:.0}s: new kickoff", since_kickoff as f32 / 120.0);
                    arena.reset_to_random_kickoff(Some(rng.next_u64()));
                    since_kickoff = 0;
                    new_episode(&mut state, &mut panel);
                }
                None => {}
            }
        }

        if last_check.elapsed() >= reload_every {
            last_check = Instant::now();
            let m = modified(&args.dir);
            if m.is_some() && m != last_mod {
                // `latest` only ever names a complete snapshot; an old-style checkpoint can still be
                // mid-save, in which case the old policy is kept and the load retried next time
                match load_policy(&args.dir) {
                    Ok(p) if p.mlp.in_dim() == obs.obs_dim() && p.mlp.out_dim() == actions.num_actions() => {
                        policy = p;
                        last_mod = m;
                        println!("  reloaded policy: iteration {} ({:.1}M steps)", policy.iteration, policy.total_steps as f64 / 1e6);
                    }
                    Ok(_) => println!("  checkpoint changed shape, keeping the current policy"),
                    Err(e) => println!("  reload failed ({e}), retrying"),
                }
            }
        }
    }
}
