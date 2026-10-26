//! Plays a trained rlf policy in real Rocket League through RLBot v5.
//!
//!   rlf-bot [--model DIR] [--tick-skip N] [--sample] [--seed N]
//!
//! `--model` is a checkpoint folder (the newest snapshot is used) or a folder with `policy.mlp` and
//! `state.bin`; relative paths are tried from the working directory, then next to the executable.
//! `--tick-skip` must match the training config: the bot decides every N ticks (120 per second)
//! and holds the controls in between. Actions are the most likely ones unless `--sample` is given.
//!
//! RLBot starts this through `bot.toml`. Every car this process controls gets its own agent; they
//! share one copy of the policy.

mod convert;

use convert::Converter;
use rlbot::RLBotConnection;
use rlbot::agents::{BotAgent, run_bot_agents};
use rlbot::flat::{ControllableInfo, FieldInfo, GamePacket, MatchConfiguration, PlayerInput};
use rlbot::util::{AgentEnvironment, PacketQueue};
use rlf_common::Rng;
use rlf_env::{ActionParser, DefaultObs, DiscreteActions, ObsBuilder};
use rlf_nn::Workspace;
use rlf_ppo::checkpoint::{Policy, load_policy};
use rlf_ppo::dist::{argmax, log_softmax, sample};
use rocketsim::CarControls;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

const AGENT_ID: &str = "rlf/rlf-bot";

struct Settings {
    policy: Policy,
    tick_skip: u32,
    greedy: bool,
    seed: u64,
}

static SETTINGS: OnceLock<Settings> = OnceLock::new();

fn settings() -> &'static Settings {
    SETTINGS.get().expect("settings are set before the agents start")
}

fn fail(msg: impl std::fmt::Display) -> ! {
    eprintln!("rlf-bot: {msg}");
    std::process::exit(1);
}

/// `p` as given if it exists, else next to the executable
fn resolve(p: &str) -> PathBuf {
    let given = PathBuf::from(p);
    if given.is_absolute() || given.exists() {
        return given;
    }
    std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join(p))).filter(|q| q.exists()).unwrap_or(given)
}

fn parse_args() -> Settings {
    let (mut model, mut tick_skip, mut greedy, mut seed) = ("model".to_string(), 8u32, true, None);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = |name: &str| args.next().unwrap_or_else(|| fail(format!("{name} needs a value")));
        match a.as_str() {
            "--model" => model = value("--model"),
            "--tick-skip" => tick_skip = value("--tick-skip").parse().unwrap_or_else(|_| fail("--tick-skip needs a whole number")),
            "--sample" => greedy = false,
            "--seed" => seed = Some(value("--seed").parse().unwrap_or_else(|_| fail("--seed needs a whole number"))),
            other => fail(format!("unknown argument '{other}' (options: --model DIR, --tick-skip N, --sample, --seed N)")),
        }
    }
    if tick_skip == 0 {
        fail("--tick-skip must be at least 1");
    }
    let dir = resolve(&model);
    let policy = load_policy(&dir).unwrap_or_else(|e| fail(format!("loading the policy from {}: {e}", dir.display())));
    let (obs_dim, actions) = (DefaultObs.obs_dim(), DiscreteActions::new().num_actions());
    if policy.mlp.in_dim() != obs_dim || policy.mlp.out_dim() != actions {
        fail(format!(
            "{} has {} inputs and {} outputs, but this bot builds {obs_dim} observations and has {actions} actions",
            dir.display(),
            policy.mlp.in_dim(),
            policy.mlp.out_dim()
        ));
    }
    println!(
        "rlf-bot: policy from {} (iteration {}, {} steps), tick skip {tick_skip}, {} actions",
        dir.display(),
        policy.iteration,
        policy.total_steps,
        if greedy { "most likely" } else { "sampled" }
    );
    let seed = seed.unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64));
    Settings { policy, tick_skip, greedy, seed }
}

struct RlfAgent {
    index: usize,
    conv: Converter,
    actions: DiscreteActions,
    ws: Workspace,
    rng: Rng,
    raw: Vec<f32>,
    input: Vec<f32>,
    logp: Vec<f32>,
    /// What the car is doing until the next decision
    held: CarControls,
    /// Frame of the next decision
    next_decision: Option<u32>,
}

impl RlfAgent {
    fn decide(&mut self, packet: &GamePacket) {
        let s = settings();
        let (state, info) = self.conv.update(packet, self.index, self.held);
        DefaultObs.build(state, info, self.index, &mut self.raw);
        match &s.policy.obs_norm {
            Some(norm) => norm.apply(&self.raw, &mut self.input),
            None => self.input.copy_from_slice(&self.raw),
        }
        let logits = s.policy.mlp.forward(&self.input, 1, &mut self.ws);
        log_softmax(logits, &mut self.logp);
        let action = if s.greedy { argmax(&self.logp) } else { sample(&self.logp, &mut self.rng) };
        self.held = self.actions.parse(action as u32, state, self.index);
    }
}

impl BotAgent for RlfAgent {
    fn new(_team: u32, info: ControllableInfo, match_config: Arc<MatchConfiguration>, field: Arc<FieldInfo>, _queue: &mut PacketQueue) -> Self {
        let s = settings();
        let (mode, warning) = convert::game_mode(match_config.game_mode);
        let conv = Converter::new(mode, &field);
        for w in warning.iter().chain(&conv.map.warnings) {
            println!("rlf-bot (car {}): {w}", info.index);
        }
        let d = DefaultObs.obs_dim();
        Self {
            index: info.index as usize,
            conv,
            actions: DiscreteActions::new(),
            ws: Workspace::default(),
            rng: Rng::new(s.seed ^ (info.index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
            raw: vec![0.0; d],
            input: vec![0.0; d],
            logp: vec![0.0; s.policy.mlp.out_dim()],
            held: CarControls::default(),
            next_decision: None,
        }
    }

    fn tick(&mut self, packet: &GamePacket, queue: &mut PacketQueue) {
        if packet.players.len() <= self.index || packet.balls.is_empty() {
            return;
        }
        let frame = packet.match_info.frame_num;
        let tick_skip = settings().tick_skip;
        // Decide every tick_skip frames (and start over if the frame counter went back)
        let due = self.next_decision.is_none_or(|next| frame >= next || next > frame.saturating_add(tick_skip));
        if due {
            self.decide(packet);
            self.next_decision = Some(frame.saturating_add(tick_skip));
        } else {
            // Keep the tracked state (touches, tile damage) current between decisions
            self.conv.update(packet, self.index, self.held);
        }
        queue.push(PlayerInput { player_index: self.index as u32, controller_state: convert::controls(self.held) });
    }
}

fn main() {
    let s = parse_args();
    if SETTINGS.set(s).is_err() {
        unreachable!("settings are set once");
    }
    let AgentEnvironment { server_addr, agent_id } = AgentEnvironment::from_env();
    let agent_id = agent_id.unwrap_or_else(|| AGENT_ID.into());
    let connection = RLBotConnection::new(&server_addr).unwrap_or_else(|e| fail(format!("connecting to RLBot at {server_addr}: {e}")));
    println!("rlf-bot: connected to {server_addr} as {agent_id}");
    if let Err(e) = run_bot_agents::<RlfAgent>(agent_id, false, false, connection) {
        fail(format!("stopped: {e}"));
    }
}
