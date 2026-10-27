//! Live full-screen training dashboard.
//!
//! Runs on its own low-priority thread: the training loop sends one message per iteration over a
//! channel and never waits for drawing. The simulation keeps every core busy, so every bit of CPU
//! spent here, including the terminal application's own rendering work, comes out of physics.
//! Hence: a low redraw rate (default 2 per second, new data in between is batched into the next
//! frame), charts downsampled to the panel's resolution, and the lowest thread priority.

use ratatui::DefaultTerminal;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style, Stylize};
use ratatui::symbols::Marker;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Axis, Block, BorderType, Chart, Dataset, GraphType, Paragraph};
use rlf_ppo::IterStats;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Iterations kept for charts and trends
const HISTORY: usize = 600;
/// Points shown in the inline trend sparklines
const SPARK: usize = 40;
/// Redraw for the clock alone this often (new data redraws at the frame rate)
const CLOCK_REDRAW: Duration = Duration::from_secs(5);

/// Lets the OS run the drawing thread only when the simulation threads leave a core idle
fn lower_thread_priority() {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut std::ffi::c_void;
            fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
        }
        const THREAD_PRIORITY_LOWEST: i32 = -2;
        // SAFETY: the pseudo-handle of the calling thread is always valid
        unsafe {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
        }
    }
}

/// At most `max_points` points: averages consecutive points into buckets (the chart cannot show
/// more detail than its cells anyway, and fewer points means less to rasterize)
fn downsample(points: Vec<(f64, f64)>, max_points: usize) -> Vec<(f64, f64)> {
    if points.len() <= max_points || max_points == 0 {
        return points;
    }
    let per = points.len().div_ceil(max_points);
    points
        .chunks(per)
        .map(|c| {
            let n = c.len() as f64;
            (c.iter().map(|p| p.0).sum::<f64>() / n, c.iter().map(|p| p.1).sum::<f64>() / n)
        })
        .collect()
}

/// Static facts about the run, shown in the header
pub struct RunInfo {
    pub config: String,
    pub gpu: String,
    pub arenas: String,
    pub agents: usize,
    pub policy: String,
    pub value: String,
    pub steps_per_iter: usize,
    pub epochs: usize,
    pub overlap: bool,
    pub seed: String,
    pub checkpoint: String,
    pub tick_skip: u32,
}

pub enum Msg {
    Iter(Box<IterStats>, bool),
    Log(String),
}

/// Requests from the keyboard, polled by the training loop between iterations
#[derive(Default)]
pub struct Controls {
    pub stop: AtomicBool,
    pub save_now: AtomicBool,
}

pub struct Tui {
    pub tx: Sender<Msg>,
    handle: JoinHandle<()>,
}

impl Tui {
    /// Takes over the terminal (alternate screen) and starts drawing
    pub fn start(info: RunInfo, controls: Arc<Controls>, fps: f32) -> std::io::Result<Self> {
        let terminal = ratatui::try_init()?;
        let (tx, rx) = channel();
        let frame = Duration::from_secs_f32(1.0 / fps.clamp(0.2, 30.0));
        let handle = std::thread::spawn(move || {
            lower_thread_priority();
            let mut app = App::new(info, controls);
            app.run(terminal, rx, frame);
            ratatui::restore();
        });
        Ok(Self { tx, handle })
    }

    pub fn log(&self, line: impl Into<String>) {
        let _ = self.tx.send(Msg::Log(line.into()));
    }

    /// Closes the dashboard and gives the terminal back
    pub fn finish(self) {
        drop(self.tx);
        let _ = self.handle.join();
    }
}

/// One iteration's numbers kept for charts and trends
#[derive(Clone, Copy)]
struct Point {
    iter: f64,
    sps: f32,
    collect: f32,
    consume: f32,
    blue: Option<f32>,
    length: Option<f32>,
    entropy: f32,
    kl: f32,
    clip: f32,
    vloss: f32,
    ev: f32,
}

struct App {
    info: RunInfo,
    controls: Arc<Controls>,
    started: Instant,
    history: VecDeque<Point>,
    rewards: Vec<(String, VecDeque<f32>)>,
    last: Option<IterStats>,
    log: VecDeque<String>,
    goals: [u64; 2],
    episodes: u64,
    stopping: bool,
}

/// 12345678 -> "12.35M", 259000 -> "259k"
fn si(x: f32) -> String {
    match x.abs() {
        v if v >= 1e9 => format!("{:.2}B", x / 1e9),
        v if v >= 1e6 => format!("{:.2}M", x / 1e6),
        v if v >= 1e3 => format!("{:.0}k", x / 1e3),
        _ => format!("{x:.0}"),
    }
}

fn hms(secs: f32) -> String {
    let s = secs.max(0.0) as u64;
    if s >= 86400 { format!("{}d {:02}:{:02}:{:02}", s / 86400, s / 3600 % 24, s / 60 % 60, s % 60) } else { format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60) }
}

/// Text sparkline of the last values, scaled to their own min..max
fn spark<'a>(values: impl Iterator<Item = &'a f32>) -> String {
    const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let v: Vec<f32> = values.copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return String::new();
    }
    let (lo, hi) = v.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
    let span = (hi - lo).max(1e-12);
    v.iter().map(|&x| BARS[(((x - lo) / span) * 7.0).round() as usize]).collect()
}

fn label(s: &str) -> Span<'static> {
    Span::styled(format!("{s:<10}"), Style::new().fg(Color::DarkGray))
}

fn panel(title: &str) -> Block<'static> {
    Block::bordered().border_type(BorderType::Rounded).border_style(Style::new().fg(Color::DarkGray)).title(Span::styled(format!(" {title} "), Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD)))
}

impl App {
    fn new(info: RunInfo, controls: Arc<Controls>) -> Self {
        Self { info, controls, started: Instant::now(), history: VecDeque::new(), rewards: Vec::new(), last: None, log: VecDeque::new(), goals: [0; 2], episodes: 0, stopping: false }
    }

    fn push_log(&mut self, line: String) {
        let t = hms(self.started.elapsed().as_secs_f32());
        self.log.push_back(format!("{t}  {line}"));
        while self.log.len() > 50 {
            self.log.pop_front();
        }
    }

    fn on_iter(&mut self, s: IterStats, saved: bool) {
        let per = |secs: f32| if secs > 0.0 { s.steps as f32 / secs } else { 0.0 };
        let secs_per_step = self.info.tick_skip as f32 / 120.0;
        self.history.push_back(Point {
            iter: s.iteration as f64,
            sps: per(s.iter_secs),
            collect: per(s.collect_secs),
            consume: per(s.train_secs),
            blue: s.mean_blue_return,
            length: s.mean_episode_length.map(|l| l * secs_per_step),
            entropy: s.policy.entropy,
            kl: s.policy.approx_kl,
            clip: s.policy.clip_frac,
            vloss: s.value_loss,
            ev: s.explained_variance,
        });
        while self.history.len() > HISTORY {
            self.history.pop_front();
        }
        for (name, v) in &s.reward_components {
            match self.rewards.iter_mut().find(|r| &r.0 == name) {
                Some(r) => r.1.push_back(*v),
                None => self.rewards.push((name.clone(), VecDeque::from([*v]))),
            }
        }
        for r in &mut self.rewards {
            while r.1.len() > HISTORY {
                r.1.pop_front();
            }
        }
        self.goals[0] += s.goals_blue as u64;
        self.goals[1] += s.goals_orange as u64;
        self.episodes += s.episodes as u64;
        if saved {
            self.push_log(format!("checkpoint saved (iteration {})", s.iteration));
        }
        self.last = Some(s);
    }

    fn on_key(&mut self, code: KeyCode, mods: KeyModifiers) {
        match code {
            KeyCode::Char('q') | KeyCode::Esc => self.request_stop(),
            KeyCode::Char('c') if mods.contains(KeyModifiers::CONTROL) => self.request_stop(),
            KeyCode::Char('s') => {
                self.controls.save_now.store(true, Ordering::Relaxed);
                self.push_log("saving after this iteration".into());
            }
            _ => {}
        }
    }

    fn request_stop(&mut self) {
        if !self.stopping {
            self.stopping = true;
            self.controls.stop.store(true, Ordering::Relaxed);
            self.push_log("stopping: finishing this iteration, then saving and exiting".into());
        }
    }

    fn run(&mut self, mut terminal: DefaultTerminal, rx: Receiver<Msg>, frame: Duration) {
        let mut dirty = true;
        let mut last_draw = Instant::now() - frame;
        loop {
            loop {
                match rx.try_recv() {
                    Ok(Msg::Iter(s, saved)) => {
                        self.on_iter(*s, saved);
                        dirty = true;
                    }
                    Ok(Msg::Log(l)) => {
                        self.push_log(l);
                        dirty = true;
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return,
                }
            }
            // Redraw at most once per frame: on new data, or every few seconds for the clock
            let since = last_draw.elapsed();
            if (dirty && since >= frame) || since >= CLOCK_REDRAW {
                let _ = terminal.draw(|f| self.draw(f));
                last_draw = Instant::now();
                dirty = false;
            }
            // Sleep until the next frame is due (or a key arrives)
            let wait = frame.saturating_sub(last_draw.elapsed()).max(Duration::from_millis(20));
            if event::poll(wait).unwrap_or(false) {
                match event::read() {
                    Ok(Event::Key(k)) if k.kind == KeyEventKind::Press => {
                        self.on_key(k.code, k.modifiers);
                        dirty = true;
                    }
                    Ok(Event::Resize(..)) => dirty = true,
                    _ => {}
                }
            }
        }
    }

    fn draw(&self, f: &mut ratatui::Frame) {
        let [header, charts, stats, log] = Layout::vertical([Constraint::Length(5), Constraint::Min(10), Constraint::Length(9), Constraint::Length(7)]).areas(f.area());
        self.draw_header(f, header);
        let [left, right] = Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)]).areas(charts);
        self.draw_speed_chart(f, left);
        self.draw_return_chart(f, right);
        let [learn, rew] = Layout::horizontal([Constraint::Percentage(45), Constraint::Percentage(55)]).areas(stats);
        self.draw_learning(f, learn);
        self.draw_rewards(f, rew);
        self.draw_log(f, log);
    }

    fn draw_header(&self, f: &mut ratatui::Frame, area: Rect) {
        let i = &self.info;
        let elapsed = self.started.elapsed().as_secs_f32();
        let mut lines = vec![Line::from(vec![
            Span::styled(" rlf ", Style::new().fg(Color::Black).bg(Color::Cyan).bold()),
            Span::raw("  "),
            Span::styled(&i.config, Style::new().bold()),
            Span::styled(format!("   {}   {} ({} agents)   seed {}", i.gpu, i.arenas, i.agents, i.seed), Style::new().fg(Color::DarkGray)),
        ])];
        match &self.last {
            Some(s) => {
                let p = self.history.back().copied().unwrap();
                // Average over the last 10 iterations for the headline numbers
                let recent: Vec<&Point> = self.history.iter().rev().take(10).collect();
                let avg = |g: fn(&Point) -> f32| recent.iter().map(|p| g(p)).sum::<f32>() / recent.len() as f32;
                let sps = avg(|p| p.sps);
                let to_next_b = ((s.total_steps / 1_000_000_000 + 1) * 1_000_000_000 - s.total_steps) as f32 / sps.max(1.0);
                let bound = if s.collect_secs >= s.train_secs { "collection-bound" } else { "training-bound" };
                lines.push(Line::from(vec![
                    label("iteration"),
                    Span::styled(format!("{:<10}", s.iteration), Style::new().bold()),
                    label("steps"),
                    Span::styled(format!("{:<10}", si(s.total_steps as f32)), Style::new().bold()),
                    label("elapsed"),
                    Span::styled(format!("{:<14}", hms(elapsed)), Style::new().bold()),
                    label("next 1B in"),
                    Span::styled(hms(to_next_b), Style::new().bold()),
                ]));
                lines.push(Line::from(vec![
                    label("speed"),
                    Span::styled(format!("{:<10}", format!("{} sps", si(sps))), Style::new().fg(Color::Green).bold()),
                    label("collect"),
                    Span::styled(format!("{:<10}", si(avg(|p| p.collect))), Style::new().fg(Color::Yellow)),
                    label("train"),
                    Span::styled(format!("{:<14}", si(avg(|p| p.consume))), Style::new().fg(Color::Magenta)),
                    Span::styled(format!("{bound}  ·  {:.2}s/iter  ·  env {:.2}s  nn {:.2}s  ·  last {}", p.sps.recip() * s.steps as f32, s.collect_env_secs, s.collect_infer_secs, si(p.sps)), Style::new().fg(Color::DarkGray)),
                ]));
            }
            None => lines.push(Line::styled("  waiting for the first iteration...", Style::new().fg(Color::DarkGray))),
        }
        f.render_widget(Paragraph::new(lines).block(panel("training")), area);
    }

    fn series(&self, g: impl Fn(&Point) -> Option<f32>) -> Vec<(f64, f64)> {
        self.history.iter().filter_map(|p| g(p).map(|v| (p.iter, v as f64))).collect()
    }

    fn x_bounds(&self) -> [f64; 2] {
        let lo = self.history.front().map_or(0.0, |p| p.iter);
        let hi = self.history.back().map_or(1.0, |p| p.iter);
        [lo, hi.max(lo + 1.0)]
    }

    fn chart(&self, f: &mut ratatui::Frame, area: Rect, title: &str, sets: Vec<(&str, Color, Vec<(f64, f64)>)>, y_fmt: fn(f64) -> String) {
        let ys: Vec<f64> = sets.iter().flat_map(|s| s.2.iter().map(|p| p.1)).collect();
        if ys.is_empty() {
            f.render_widget(Paragraph::new(" no data yet").fg(Color::DarkGray).block(panel(title)), area);
            return;
        }
        let (mut lo, mut hi) = ys.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &y| (a.min(y), b.max(y)));
        let pad = ((hi - lo) * 0.08).max(1e-9);
        lo -= pad;
        hi += pad;
        let xb = self.x_bounds();
        // Braille gives 2 dots per cell column
        let max_points = area.width.saturating_sub(10) as usize * 2;
        let sets: Vec<(&str, Color, Vec<(f64, f64)>)> = sets.into_iter().map(|(n, c, d)| (n, c, downsample(d, max_points))).collect();
        let datasets: Vec<Dataset> = sets.iter().map(|(name, color, data)| Dataset::default().name(*name).marker(Marker::Braille).graph_type(GraphType::Line).style(Style::new().fg(*color)).data(data)).collect();
        let chart = Chart::new(datasets)
            .block(panel(title))
            .x_axis(Axis::default().bounds(xb).labels([format!("{:.0}", xb[0]), format!("{:.0}", xb[1])]).style(Style::new().fg(Color::DarkGray)))
            .y_axis(Axis::default().bounds([lo, hi]).labels([y_fmt(lo), y_fmt((lo + hi) / 2.0), y_fmt(hi)]).style(Style::new().fg(Color::DarkGray)));
        f.render_widget(chart, area);
    }

    fn draw_speed_chart(&self, f: &mut ratatui::Frame, area: Rect) {
        let sets = vec![
            ("overall", Color::Green, self.series(|p| Some(p.sps))),
            ("collect", Color::Yellow, self.series(|p| Some(p.collect))),
            ("train", Color::Magenta, self.series(|p| Some(p.consume))),
        ];
        self.chart(f, area, "steps per second", sets, |v| si(v as f32));
    }

    fn draw_return_chart(&self, f: &mut ratatui::Frame, area: Rect) {
        // Moving average over 20 iterations: per-iteration returns are noisy
        let raw: Vec<(f64, f32)> = self.history.iter().filter_map(|p| p.blue.map(|b| (p.iter, b))).collect();
        let smooth: Vec<(f64, f64)> = (0..raw.len())
            .map(|k| {
                let w = &raw[k.saturating_sub(19)..=k];
                (raw[k].0, (w.iter().map(|x| x.1).sum::<f32>() / w.len() as f32) as f64)
            })
            .collect();
        let goals = format!("blue return (20-iteration average) · goals {}-{} · {} episodes", self.goals[0], self.goals[1], si(self.episodes as f32));
        self.chart(f, area, &goals, vec![("blue", Color::Blue, smooth)], |v| format!("{v:+.1}"));
    }

    fn draw_learning(&self, f: &mut ratatui::Frame, area: Rect) {
        let tail = |g: fn(&Point) -> f32| -> (f32, String) {
            let v: Vec<f32> = self.history.iter().rev().take(SPARK).rev().map(g).collect();
            (v.last().copied().unwrap_or(f32::NAN), spark(v.iter()))
        };
        let row = |name: &str, (_, s): (f32, String), fmt: String| {
            Line::from(vec![label(name), Span::styled(format!("{fmt:>9}  "), Style::new().bold()), Span::styled(s, Style::new().fg(Color::Cyan))]).to_owned()
        };
        let mut lines = Vec::new();
        let (e, es) = tail(|p| p.entropy);
        lines.push(row("entropy", (e, es), format!("{e:.3}")));
        let (k, ks) = tail(|p| p.kl);
        lines.push(row("kl", (k, ks), format!("{k:.4}")));
        let (c, cs) = tail(|p| p.clip);
        lines.push(row("clip", (c, cs), format!("{:.1}%", c * 100.0)));
        let (v, vs) = tail(|p| p.vloss);
        lines.push(row("value loss", (v, vs), format!("{v:.3}")));
        let (x, xs) = tail(|p| p.ev);
        lines.push(row("explained", (x, xs), format!("{x:.2}")));
        let len: Vec<f32> = self.history.iter().rev().take(SPARK).rev().filter_map(|p| p.length).collect();
        let l = len.last().copied().unwrap_or(f32::NAN);
        lines.push(row("ep length", (l, spark(len.iter())), format!("{l:.1}s")));
        if let Some(s) = &self.last {
            lines.push(Line::styled(format!("ep {}/{} of {} | mb {}/{} | {} steps", s.policy_epochs_run, s.value_epochs_run, self.info.epochs, s.policy_minibatches_run, s.value_minibatches_run, si(self.info.steps_per_iter as f32)), Style::new().fg(Color::DarkGray)));
        }
        f.render_widget(Paragraph::new(lines).block(panel("learning (last 40 iterations)")), area);
    }

    fn draw_rewards(&self, f: &mut ratatui::Frame, area: Rect) {
        let mut lines: Vec<Line> = self
            .rewards
            .iter()
            .map(|(name, vals)| {
                let v = vals.back().copied().unwrap_or(0.0);
                let color = if v > 0.0 { Color::Green } else if v < 0.0 { Color::Red } else { Color::Gray };
                Line::from(vec![
                    Span::styled(format!("{name:<14}"), Style::new().fg(Color::DarkGray)),
                    Span::styled(format!("{v:>+10.5}  "), Style::new().fg(color).bold()),
                    Span::styled(spark(vals.iter().rev().take(SPARK).rev()), Style::new().fg(Color::Cyan)),
                ])
            })
            .collect();
        if lines.is_empty() {
            lines.push(Line::styled(" no data yet", Style::new().fg(Color::DarkGray)));
        }
        f.render_widget(Paragraph::new(lines).block(panel("rewards (mean per step, unweighted)")), area);
    }

    fn draw_log(&self, f: &mut ratatui::Frame, area: Rect) {
        let rows = area.height.saturating_sub(2) as usize;
        let mut lines: Vec<Line> = self.log.iter().rev().take(rows.saturating_sub(1)).rev().map(|l| Line::raw(l.clone())).collect();
        lines.push(Line::from(vec![
            Span::styled(" q ", Style::new().fg(Color::Black).bg(Color::Gray)),
            Span::styled(" save & quit   ", Style::new().fg(Color::DarkGray)),
            Span::styled(" s ", Style::new().fg(Color::Black).bg(Color::Gray)),
            Span::styled(" save now   ", Style::new().fg(Color::DarkGray)),
            Span::styled(format!("checkpoints: {}   networks: policy {} · value {}   overlap {}", self.info.checkpoint, self.info.policy, self.info.value, if self.info.overlap { "on" } else { "off" }), Style::new().fg(Color::DarkGray)),
        ]));
        f.render_widget(Paragraph::new(lines).block(panel("events")), area);
    }
}
