//! Desktop GUI for rlf: edit training configs, start and watch runs, compare them, and run play,
//! eval and bench. A Tauri app: this is the back end the web front end (apps/gui/ui) calls into.
//!
//!   cd apps/gui/ui && npm install && npm run build   (once, and after front-end changes)
//!   cargo run --release -p gui

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod configs;
mod files;
mod jobs;
mod procs;
mod runs;
mod settings;
mod setup;
mod workspace;

use serde_json::Value;
use settings::Settings;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use tauri::{Manager, State};

struct App {
    settings: Mutex<Settings>,
    settings_path: PathBuf,
    jobs: jobs::Jobs,
    launched: Mutex<runs::Launched>,
}

impl App {
    fn settings(&self) -> Settings {
        self.settings.lock().unwrap().clone()
    }

    fn root(&self) -> Result<PathBuf, String> {
        self.settings().require_root()
    }

    /// A run folder the front end named (relative to the workspace, or absolute)
    fn run_dir(&self, dir: &str) -> Result<PathBuf, String> {
        Ok(settings::resolve(&self.root()?, dir))
    }
}

type Res<T> = Result<T, String>;

#[derive(serde::Serialize)]
struct SettingsView {
    settings: Settings,
    /// The workspace in use (detected when the setting is empty)
    root: Option<String>,
    root_valid: bool,
    platform: &'static str,
}

#[tauri::command(async)]
fn get_settings(app: State<App>) -> SettingsView {
    let s = app.settings();
    let root = s.root();
    SettingsView { root_valid: root.as_deref().is_some_and(settings::is_root), root: root.map(|r| r.to_string_lossy().into_owned()), settings: s, platform: std::env::consts::OS }
}

#[tauri::command(async)]
fn save_settings(app: State<App>, settings: Settings) -> Res<SettingsView> {
    settings.save(&app.settings_path)?;
    *app.settings.lock().unwrap() = settings;
    Ok(get_settings(app))
}

#[tauri::command(async)]
fn setup_checks(app: State<App>) -> Vec<setup::Check> {
    setup::checks(&app.settings())
}

#[tauri::command(async)]
fn binaries(app: State<App>) -> Res<Vec<setup::Binary>> {
    Ok(setup::binaries(&app.root()?))
}

#[tauri::command(async)]
fn list_configs(app: State<App>) -> Res<Vec<configs::ConfigEntry>> {
    Ok(configs::list(&app.root()?))
}

#[tauri::command(async)]
fn read_config(app: State<App>, path: String) -> Res<configs::ConfigFile> {
    configs::read(&settings::resolve(&app.root()?, &path))
}

#[tauri::command(async)]
fn write_config(app: State<App>, path: String, value: Value) -> Res<configs::ConfigFile> {
    configs::write_value(&settings::resolve(&app.root()?, &path), &value)
}

#[tauri::command(async)]
fn write_config_text(app: State<App>, path: String, text: String) -> Res<configs::ConfigFile> {
    configs::write_text(&settings::resolve(&app.root()?, &path), &text)
}

/// `value` written over `base` (TOML text), without saving: the editor's form-to-text switch
#[tauri::command(async)]
fn render_config(base: String, value: Value) -> Res<String> {
    configs::render_value(&base, &value)
}

#[tauri::command(async)]
fn parse_config_text(text: String) -> configs::ConfigFile {
    configs::parse(text)
}

#[tauri::command(async)]
fn create_config(app: State<App>, name: String, from: Option<String>) -> Res<String> {
    let root = app.root()?;
    let from = from.map(|f| settings::resolve(&root, &f));
    configs::create(&root, &name, from.as_deref())
}

#[tauri::command(async)]
fn rename_config(app: State<App>, path: String, name: String) -> Res<String> {
    let root = app.root()?;
    configs::rename(&root, &settings::resolve(&root, &path), &name)
}

#[tauri::command(async)]
fn list_runs(app: State<App>) -> Res<Vec<runs::RunSummary>> {
    let root = app.root()?;
    let launched = app.launched.lock().unwrap().clone();
    Ok(runs::discover(&root).iter().map(|d| runs::summary(&root, d, &launched)).collect())
}

#[tauri::command(async)]
fn run_summary(app: State<App>, dir: String) -> Res<runs::RunSummary> {
    let root = app.root()?;
    let launched = app.launched.lock().unwrap().clone();
    Ok(runs::summary(&root, &settings::resolve(&root, &dir), &launched))
}

#[tauri::command(async)]
fn run_history(app: State<App>, dir: String, offset: u64) -> Res<runs::Chunk<Vec<Value>>> {
    runs::history(&app.run_dir(&dir)?, offset)
}

#[tauri::command(async)]
fn run_log(app: State<App>, dir: String, offset: Option<u64>) -> Res<runs::Chunk<String>> {
    runs::log(&app.run_dir(&dir)?, offset)
}

#[tauri::command(async)]
fn run_config(app: State<App>, dir: String) -> Res<configs::ConfigFile> {
    configs::read(&app.run_dir(&dir)?.join("train_config.toml"))
}

#[tauri::command(async)]
fn start_training(app: State<App>, config: String) -> Res<String> {
    let s = app.settings();
    let dir = runs::start(&s, &config, &mut app.launched.lock().unwrap())?;
    Ok(settings::relative(&s.require_root()?, &dir))
}

#[tauri::command(async)]
fn stop_training(app: State<App>, dir: String) -> Res<()> {
    runs::request_stop(&app.run_dir(&dir)?)
}

#[tauri::command(async)]
fn cancel_stop(app: State<App>, dir: String) -> Res<()> {
    runs::cancel_stop(&app.run_dir(&dir)?)
}

#[tauri::command(async)]
fn save_now(app: State<App>, dir: String) -> Res<()> {
    runs::request_save(&app.run_dir(&dir)?)
}

#[tauri::command(async)]
fn kill_training(app: State<App>, dir: String) -> Res<()> {
    let launched = app.launched.lock().unwrap().clone();
    runs::kill(&app.root()?, &app.run_dir(&dir)?, &launched)
}

#[tauri::command(async)]
fn delete_run(app: State<App>, dir: String) -> Res<()> {
    runs::delete(&app.root()?, &app.run_dir(&dir)?, &mut app.launched.lock().unwrap())
}

#[tauri::command(async)]
fn list_evals(app: State<App>) -> Res<Vec<setup::EvalReport>> {
    Ok(setup::evals(&app.root()?))
}

#[tauri::command(async)]
fn start_app(app: State<App>, name: String, args: Vec<String>, title: String) -> Res<u64> {
    jobs::start_app(&app.jobs, &app.settings(), &name, args, title)
}

#[tauri::command(async)]
fn start_build(app: State<App>, apps: Vec<String>) -> Res<u64> {
    jobs::start_build(&app.jobs, &app.settings(), &apps)
}

#[tauri::command(async)]
fn start_install(app: State<App>, tool: String) -> Res<u64> {
    jobs::start_install(&app.jobs, &app.settings(), &tool)
}

#[tauri::command(async)]
fn poll_jobs(app: State<App>, cursors: HashMap<u64, u64>) -> Vec<jobs::JobView> {
    app.jobs.poll(&cursors)
}

#[tauri::command(async)]
fn kill_job(app: State<App>, id: u64) -> Res<()> {
    app.jobs.kill(id)
}

#[tauri::command(async)]
fn remove_job(app: State<App>, id: u64) {
    app.jobs.remove(id)
}

#[tauri::command(async)]
fn workspace_status() -> Option<workspace::Status> {
    settings::default_workspace().map(|d| workspace::status(d))
}

/// Installs or updates the app's own copy of the rlf files, and uses it
#[tauri::command(async)]
fn workspace_install(app: State<App>) -> Res<workspace::UpdateReport> {
    let dir = settings::default_workspace().ok_or("no app data folder")?.clone();
    let report = workspace::install(&dir)?;
    let mut s = app.settings();
    if s.root().is_none_or(|r| !settings::is_root(&r)) {
        s.root = String::new();
        s.save(&app.settings_path)?;
        *app.settings.lock().unwrap() = s;
    }
    Ok(report)
}

/// Copies collision meshes (a folder with soccar/, hoops/, dropshot/) into the workspace
#[tauri::command(async)]
fn import_meshes(app: State<App>, from: String) -> Res<usize> {
    setup::import_meshes(&app.root()?, std::path::Path::new(&from))
}

#[tauri::command(async)]
fn fs_list(app: State<App>, path: String) -> Res<Vec<files::Entry>> {
    files::list(&app.root()?, &path)
}

#[tauri::command(async)]
fn fs_read(app: State<App>, path: String) -> Res<files::FileText> {
    files::read(&app.root()?, &path)
}

#[tauri::command(async)]
fn fs_write(app: State<App>, path: String, text: String, expected: Option<f64>, force: bool) -> Res<Option<f64>> {
    files::write(&app.root()?, &path, &text, expected, force)
}

#[tauri::command(async)]
fn fs_create(app: State<App>, path: String, dir: bool) -> Res<()> {
    files::create(&app.root()?, &path, dir)
}

#[tauri::command(async)]
fn fs_rename(app: State<App>, from: String, to: String) -> Res<()> {
    files::rename(&app.root()?, &from, &to)
}

#[tauri::command(async)]
fn fs_delete(app: State<App>, path: String) -> Res<()> {
    files::delete(&app.root()?, &path)
}

#[tauri::command(async)]
fn fs_search(app: State<App>, query: String, case: bool) -> Res<Vec<files::Match>> {
    Ok(files::search(&app.root()?, &query, case, 500))
}

/// Shows a file or folder in the system file manager
#[tauri::command(async)]
fn reveal(app: State<App>, path: String) -> Res<()> {
    let path = settings::resolve(&app.root()?, &path);
    if !path.exists() {
        return Err(format!("{} does not exist", path.display()));
    }
    let mut cmd = if cfg!(windows) {
        let mut c = settings::command("explorer");
        c.arg(if path.is_dir() { path.as_os_str().to_owned() } else { format!("/select,{}", path.display()).into() });
        c
    } else if cfg!(target_os = "macos") {
        let mut c = settings::command("open");
        if !path.is_dir() {
            c.arg("-R");
        }
        c.arg(&path);
        c
    } else {
        let mut c = settings::command("xdg-open");
        c.arg(if path.is_dir() { path.clone() } else { path.parent().map(PathBuf::from).unwrap_or(path.clone()) });
        c
    };
    cmd.spawn().map(|_| ()).map_err(|e| e.to_string())
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(tauri_plugin_process::init())
        .setup(|app| {
            let dir = app.path().app_config_dir().unwrap_or_else(|_| PathBuf::from("."));
            let settings_path = dir.join("settings.json");
            let settings = Settings::load(&settings_path);
            // The app's own copy of the rlf files lives in the app data folder (%APPDATA%\rlf).
            // First start without any workspace: put it there.
            if let Ok(data) = app.path().data_dir() {
                let ws = data.join("rlf");
                settings::set_default_workspace(ws.clone());
                if settings.root().is_none() && !ws.exists() {
                    if let Err(e) = workspace::install(&ws) {
                        eprintln!("could not install the rlf files into {}: {e}", ws.display());
                    }
                }
            }
            app.manage(App { settings: Mutex::new(settings), settings_path, jobs: jobs::Jobs::default(), launched: Mutex::new(HashMap::new()) });
            Ok(())
        })
        .on_window_event(|window, event| {
            // Play, eval, bench and builds end with the GUI. Training gets a STOP: it saves after
            // its current iteration and exits. (An update closes the app without this event, so
            // training keeps running through one.)
            if let tauri::WindowEvent::Destroyed = event {
                let app = window.state::<App>();
                app.jobs.kill_all();
                if let Ok(root) = app.root() {
                    runs::stop_all(&root, &app.launched.lock().unwrap());
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_settings,
            save_settings,
            setup_checks,
            binaries,
            list_configs,
            read_config,
            write_config,
            write_config_text,
            parse_config_text,
            render_config,
            create_config,
            rename_config,
            list_runs,
            run_summary,
            run_history,
            run_log,
            run_config,
            start_training,
            stop_training,
            cancel_stop,
            save_now,
            kill_training,
            delete_run,
            list_evals,
            start_app,
            start_build,
            start_install,
            poll_jobs,
            kill_job,
            remove_job,
            reveal,
            workspace_status,
            workspace_install,
            import_meshes,
            fs_list,
            fs_read,
            fs_write,
            fs_create,
            fs_rename,
            fs_delete,
            fs_search,
        ])
        .run(tauri::generate_context!())
        .expect("error while running the rlf GUI");
}
