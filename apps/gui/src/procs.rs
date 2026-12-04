//! Processes by id: training runs outlive the GUI, so they are found again by the process id in
//! their history instead of a child handle.

use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};

/// Calls `f` with the process `pid` if it exists and its executable name starts with `name`
/// (guards against a reused id now belonging to something else)
fn with_process<T>(pid: u32, name: &str, f: impl FnOnce(&sysinfo::Process) -> T) -> Option<T> {
    let mut sys = System::new().ok()?;
    let pid = Pid::from_u32(pid);
    sys.refresh_processes_specifics(ProcessesToUpdate::Some(&[pid]), true, ProcessRefreshKind::nothing());
    sys.process(pid).filter(|p| p.name().to_string_lossy().to_ascii_lowercase().starts_with(name)).map(f)
}

pub fn alive(pid: u32, name: &str) -> bool {
    with_process(pid, name, |_| ()).is_some()
}

/// Ends the process; false if there was none or it could not be ended
pub fn kill(pid: u32, name: &str) -> bool {
    with_process(pid, name, sysinfo::Process::kill).unwrap_or(false)
}
