use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use common::Process;
mod os;

/// The process argument each `pm::os` backend expects: Windows backends take a
/// [`Process`] (handle or pid) and resolve it themselves, the Unix backends
/// take the numeric pid directly.
#[cfg(target_os = "windows")]
type OsProc = Process;
#[cfg(not(target_os = "windows"))]
type OsProc = i32;

#[cfg(target_os = "windows")]
fn os_proc(process: Process) -> OsProc { process }
#[cfg(not(target_os = "windows"))]
fn os_proc(process: Process) -> OsProc { process.get() }

#[cfg(target_os = "windows")]
fn os_proc_opt(process: Option<Process>) -> Option<OsProc> { process }
#[cfg(not(target_os = "windows"))]
fn os_proc_opt(process: Option<Process>) -> Option<OsProc> { process.map(|p| p.get()) }

#[derive(Debug, Clone, Default, PartialEq, Eq)]
// #[display()]
pub struct ProcInfo {
  pub proc: Process,
  pub name: String,
  pub id: i32,
  pub path: Option<String>,
  pub wine: bool,
  pub root: bool,
  // pub icon: Option<Vec<u8>>,
}

impl std::fmt::Display for ProcInfo {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    let path = self.path.clone().unwrap_or("-".to_string());
    let winestr = if self.wine { "wine" } else { "native" };
    let root = if self.root { "root" } else { "user" };

    write!(f, "{} - {:#X} - {} - {} - {}", self.name, self.id, path, winestr, root)
  }
}

impl ProcInfo {
  pub fn from(proc: Process) -> Result<Self, Box<dyn std::error::Error>> { os::proc(os_proc(proc)) }

  pub fn procs() -> Result<Vec<ProcInfo>, Box<dyn std::error::Error>> { os::procs() }

  pub fn by_name(name: impl AsRef<str>) -> Result<Vec<ProcInfo>, Box<dyn std::error::Error>> {
    let lower = name.as_ref().to_lowercase();
    Ok(Self::procs()?.into_iter().filter(|p| p.name.to_lowercase() == lower).collect())
  }

  pub fn is_running(&self) -> bool { os::is_running_proc(self.id, self.wine) }
}

/// Everything needed to start a fresh copy of a process, shaped as a command
/// the host can run: the program, the name it had, its arguments, its
/// environment and its working directory.
///
/// This is a reconstruction, not a record of the original `execve`.  `argv[0]`
/// is frequently rewritten (a window title, a multi-call name) and a Wine
/// target's command line is a Windows command line, so the program is the
/// resolved host image and the original argument vector is preserved on top of
/// it.  Muramasa captures this while the target is still alive, immediately
/// before it ends it; [`LaunchSpec::validate`] is the preflight that keeps a
/// target alive when the recipe cannot be run.
#[derive(Debug, Clone, Default)]
pub struct LaunchSpec {
  /// The host program to run: `/proc/<pid>/exe` for a native target, the Wine
  /// loader beside the preloader for a Wine target.
  pub exe: String,
  /// The original `argv[0]`, reapplied with `CommandExt::arg0` for native
  /// targets so a rewritten name survives the relaunch.  `None` lets the
  /// program supply its own name, which is what a Wine loader needs.
  pub arg0: Option<String>,
  /// Native: `argv[1..]`.  Wine: the whole captured Windows command line,
  /// including the program, with a leading loader dropped when the original
  /// argument vector named it explicitly.
  pub args: Vec<String>,
  /// The environment, from `/proc/<pid>/environ`, without Wine's per-launch
  /// handoff variables, whose values are only valid in the process they were
  /// captured from.
  pub env: Vec<(String, String)>,
  /// The working directory, from `/proc/<pid>/cwd`, without a ` (deleted)`
  /// suffix, which is what `/proc` reports for a directory that is gone.
  pub cwd: Option<String>,
  /// Whether the captured target ran under Wine.
  pub wine: bool,
}

impl LaunchSpec {
  /// Capture the launch spec of a running process.
  pub fn capture(pid: i32) -> Result<Self, Box<dyn std::error::Error>> { os::launch_spec(pid) }

  /// The program as the user knows it: for a Wine target, the captured Windows
  /// program (the loader is a host-side detail), otherwise the image the
  /// process runs.
  pub fn program_name(&self) -> &str {
    let program = if self.wine { self.args.first().map(String::as_str).unwrap_or(&self.exe) } else { &self.exe };
    program.rsplit(|c| c == '/' || c == '\\').next().unwrap_or(program)
  }

  /// Check that this spec can actually be run, without starting anything.
  ///
  /// A restart ends the target before it launches the copy, so the caller must
  /// ask this first and leave the target alone when it fails.
  pub fn validate(&self) -> Result<(), Box<dyn std::error::Error>> {
    if self.wine && self.args.is_empty() {
      return Err("the Wine target has no command line to relaunch".into());
    }
    resolve_program(&self.exe, &self.env)?;
    if let Some(cwd) = &self.cwd {
      if !Path::new(cwd).is_dir() {
        return Err(format!(
          "the working directory is gone: {cwd} (the program deleted it when it exited, so a self-extracting launcher cannot be started again)"
        )
        .into());
      }
    }
    Ok(())
  }

  /// Start a fresh instance from this spec.
  ///
  /// The child is detached: its own process group and its own stdout/stderr
  /// pipes, which a drain thread logs under `[pm]`, so a Ctrl-C aimed at
  /// Muramasa's terminal does not reach the relaunched target and a chatty
  /// target does not inherit (or block on) the host's stdio.  The environment is
  /// replaced wholesale when one was captured -- a relaunched target needs the
  /// same `WINEPREFIX`, `LD_LIBRARY_PATH` and friends it had, and merging the
  /// host's own would be a different process.
  ///
  /// The returned [`Launched`] is the one owner of the child's wait, so a target
  /// that dies before the caller attaches leaves neither a zombie nor a silent
  /// failure -- and, unlike a plain child wait, it never consumes the ptrace
  /// stops the debugger needs to attach.
  pub fn spawn(&self) -> Result<Launched, Box<dyn std::error::Error>> {
    self.validate()?;
    let program = resolve_program(&self.exe, &self.env)?;
    let mut cmd = std::process::Command::new(&program);
    #[cfg(unix)]
    {
      use std::os::unix::process::CommandExt;
      if let Some(arg0) = &self.arg0 {
        cmd.arg0(arg0);
      }
    }
    cmd.args(&self.args);
    if let Some(cwd) = &self.cwd {
      cmd.current_dir(cwd);
    }
    if !self.env.is_empty() {
      cmd.env_clear();
      for (k, v) in &self.env {
        cmd.env(k, v);
      }
    }
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(unix)]
    {
      use std::os::unix::process::CommandExt;
      cmd.process_group(0);
      // The drained pipes end with this process.  A target that ignores SIGPIPE
      // is one that keeps running when Muramasa closes its end instead of dying
      // of a write to a closed stdout after the host is gone.
      unsafe {
        cmd.pre_exec(|| {
          libc::signal(libc::SIGPIPE, libc::SIG_IGN);
          Ok(())
        });
      }
    }
    let mut child = cmd.spawn()?;
    let pid = child.id() as i32;
    if let Some(out) = child.stdout.take() {
      drain_output(pid, "stdout", out);
    }
    if let Some(err) = child.stderr.take() {
      drain_output(pid, "stderr", err);
    }
    let exit = Arc::new((Mutex::new(None), Condvar::new()));
    let started = std::time::Instant::now();
    let shared = exit.clone();
    let watcher = std::thread::Builder::new().name(format!("pm-wait-{pid}")).spawn(move || watch_process(Some(child), pid, started, shared));
    if let Err(e) = watcher {
      eprintln!("[pm] relaunched pid={pid}: could not start the watcher thread: {e}");
    }
    Ok(Launched { pid, exit })
  }

  /// Follow a Wine cross-architecture handoff to the program it starts.
  ///
  /// A loader of the wrong bitness (or a captured launcher command line) can
  /// make Wine relaunch through its builtin `start.exe /exec` stub: that stub
  /// stays alive while the real program runs in another process.  Attaching to
  /// the stub means attaching to a process with no game module, so this waits
  /// for the program named by the spec and returns a handle for it.  Without a
  /// handoff the original handle is returned unchanged.
  pub fn follow_handoff(&self, launched: &Launched, timeout: Duration) -> Result<Option<Launched>, Box<dyn std::error::Error>> {
    #[cfg(target_os = "linux")]
    {
      let expected = handoff_expected_name(self);
      let shim_pid = launched.pid();
      let started = os::start_time(shim_pid);
      let deadline = Instant::now() + timeout;
      let mut saw_handoff = false;
      loop {
        let proc = Process::Unix(shim_pid);
        let info = ProcInfo::from(proc).ok();
        let args = os::cmdline(shim_pid).unwrap_or_default();
        let main = ModuleInfo::main_module(proc).ok();
        if let Some(ref module) = main {
          if module_matches_name(module, &expected) {
            return Ok(None);
          }
        }
        saw_handoff |= is_handoff_shim(info.as_ref(), &args, main.as_ref());
        if saw_handoff {
          let candidates = ProcInfo::procs()?;
          let target = handoff_target(&candidates, &expected, shim_pid, started, |pid| os::start_time(pid));
          if let Some(pid) = target {
            let ready = ModuleInfo::main_module(Process::Unix(pid))
              .ok()
              .is_some_and(|module| module_matches_name(&module, &expected));
            if ready {
              eprintln!("[pm] Wine handoff: start.exe pid={shim_pid} started {expected} as pid={pid}");
              return Ok(Some(Launched::watch(pid)?));
            }
          }
        }
        if Instant::now() >= deadline {
          if saw_handoff {
            eprintln!("[pm] Wine handoff: pid={shim_pid} did not start {expected} within {} ms", timeout.as_millis());
          }
          return Ok(None);
        }
        std::thread::sleep(Duration::from_millis(50));
      }
    }
    #[cfg(not(target_os = "linux"))]
    {
      let _ = (launched, timeout);
      Ok(None)
    }
  }
}

#[cfg(target_os = "linux")]
fn handoff_expected_name(spec: &LaunchSpec) -> String {
  spec
    .args
    .iter()
    .map(|arg| arg.rsplit(['/', '\\']).next().unwrap_or(arg))
    .find(|name| name.to_ascii_lowercase().ends_with(".exe"))
    .map(str::to_string)
    .or_else(|| wine_program_name(&spec.args).filter(|name| !name.starts_with(['-', '/', '\\'])))
    .unwrap_or_else(|| spec.program_name().to_string())
}

/// Wine rewrites its name and cmdline only after the loader has come up, so a
/// just-spawned shim can still look like the loader or have no `.exe` mapped at
/// all.  The mapped `start.exe` module is the reliable late signal.
#[cfg(target_os = "linux")]
fn is_handoff_shim(info: Option<&ProcInfo>, args: &[String], main: Option<&ModuleInfo>) -> bool {
  main.is_some_and(|module| module.name.eq_ignore_ascii_case("start.exe"))
    || info.is_some_and(|info| {
      info.wine
        && info.name.eq_ignore_ascii_case("start.exe")
        && args.first().is_some_and(|first| first.rsplit(['/', '\\']).next().unwrap_or(first).eq_ignore_ascii_case("start.exe"))
        && args.iter().any(|arg| arg.eq_ignore_ascii_case("/exec"))
    })
}

#[cfg(target_os = "linux")]
fn handoff_target(
  candidates: &[ProcInfo],
  expected: &str,
  shim_pid: i32,
  shim_start: Option<u64>,
  start: impl Fn(i32) -> Option<u64>,
) -> Option<i32> {
  candidates
    .iter()
    .find(|p| {
      p.id != shim_pid
        && p.wine
        && p.name.eq_ignore_ascii_case(expected)
        && shim_start.map_or(true, |at| start(p.id).map_or(true, |born| born > at))
    })
    .map(|p| p.id)
}

/// How a relaunched process ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExitReport {
  /// It exited normally, with this status.
  Code(i32),
  /// It was terminated by this signal.
  Signal(i32),
  /// Somebody else collected its status, so this watcher no longer knows it.
  /// The debugger is the expected case: it owns a target it attached to.
  ReapedElsewhere,
}

impl std::fmt::Display for ExitReport {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      ExitReport::Code(code) => write!(f, "exit status: {code}"),
      ExitReport::Signal(sig) => write!(f, "terminated by signal {sig}"),
      ExitReport::ReapedElsewhere => f.write_str("its exit status was collected by the debugger"),
    }
  }
}

/// A process started by [`LaunchSpec::spawn`], and the one owner of its wait.
///
/// The handle answers "is it still running?" and "how did it end?" without
/// racing the debugger for the wait status.  A caller that relaunches a target
/// and then attaches to it needs exactly that: the attach can fail because the
/// fresh process died on its first frame, and the reason is the exit status.
#[derive(Debug, Clone)]
pub struct Launched {
  pid: i32,
  exit: Arc<(Mutex<Option<ExitReport>>, Condvar)>,
}

impl Launched {
  pub fn pid(&self) -> i32 { self.pid }

  /// How the process ended, or `None` while it is still running.
  pub fn exit_report(&self) -> Option<ExitReport> { self.exit.0.lock().unwrap_or_else(|e| e.into_inner()).clone() }

  /// Wait up to `timeout` for the process to end.
  pub fn wait(&self, timeout: Duration) -> Option<ExitReport> {
    let (lock, wake) = &*self.exit;
    let slot = lock.lock().unwrap_or_else(|e| e.into_inner());
    let (slot, _) = wake.wait_timeout_while(slot, timeout, |report| report.is_none()).unwrap_or_else(|e| e.into_inner());
    slot.clone()
  }

  /// Take ownership of the wait for a process this host did not spawn.
  ///
  /// A Wine handoff moves the program into another process; that process
  /// becomes the target, so it needs the same non-stealing watcher a direct
  /// spawn gets.
  pub fn watch(pid: i32) -> Result<Self, Box<dyn std::error::Error>> {
    if !is_running(Process::Unix(pid)) {
      return Err(format!("the handoff target pid={pid} is not running").into());
    }
    let exit = Arc::new((Mutex::new(None), Condvar::new()));
    let shared = exit.clone();
    let started = Instant::now();
    let watcher = std::thread::Builder::new().name(format!("pm-wait-{pid}")).spawn(move || watch_process(None, pid, started, shared));
    if let Err(e) = watcher {
      eprintln!("[pm] relaunched pid={pid}: could not start the watcher thread: {e}");
    }
    Ok(Launched { pid, exit })
  }
}

/// Record how a watched process ended and wake anyone waiting for the answer.
fn publish_exit(shared: &Arc<(Mutex<Option<ExitReport>>, Condvar)>, pid: i32, started: std::time::Instant, report: ExitReport) {
  eprintln!("[pm] relaunched pid={pid} ended after {:.2}s ({report})", started.elapsed().as_secs_f64());
  let (lock, wake) = &**shared;
  *lock.lock().unwrap_or_else(|e| e.into_inner()) = Some(report);
  wake.notify_all();
}

/// Watch a started process without stealing the debugger's wait events.
///
/// Linux watches a `pidfd`: it becomes readable only when the process *exits*,
/// never for a ptrace stop, so it cannot turn an attach stop into "the target
/// ended".  The exit status is then read without reaping it, and only an
/// untraced process is reaped here -- a traced one belongs to its tracer, which
/// must see the exit event itself.
#[cfg(target_os = "linux")]
fn watch_process(mut child: Option<std::process::Child>, pid: i32, started: std::time::Instant, shared: Arc<(Mutex<Option<ExitReport>>, Condvar)>) {
  use rustix::event::{PollFd, PollFlags, poll};
  use rustix::fd::AsFd;
  use rustix::process::{Pid, PidfdFlags, WaitId, WaitIdOptions, pidfd_open, waitid};

  let Some(pid_raw) = Pid::from_raw(pid) else {
    return watch_without_pidfd(child, pid, started, shared);
  };
  let Ok(pidfd) = pidfd_open(pid_raw, PidfdFlags::empty()) else {
    eprintln!("[pm] relaunched pid={pid}: pidfd_open failed, falling back to a plain wait");
    return watch_without_pidfd(child, pid, started, shared);
  };
  let mut fds = [PollFd::new(&pidfd, PollFlags::IN)];
  loop {
    match poll(&mut fds, None) {
      Ok(_) => break,
      Err(rustix::io::Errno::INTR) => continue,
      Err(e) => {
        eprintln!("[pm] relaunched pid={pid}: watching it failed: {e}");
        return;
      }
    }
  }

  let report = match waitid(WaitId::PidFd(pidfd.as_fd()), WaitIdOptions::EXITED | WaitIdOptions::NOWAIT) {
    Ok(Some(status)) => {
      if let Some(code) = status.exit_status() {
        ExitReport::Code(code)
      } else if let Some(sig) = status.terminating_signal() {
        ExitReport::Signal(sig)
      } else {
        ExitReport::ReapedElsewhere
      }
    }
    Ok(None) => ExitReport::ReapedElsewhere,
    Err(rustix::io::Errno::CHILD) => ExitReport::ReapedElsewhere,
    Err(e) => {
      eprintln!("[pm] relaunched pid={pid}: reading its exit status failed: {e}");
      return;
    }
  };

  if let Some(ref mut child) = child {
    if !is_traced(pid) {
      let _ = child.try_wait();
    }
  }
  publish_exit(&shared, pid, started, report);
}

/// Whether a process is currently under a tracer.
///
/// A process that has already been reaped has no status file, and that is not
/// traced: the ordinary `try_wait` below turns the resulting `ECHILD` into the
/// answer "somebody else collected it".
#[cfg(target_os = "linux")]
fn is_traced(pid: i32) -> bool {
  std::fs::read_to_string(format!("/proc/{pid}/status"))
    .ok()
    .and_then(|status| {
      status
        .lines()
        .find_map(|line| line.strip_prefix("TracerPid:").and_then(|v| v.trim().parse::<i32>().ok()))
    })
    .is_some_and(|tracer| tracer != 0)
}

fn watch_without_pidfd(child: Option<std::process::Child>, pid: i32, started: std::time::Instant, shared: Arc<(Mutex<Option<ExitReport>>, Condvar)>) {
  match child {
    Some(child) => watch_child(child, pid, started, shared),
    None => {
      #[cfg(target_os = "linux")]
      watch_poll(pid, started, shared);
      #[cfg(not(target_os = "linux"))]
      publish_exit(&shared, pid, started, ExitReport::ReapedElsewhere);
    }
  }
}

/// The plain platform wait: no ptrace-stop conflict exists off Linux, because
/// the debugger attaches through Mach/Windows APIs rather than a child wait.
#[cfg(not(target_os = "linux"))]
fn watch_process(child: Option<std::process::Child>, pid: i32, started: std::time::Instant, shared: Arc<(Mutex<Option<ExitReport>>, Condvar)>) {
  watch_without_pidfd(child, pid, started, shared);
}

/// A process this host did not spawn has no wait status to collect; polling its
/// liveness is enough to answer "did the handoff target end?".
#[cfg(target_os = "linux")]
fn watch_poll(pid: i32, started: std::time::Instant, shared: Arc<(Mutex<Option<ExitReport>>, Condvar)>) {
  while is_running(Process::Unix(pid)) {
    std::thread::sleep(Duration::from_millis(100));
  }
  publish_exit(&shared, pid, started, ExitReport::ReapedElsewhere);
}

fn watch_child(mut child: std::process::Child, pid: i32, started: std::time::Instant, shared: Arc<(Mutex<Option<ExitReport>>, Condvar)>) {
  let report = match child.wait() {
    Ok(status) => report_of_status(status),
    Err(e) if was_already_reaped(&e) => ExitReport::ReapedElsewhere,
    Err(e) => {
      eprintln!("[pm] relaunched pid={pid}: waiting for it failed: {e}");
      return;
    }
  };
  publish_exit(&shared, pid, started, report);
}

#[cfg(unix)]
fn report_of_status(status: std::process::ExitStatus) -> ExitReport {
  use std::os::unix::process::ExitStatusExt;
  match (status.code(), status.signal()) {
    (Some(code), _) => ExitReport::Code(code),
    (None, Some(sig)) => ExitReport::Signal(sig),
    _ => ExitReport::ReapedElsewhere,
  }
}

#[cfg(not(unix))]
fn report_of_status(status: std::process::ExitStatus) -> ExitReport {
  status.code().map(ExitReport::Code).unwrap_or(ExitReport::ReapedElsewhere)
}

/// Forward a child's output into the log.
///
/// The read end must always be drained: a target that writes to a full pipe
/// blocks, so logging is budgeted but reading never stops.
fn drain_output(pid: i32, label: &'static str, stream: impl std::io::Read + Send + 'static) {
  let spawned = std::thread::Builder::new().name(format!("pm-{label}-{pid}")).spawn(move || drain_lines(pid, label, stream));
  if let Err(e) = spawned {
    eprintln!("[pm] pid={pid}: could not start the {label} drain thread: {e}");
  }
}

fn drain_lines(pid: i32, label: &'static str, mut stream: impl std::io::Read) {
  const LOG_BUDGET: usize = 64 * 1024;
  const MAX_LINE: usize = 1024;
  let mut chunk = [0u8; 4096];
  let mut line: Vec<u8> = Vec::new();
  let mut logged = 0usize;
  loop {
    match stream.read(&mut chunk) {
      Ok(0) => break,
      Ok(n) => {
        for &byte in &chunk[..n] {
          if byte == b'\n' {
            log_line(pid, label, &line, &mut logged);
            line.clear();
          } else if line.len() < MAX_LINE {
            line.push(byte);
          }
        }
      }
      Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
      Err(_) => break,
    }
  }
  log_line(pid, label, &line, &mut logged);
  if logged >= LOG_BUDGET {
    eprintln!("[pm] pid={pid} {label}: output budget reached; the rest is drained but not logged");
  }
}

fn log_line(pid: i32, label: &str, line: &[u8], logged: &mut usize) {
  const LOG_BUDGET: usize = 64 * 1024;
  if line.is_empty() || *logged >= LOG_BUDGET {
    return;
  }
  let text = String::from_utf8_lossy(line);
  eprintln!("[pm] pid={pid} {label}: {text}");
  *logged += text.len() + 1;
}

/// Whether the wait failed because somebody else collected the target first.
///
/// The debugger is a second waiter on a target it owns: when it terminates the
/// target, it reaps and reports the exit status, and this reaper must not turn
/// that ordinary hand-off into an error line.
#[cfg(unix)]
fn was_already_reaped(e: &std::io::Error) -> bool {
  e.raw_os_error() == Some(rustix::io::Errno::CHILD.raw_os_error())
}

#[cfg(not(unix))]
fn was_already_reaped(_e: &std::io::Error) -> bool { false }

/// Wine's parent-to-child handoff variables.
///
/// They describe the process they were captured from, not a fresh launch:
/// `WINESERVERSOCKET` is a descriptor number in that process's fd table, and the
/// other two record a loader and preloader mapping that only existed there.
/// Replaying them makes a new loader read an unrelated descriptor and abort with
/// `Bad server socket` before the program starts, so a relaunch drops them.
const WINE_HANDOFF_VARS: &[&str] = &["WINESERVERSOCKET", "WINELOADERNOEXEC", "WINEPRELOADRESERVE"];

/// Whether `name` belongs to Wine's per-launch handoff variables.
pub(crate) fn is_wine_handoff_var(name: &str) -> bool { WINE_HANDOFF_VARS.contains(&name) }

/// Variables that name a *host-side session* resource: a display, a bus, an
/// audio server, a driver path, an X authority file.
///
/// Their captured values describe the namespace the target ran in -- under
/// Proton that is a pressure-vessel container whose `/run/user/...` and
/// `/usr/lib/pressure-vessel/...` paths do not exist on the host.  A relaunch
/// starts the loader on the host, so those values would point at nothing: they
/// are replaced with the host's own, and dropped when the host has none.
const HOST_OWNED_VARS: &[&str] = &[
  "DISPLAY",
  "WAYLAND_DISPLAY",
  "XDG_RUNTIME_DIR",
  "DBUS_SESSION_BUS_ADDRESS",
  "PULSE_SERVER",
  "PULSE_COOKIE",
  "XAUTHORITY",
  "GAMESCOPE_WAYLAND_DISPLAY",
  "GAMESCOPE_WAYLAND_SOCKET",
  "VK_DRIVER_FILES",
  "VK_ICD_FILENAMES",
  "LIBGL_DRIVERS_PATH",
];

/// Whether `name` names a host-side session resource (see [`HOST_OWNED_VARS`]).
pub(crate) fn is_host_owned_var(name: &str) -> bool { HOST_OWNED_VARS.contains(&name) }

/// The captured environment as a fresh host-side launch needs it.
///
/// Wine's per-launch handoff variables are dropped, and host-owned session
/// variables take the host's value (or go away when the host has none), because
/// the captured values describe the container the target used to live in.
pub(crate) fn relaunch_environment(captured: Vec<(String, String)>, host: &[(String, String)]) -> Vec<(String, String)> {
  let mut changed: Vec<String> = Vec::new();
  let env = captured
    .into_iter()
    .filter_map(|(name, value)| {
      if is_wine_handoff_var(&name) {
        changed.push(format!("{name} (dropped)"));
        return None;
      }
      if !is_host_owned_var(&name) {
        return Some((name, value));
      }
      match host.iter().find(|(host_name, _)| *host_name == name) {
        Some((_, host_value)) => {
          changed.push(format!("{name}={host_value}"));
          Some((name, host_value.clone()))
        }
        None => {
          changed.push(format!("{name} (dropped)"));
          None
        }
      }
    })
    .collect();
  if !changed.is_empty() {
    eprintln!("[pm] relaunch environment: {} (captured container/session values replaced or dropped)", changed.join(", "));
  }
  env
}

/// The host's own values for the session variables a relaunch may keep.
fn host_environment() -> Vec<(String, String)> { std::env::vars().filter(|(name, _)| is_host_owned_var(name)).collect() }

/// Build the host-runnable recipe from what the platform capture read.
///
/// Kept free of `/proc` and of process state so every argument-vector shape can
/// be tested directly: native with a rewritten `argv[0]`, native with no
/// arguments, Wine with a Windows command line, and Wine whose `argv[0]` is the
/// loader itself.  `loader` is the resolved Wine loader and is ignored for a
/// native target.  The environment is made fresh -- see [`WINE_HANDOFF_VARS`]
/// and [`HOST_OWNED_VARS`].
pub(crate) fn launch_recipe(
  argv: &[String],
  image: &str,
  wine: bool,
  loader: Option<String>,
  env: Vec<(String, String)>,
  cwd: Option<String>,
) -> Result<LaunchSpec, Box<dyn std::error::Error>> {
  let image = strip_deleted(image);
  let env = relaunch_environment(env, &host_environment());
  let (exe, arg0, args) = if wine {
    let loader = loader.ok_or("no Wine loader found beside the target image")?;
    if argv.is_empty() {
      return Err("the Wine target has no command line to relaunch".into());
    }
    let args = wine_program_args(argv);
    if args.is_empty() {
      return Err("the Wine target has no command line to relaunch".into());
    }
    (loader, None, args)
  } else if argv.is_empty() {
    (image, None, Vec::new())
  } else {
    (image, Some(argv[0].clone()), argv[1..].to_vec())
  };

  Ok(LaunchSpec { exe, arg0, args, env, cwd: cwd.map(|c| strip_deleted(&c)), wine })
}

/// The arguments a Wine loader needs for a captured command line.
///
/// A target started as `wine cmd /c ...` carries the loader in `argv[0]`; that
/// argument describes the host side and must go, or the loader would try to open
/// its own Unix path as a Windows program.  A Windows command line
/// (`C:\...\services.exe`) and a Unix path ending in `.exe` are real programs
/// and stay.  The test is by file name, so `winegame.exe` is kept.
pub(crate) fn wine_program_args(argv: &[String]) -> Vec<String> {
  let mut args = argv.to_vec();
  if let Some(first) = args.first() {
    let name = first.rsplit(|c| c == '/' || c == '\\').next().unwrap_or(first);
    if is_wine_loader_name(name) {
      args.remove(0);
    }
  }
  args
}

/// Whether a file name is the Wine loader itself rather than a Windows program.
///
/// A freshly spawned Wine target still reports the loader as its `comm`, so both
/// the captured command line and the process name consult this test.  The test is
/// by file name, so `winegame.exe` is a program and stays.
pub(crate) fn is_wine_loader_name(name: &str) -> bool {
  let lower = name.to_ascii_lowercase();
  lower.starts_with("wine") && !lower.ends_with(".exe")
}

/// The Windows program a Wine target is running, named from its command line.
///
/// `/proc/<pid>/comm` is the loader for as long as the process lives, so the
/// program is the first argument after the loader in the captured command line.
pub(crate) fn wine_program_name(argv: &[String]) -> Option<String> {
  let args = wine_program_args(argv);
  let first = args.first()?;
  let name = first.rsplit(|c| c == '/' || c == '\\').next().unwrap_or(first);
  (!name.is_empty()).then(|| name.to_string())
}

/// Whether a string is a Windows path rather than a host path.
pub(crate) fn looks_like_windows_path(s: &str) -> bool {
  let b = s.as_bytes();
  (b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/')) || s.starts_with("\\\\")
}

/// Drop the ` (deleted)` suffix `/proc` appends to a path whose file is gone, so
/// validation can name the real path and fail with a clear reason.
pub(crate) fn strip_deleted(path: &str) -> String { path.strip_suffix(" (deleted)").unwrap_or(path).to_string() }

#[cfg(unix)]
pub(crate) fn is_executable(path: &Path) -> bool {
  use std::os::unix::fs::PermissionsExt;
  path.metadata().map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0).unwrap_or(false)
}

#[cfg(not(unix))]
pub(crate) fn is_executable(path: &Path) -> bool { path.is_file() }

/// The `PATH` a target had, falling back to the host's when `/proc` could not
/// supply one.  Only used to turn a bare program name into a full path.
pub(crate) fn captured_path(env: &[(String, String)]) -> Option<String> {
  env.iter().find(|(k, _)| k == "PATH").map(|(_, v)| v.clone()).or_else(|| std::env::var("PATH").ok())
}

/// Every `dir/name` a `PATH` search would try, in order.
pub(crate) fn path_candidates(name: &str, path_env: Option<&str>) -> Vec<String> {
  let sep = if cfg!(windows) { ';' } else { ':' };
  path_env.unwrap_or_default().split(sep).filter(|d| !d.is_empty()).map(|d| Path::new(d).join(name).display().to_string()).collect()
}

/// Turn a spec's `exe` into the absolute program path to run, searching the
/// captured `PATH` for a bare name.  `Command::new` would search the *host's*
/// `PATH`, which is not necessarily the one the target had.
fn resolve_program(exe: &str, env: &[(String, String)]) -> Result<PathBuf, Box<dyn std::error::Error>> {
  if exe.is_empty() {
    return Err("no program to run".into());
  }
  let pathed = exe.contains('/') || (cfg!(windows) && exe.contains('\\'));
  if pathed {
    let path = PathBuf::from(exe);
    if is_executable(&path) {
      return Ok(path);
    }
    return Err(format!("the program is gone or not executable: {exe}").into());
  }
  for candidate in path_candidates(exe, captured_path(env).as_deref()) {
    let path = PathBuf::from(candidate);
    if is_executable(&path) {
      return Ok(path);
    }
  }
  Err(format!("the program was not found on PATH: {exe}").into())
}

pub fn is_privileged(process: Option<Process>) -> Result<bool, Box<dyn std::error::Error>> {
  os::can_ptrace(os_proc_opt(process))
}

/// Keep targets that a launcher reparents inside this host's process tree, so
/// a debugger whose ptrace is restricted to descendants can still attach.
/// No-op where the policy does not apply.
pub fn become_child_subreaper() -> Result<(), Box<dyn std::error::Error>> {
  #[cfg(target_os = "linux")]
  {
    os::become_child_subreaper()
  }
  #[cfg(not(target_os = "linux"))]
  {
    Ok(())
  }
}

pub fn is_running(process: Process) -> bool { os::is_running(os_proc(process)) }

/// End a process by pid/handle without attaching to it.
///
/// This exists only for post-mortem cleanup: a crashed or detached target can
/// leave a stale instance that makes the next launch exit immediately.  It is
/// NOT a debugger operation — a live target is ended through the selected
/// operation mode's own `terminate` owner.
pub fn terminate(process: Process) -> Result<(), Box<dyn std::error::Error>> { os::terminate(os_proc(process)) }

pub fn is_wine_process(process: Process) -> Result<bool, Box<dyn std::error::Error>> { os::is_wine_process(os_proc(process)) }

pub fn entry_point(process: Process) -> Result<usize, Box<dyn std::error::Error>> {
  os::entry_point(os_proc(process))
}

#[derive(Debug, Clone)]
pub struct MapSpan {
  pub start: usize,
  pub end: usize,
  pub file_off: usize,
  pub shared: bool,
  pub path: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ModuleInfo {
  pub name: String,
  pub path: Option<String>,
  pub address: usize,
  pub size: usize,
}

impl ModuleInfo {
  pub fn main_module(process: Process) -> Result<ModuleInfo, Box<dyn std::error::Error>> { os::main_module(os_proc(process)) }

  /// Wait until the process has a main module, up to `timeout`.
  ///
  /// A target Muramasa has just started is attached while its program is still
  /// being brought up: Wine reports the loader and has no `.exe` region yet, so
  /// the main module is missing and the views would anchor on the loader's ELF
  /// image.  Waiting for the module makes the attach see the same target a
  /// settled attach sees.  `expected` names the program that was started, so an
  /// intermediate launcher is not mistaken for it.  The process ending is
  /// reported immediately instead of waited out.
  pub fn wait_main_module(
    process: Process,
    expected: Option<&str>,
    timeout: Duration,
  ) -> Result<ModuleInfo, Box<dyn std::error::Error>> {
    let deadline = Instant::now() + timeout;
    loop {
      let last = match Self::main_module(process) {
        Ok(module) if expected.map_or(true, |name| module_matches_name(&module, name)) => return Ok(module),
        Ok(module) => format!("the main module is {}, not {}", module.name, expected.unwrap_or_default()),
        Err(e) => {
          if !is_running(process) {
            return Err(format!("the process ended before its main module appeared ({e})").into());
          }
          e.to_string()
        }
      };
      if Instant::now() >= deadline {
        return Err(format!("no main module after {} ms: {last}", timeout.as_millis()).into());
      }
      std::thread::sleep(Duration::from_millis(50));
    }
  }

  pub fn modules(process: Process) -> Result<Vec<ModuleInfo>, Box<dyn std::error::Error>> { os::modules(os_proc(process)) }

  pub fn module_spans_from_rows(rows: &[MapSpan]) -> Vec<ModuleInfo> { os::module_spans_from_rows(rows) }

  pub fn module_at(process: Process, address: usize) -> Result<ModuleInfo, Box<dyn std::error::Error>> {
    let all = Self::modules(process)?;
    all.into_iter().find(|m| address >= m.address && address < m.address + m.size).ok_or_else(|| format!("No module contains address {:#X}", address).into())
  }

  /// Shape a module list into the `(name, base, size)` triples used by address
  /// display / symbol resolution.
  pub fn display_triples(modules: &[ModuleInfo]) -> Vec<(String, u64, usize)> {
    modules
      .iter()
      .map(|m| (m.name.clone(), m.address as u64, m.size))
      .collect()
  }
}

#[derive(Debug, Clone, Default)]
pub struct ModuleGroups {
  pub native: Vec<ModuleInfo>,
  pub external: Vec<ModuleInfo>,
}

impl ModuleGroups {
  pub fn all(&self) -> Vec<ModuleInfo> {
    self.native.iter().chain(self.external.iter()).cloned().collect()
  }
}

pub fn main_module_dir(process: Process) -> Option<PathBuf> {
  ModuleInfo::main_module(process)
    .ok()
    .and_then(|module| module.path)
    .and_then(|path| Path::new(&path).parent().map(Path::to_path_buf))
}

pub fn is_native_module_path(path: Option<&str>, main_dir: Option<&Path>) -> bool {
  match (path, main_dir) {
    (Some(path), Some(main_dir)) => Path::new(path).parent().map_or(false, |parent| parent == main_dir || parent.starts_with(main_dir)),
    _ => false,
  }
}

pub fn sort_modules(modules: Vec<ModuleInfo>, main_dir: Option<&Path>) -> Vec<ModuleInfo> {
  group_modules(modules, main_dir).all()
}

pub fn module_groups(process: Process) -> Result<ModuleGroups, Box<dyn std::error::Error>> {
  Ok(group_modules(ModuleInfo::modules(process)?, main_module_dir(process).as_deref()))
}

fn group_modules(modules: Vec<ModuleInfo>, main_dir: Option<&Path>) -> ModuleGroups {
  let mut native = Vec::new();
  let mut external = Vec::new();
  for module in modules {
    if !is_displayable_module_path(module.path.as_deref()) {
      continue;
    }
    if is_native_module_path(module.path.as_deref(), main_dir) {
      native.push(module);
    } else {
      external.push(module);
    }
  }
  native.sort_by(|a, b| a.name.cmp(&b.name));
  external.sort_by(|a, b| a.name.cmp(&b.name));
  ModuleGroups { native, external }
}

fn is_displayable_module_path(path: Option<&str>) -> bool {
  !path.map_or(false, |path| {
    Path::new(path)
      .file_name()
      .and_then(|name| name.to_str())
      .is_some_and(|name| name.contains(".cache-"))
  })
}

/// Whether a module is the program a caller expected, comparing bare file names
/// and tolerating the `.exe` a Windows command line may omit.
fn module_matches_name(module: &ModuleInfo, expected: &str) -> bool {
  fn bare(name: &str) -> String { name.rsplit(['/', '\\']).next().unwrap_or(name).to_ascii_lowercase() }
  fn stem(name: &str) -> &str { name.strip_suffix(".exe").unwrap_or(name) }
  let want = bare(expected);
  [Some(bare(&module.name)), module.path.as_deref().map(bare)].into_iter().flatten().any(|have| have == want || stem(&have) == stem(&want))
}

#[cfg(test)]
mod tests {
  use super::*;

  fn recipe(argv: &[&str], image: &str, wine: bool, loader: Option<&str>) -> Result<LaunchSpec, Box<dyn std::error::Error>> {
    launch_recipe(&argv.iter().map(|s| s.to_string()).collect::<Vec<_>>(), image, wine, loader.map(String::from), Vec::new(), None)
  }

  #[cfg(target_os = "linux")]
  fn wine_proc(id: i32, name: &str) -> ProcInfo {
    ProcInfo { proc: Process::Unix(id), name: name.to_string(), id, path: None, wine: true, root: false }
  }

  #[cfg(target_os = "linux")]
  fn module(name: &str) -> ModuleInfo {
    ModuleInfo { name: name.to_string(), path: None, address: 0, size: 0 }
  }

  fn module_at(name: &str, path: &str) -> ModuleInfo {
    ModuleInfo { name: name.to_string(), path: Some(path.to_string()), address: 0, size: 0 }
  }

  #[test]
  fn module_groups_classify_by_the_main_module_directory() {
    let main_dir = Path::new("root/game.exe").parent();
    let groups = group_modules(
      vec![
        module_at("game.exe", "root/game.exe"),
        module_at("plugin.dll", "root/plugin.dll"),
        module_at("libc.so", "sys/libc.so"),
        module_at("bad.cache-1.so", "root/bad.cache-1.so"),
      ],
      main_dir,
    );
    assert_eq!(groups.native.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(), ["game.exe", "plugin.dll"]);
    assert_eq!(groups.external.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(), ["libc.so"]);
  }

  #[cfg(target_os = "linux")]
  #[test]
  fn a_handoff_shim_is_seen_from_its_name_or_its_mapped_module() {
    let shim = wine_proc(100, "start.exe");
    let exec = vec!["start.exe".to_string(), "/exec".to_string()];
    assert!(is_handoff_shim(Some(&shim), &exec, None));
    assert!(is_handoff_shim(Some(&shim), &["C:\\wine\\i386-windows\\start.exe".to_string(), "/EXEC".to_string()], None));
    assert!(is_handoff_shim(None, &[], Some(&module("start.exe"))));
    assert!(!is_handoff_shim(None, &[], None));
    assert!(!is_handoff_shim(None, &["/usr/lib/wine/x86_64-unix/wine64".to_string(), "X:\\game.exe".to_string()], None));
    assert!(!is_handoff_shim(None, &[], Some(&module("LibertyCity.exe"))));
    assert!(!is_handoff_shim(Some(&wine_proc(100, "LibertyCity.exe")), &exec, None));
    assert!(!is_handoff_shim(Some(&ProcInfo { wine: false, ..shim }), &exec, None));
  }

  #[cfg(target_os = "linux")]
  #[test]
  fn a_handoff_spec_names_the_program_after_wine_flags() {
    let spec = recipe(
      &["/usr/lib/wine/x86_64-unix/wine64", "-opengl", r"X:\Games\LibertyCity.exe"],
      "/usr/lib/wine/x86_64-unix/wine64-preloader",
      true,
      Some("/usr/lib/wine/x86_64-unix/wine64"),
    )
    .unwrap();
    assert_eq!(handoff_expected_name(&spec), "LibertyCity.exe");
  }

  #[cfg(target_os = "linux")]
  #[test]
  fn a_handoff_target_must_be_a_newer_process_with_the_expected_name() {
    let candidates = [
      wine_proc(100, "start.exe"),
      wine_proc(90, "LibertyCity.exe"),
      wine_proc(101, "LIBERTYCITY.EXE"),
      ProcInfo { wine: false, ..wine_proc(102, "LibertyCity.exe") },
    ];
    let start = |pid: i32| match pid { 90 => Some(10), 101 => Some(30), _ => Some(20) };
    assert_eq!(handoff_target(&candidates, "LibertyCity.exe", 100, Some(20), &start), Some(101));
    assert_eq!(handoff_target(&candidates, "LibertyCity.exe", 100, None, &start), Some(90));
    assert_eq!(handoff_target(&candidates, "Generals.exe", 100, Some(20), &start), None);
  }

  /// A game that sets its own window title in `argv[0]` is not a program the
  /// host can run; the resolved image is, and the title is kept as the name.
  #[test]
  fn a_native_target_runs_its_image_under_its_original_name() {
    let spec = recipe(&["MyGameWindowTitle", "--fullscreen"], "/usr/bin/sleep", false, None).unwrap();
    assert_eq!(spec.exe, "/usr/bin/sleep");
    assert_eq!(spec.arg0.as_deref(), Some("MyGameWindowTitle"));
    assert_eq!(spec.args, vec!["--fullscreen"]);
    assert!(!spec.wine);
    assert_eq!(spec.program_name(), "sleep");
  }

  #[test]
  fn a_native_target_with_no_arguments_keeps_its_image() {
    let spec = recipe(&[], "/usr/bin/sleep", false, None).unwrap();
    assert_eq!(spec.exe, "/usr/bin/sleep");
    assert!(spec.arg0.is_none());
    assert!(spec.args.is_empty());
  }

  /// A Wine child's `/proc/<pid>/cmdline` is the Windows command line, which the
  /// loader consumes whole.
  #[test]
  fn a_wine_command_line_becomes_the_loader_arguments() {
    let spec = recipe(&["C:\\windows\\system32\\services.exe"], "/usr/lib/wine/x86_64-unix/wine-preloader", true, Some("/usr/lib/wine/x86_64-unix/wine")).unwrap();
    assert_eq!(spec.exe, "/usr/lib/wine/x86_64-unix/wine");
    assert!(spec.arg0.is_none());
    assert_eq!(spec.args, vec!["C:\\windows\\system32\\services.exe"]);
    assert!(spec.wine);
  }

  #[test]
  fn a_wine_loader_in_argv0_is_dropped() {
    let spec = recipe(&["/usr/lib/wine/x86_64-unix/wine", "cmd", "/c", "dir"], "/usr/lib/wine/x86_64-unix/wine-preloader", true, Some("/usr/lib/wine/x86_64-unix/wine")).unwrap();
    assert_eq!(spec.args, vec!["cmd", "/c", "dir"]);
  }

  #[test]
  fn a_wine_program_supplied_as_a_unix_path_is_kept() {
    let spec = recipe(&["/home/ken/.wine/drive_c/windows/system32/notepad.exe"], "/usr/lib/wine/x86_64-unix/wine-preloader", true, Some("/usr/lib/wine/x86_64-unix/wine")).unwrap();
    assert_eq!(spec.args, vec!["/home/ken/.wine/drive_c/windows/system32/notepad.exe"]);
  }

  #[test]
  fn a_wine_program_whose_name_starts_with_wine_is_kept() {
    let spec = recipe(&["C:\\games\\winecraft.exe"], "/usr/lib/wine/x86_64-unix/wine-preloader", true, Some("/usr/lib/wine/x86_64-unix/wine")).unwrap();
    assert_eq!(spec.args, vec!["C:\\games\\winecraft.exe"]);
  }

  /// A Wine child inherits its parent's handoff state; `WINESERVERSOCKET` is a
  /// descriptor number in that process's fd table.  Replaying it in a fresh
  /// launch makes the loader read an unrelated descriptor and abort.
  #[test]
  fn a_relaunch_drops_wine_handoff_variables() {
    let env = vec![
      ("WINESERVERSOCKET".to_string(), "20".to_string()),
      ("WINELOADERNOEXEC".to_string(), "1".to_string()),
      ("WINEPRELOADRESERVE".to_string(), "000400000-000512000".to_string()),
      ("WINEPREFIX".to_string(), "/home/ken/Games/-prefix".to_string()),
      ("PATH".to_string(), "/usr/bin:/bin".to_string()),
    ];
    let spec = launch_recipe(
      &["C:\\game.exe".to_string()],
      "/usr/lib/wine/i386-unix/wine-preloader",
      true,
      Some("/usr/lib/wine/i386-unix/wine".to_string()),
      env,
      None,
    )
    .unwrap();
    assert_eq!(
      spec.env,
      vec![
        ("WINEPREFIX".to_string(), "/home/ken/Games/-prefix".to_string()),
        ("PATH".to_string(), "/usr/bin:/bin".to_string()),
      ]
    );
  }

  /// The loader is a host-side implementation detail; the user's program is the
  /// Windows command line the loader consumes.
  #[test]
  fn a_wine_program_is_named_after_the_program_not_the_loader() {
    let spec = recipe(&["X:\\Games\\Generals Zero Hour\\Data\\generals.exe", "-win"], "/usr/lib/wine/i386-unix/wine-preloader", true, Some("/usr/lib/wine/i386-unix/wine")).unwrap();
    assert_eq!(spec.program_name(), "generals.exe");
  }

  /// A just-spawned Wine target reports the loader as its `comm`, so the name is
  /// taken from the program the loader was given.
  #[test]
  fn a_loader_comm_is_replaced_by_the_windows_program_name() {
    let argv = vec!["/usr/lib/wine/i386-unix/wine".to_string(), "X:\\Games\\Generals Zero Hour\\Data\\generals.exe".to_string(), "-win".to_string()];
    assert!(is_wine_loader_name("wine"));
    assert!(is_wine_loader_name("wine64-preload"));
    assert!(is_wine_loader_name("WINE"));
    assert_eq!(wine_program_name(&argv).as_deref(), Some("generals.exe"));
  }

  #[test]
  fn a_windows_program_that_starts_with_wine_is_not_a_loader() {
    assert!(!is_wine_loader_name("winegame.exe"));
    assert!(!is_wine_loader_name("C:\\games\\winecraft.exe"));
    let argv = vec!["C:\\games\\winecraft.exe".to_string(), "--fullscreen".to_string()];
    assert_eq!(wine_program_name(&argv).as_deref(), Some("winecraft.exe"));
  }

  #[test]
  fn a_wine_command_line_with_no_program_has_no_name() {
    assert_eq!(wine_program_name(&[]), None);
    assert_eq!(wine_program_name(&["/usr/lib/wine/x86_64-unix/wine".to_string()]), None);
  }

  #[test]
  fn a_module_matches_the_expected_program_by_bare_name() {
    let module = ModuleInfo {
      name: "generals.exe".to_string(),
      path: Some("X:\\Games\\Generals Zero Hour\\Data\\generals.exe".to_string()),
      address: 0x400000,
      size: 0x1000,
    };
    assert!(module_matches_name(&module, "generals.exe"));
    assert!(module_matches_name(&module, "Generals.EXE"));
    assert!(module_matches_name(&module, "/some/host/generals.exe"));
    assert!(!module_matches_name(&module, "start.exe"));
  }

  #[test]
  fn a_program_name_that_omits_the_exe_extension_still_matches() {
    let module = ModuleInfo { name: "cmd.exe".to_string(), path: Some("C:\\windows\\system32\\cmd.exe".to_string()), address: 0, size: 0 };
    assert!(module_matches_name(&module, "cmd"));
  }

  #[cfg(target_os = "linux")]
  #[test]
  fn waiting_for_a_main_module_reports_a_dead_process_instead_of_the_timeout() {
    let started = Instant::now();
    let err = ModuleInfo::wait_main_module(Process::Unix(-1), None, Duration::from_secs(5)).unwrap_err();
    assert!(err.to_string().contains("ended"), "{err}");
    assert!(started.elapsed() < Duration::from_secs(1));
  }

  #[test]
  fn a_wine_target_without_a_loader_is_an_error() {
    let err = recipe(&["C:\\windows\\system32\\services.exe"], "/usr/lib/wine/x86_64-unix/wine-preloader", true, None).unwrap_err();
    assert!(err.to_string().contains("no Wine loader"));
  }

  #[test]
  fn a_wine_argument_vector_of_just_the_loader_is_an_error() {
    let err = recipe(&["/usr/lib/wine/x86_64-unix/wine"], "/usr/lib/wine/x86_64-unix/wine-preloader", true, Some("/usr/lib/wine/x86_64-unix/wine")).unwrap_err();
    assert!(err.to_string().contains("no command line"));
  }

  #[test]
  fn windows_paths_are_recognised_by_drive_or_unc() {
    assert!(looks_like_windows_path("C:\\windows\\system32\\cmd.exe"));
    assert!(looks_like_windows_path("Z:/games/thing.exe"));
    assert!(looks_like_windows_path("\\\\server\\share\\thing.exe"));
    assert!(!looks_like_windows_path("/usr/bin/sleep"));
    assert!(!looks_like_windows_path("cmd"));
  }

  #[test]
  fn path_candidates_preserve_order_and_skip_empty_entries() {
    let got = path_candidates("tool", Some("/a:/b::/c"));
    assert_eq!(got, vec!["/a/tool", "/b/tool", "/c/tool"]);
    assert!(path_candidates("tool", None).is_empty());
  }

  #[test]
  fn deleted_paths_lose_the_proc_suffix() {
    assert_eq!(strip_deleted("/old/dir (deleted)"), "/old/dir");
    assert_eq!(strip_deleted("/live/dir"), "/live/dir");
  }

  #[cfg(unix)]
  fn temp_executable(name: &str) -> (PathBuf, PathBuf) {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("pm_launch_spec_{}_{}", std::process::id(), name));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, b"#!/bin/sh\nexit 0\n").unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    (dir, path)
  }

  #[cfg(unix)]
  #[test]
  fn validate_reports_a_program_that_is_gone() {
    let mut spec = recipe(&[], "/nonexistent/pm_launch_spec_image", false, None).unwrap();
    spec.cwd = None;
    let err = spec.validate().unwrap_err();
    assert!(err.to_string().contains("gone or not executable"), "{err}");
  }

  #[cfg(unix)]
  #[test]
  fn validate_reports_a_working_directory_that_is_gone() {
    let spec = LaunchSpec { exe: "/bin/sh".into(), cwd: Some("/nonexistent/pm_launch_spec_cwd".into()), ..Default::default() };
    let err = spec.validate().unwrap_err();
    assert!(err.to_string().contains("working directory is gone"), "{err}");
  }

  #[cfg(unix)]
  #[test]
  fn a_bare_program_name_resolves_on_the_captured_path() {
    let (dir, path) = temp_executable("pm_launch_spec_tool");
    let env = vec![("PATH".to_string(), dir.display().to_string())];
    let spec = LaunchSpec { exe: "pm_launch_spec_tool".into(), env, ..Default::default() };
    spec.validate().unwrap();
    assert_eq!(resolve_program(&spec.exe, &spec.env).unwrap(), path);
    std::fs::remove_dir_all(&dir).ok();
  }

  /// The debugger reaps a target it terminates itself, so the reaper's wait
  /// getting `ECHILD` is the ordinary case, not a failure.
  #[cfg(unix)]
  #[test]
  fn a_target_reaped_by_the_debugger_is_not_a_failure() {
    let child = std::io::Error::from_raw_os_error(rustix::io::Errno::CHILD.raw_os_error());
    let other = std::io::Error::from_raw_os_error(rustix::io::Errno::NOENT.raw_os_error());
    assert!(was_already_reaped(&child));
    assert!(!was_already_reaped(&other));
  }

  /// `spawn` owns the child's wait, so a target that exits on its own does not
  /// linger under the caller as a zombie it never asked about.
  #[cfg(target_os = "linux")]
  #[test]
  fn a_relaunched_target_that_exits_is_reaped() {
    let spec = LaunchSpec { exe: "/bin/sh".into(), args: vec!["-c".into(), "exit 7".into()], ..Default::default() };
    let launched = spec.spawn().unwrap();
    assert_eq!(launched.wait(Duration::from_secs(5)), Some(ExitReport::Code(7)));
    let pid = launched.pid();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while std::time::Instant::now() < deadline {
      if std::fs::metadata(format!("/proc/{pid}")).is_err() {
        return;
      }
      std::thread::sleep(std::time::Duration::from_millis(10));
    }
    panic!("the relaunched pid {pid} was not reaped");
  }

  /// A relaunch that dies on its first frame must be reportable as such: the
  /// caller sees the signal, not an attach error with no explanation.
  #[cfg(target_os = "linux")]
  #[test]
  fn a_relaunched_target_killed_by_a_signal_reports_the_signal() {
    let spec = LaunchSpec { exe: "/bin/sh".into(), args: vec!["-c".into(), "kill -TERM $$".into()], ..Default::default() };
    let launched = spec.spawn().unwrap();
    let report = launched.wait(Duration::from_secs(5)).expect("the watcher reported no outcome");
    assert!(matches!(report, ExitReport::Signal(15) | ExitReport::Code(143)), "got {report:?}");
  }

  /// A target that is still running reports no outcome, so a failed attach is
  /// not blamed on an exit that did not happen.
  #[cfg(target_os = "linux")]
  #[test]
  fn a_running_target_has_no_exit_report() {
    let spec = LaunchSpec { exe: "/bin/sh".into(), args: vec!["-c".into(), "sleep 30".into()], ..Default::default() };
    let launched = spec.spawn().unwrap();
    assert_eq!(launched.exit_report(), None);
    assert_eq!(launched.wait(Duration::from_millis(50)), None);
    let _ = std::process::Command::new("kill").args(["-KILL", &launched.pid().to_string()]).status();
    let _ = launched.wait(Duration::from_secs(5));
  }

  /// A captured environment that names container-private displays, buses and
  /// driver paths cannot start a host-side loader: every one of those values is
  /// replaced with the host's, or dropped when the host has none.
  #[test]
  fn a_relaunch_replaces_container_session_values_with_the_hosts() {
    let captured = vec![
      ("DISPLAY".to_string(), ":2".to_string()),
      ("PULSE_SERVER".to_string(), "/run/pressure-vessel/pulse".to_string()),
      ("DBUS_SESSION_BUS_ADDRESS".to_string(), "/run/pressure-vessel/bus".to_string()),
      ("VK_DRIVER_FILES".to_string(), "/usr/lib/pressure-vessel/overrides/vk_icd.json".to_string()),
      ("WINEPREFIX".to_string(), "/home/ken/Games/-prefix".to_string()),
    ];
    let host = vec![("DISPLAY".to_string(), ":0".to_string()), ("DBUS_SESSION_BUS_ADDRESS".to_string(), "unix:path=/run/user/1000/bus".to_string())];
    assert_eq!(
      relaunch_environment(captured, &host),
      vec![
        ("DISPLAY".to_string(), ":0".to_string()),
        ("DBUS_SESSION_BUS_ADDRESS".to_string(), "unix:path=/run/user/1000/bus".to_string()),
        ("WINEPREFIX".to_string(), "/home/ken/Games/-prefix".to_string()),
      ]
    );
  }

  /// The host-owned set is named, not guessed: a variable the target sets for
  /// its own purposes (`WINEPREFIX`, `PATH`) is never rewritten.
  #[test]
  fn only_the_named_session_variables_are_host_owned() {
    assert!(is_host_owned_var("DISPLAY"));
    assert!(is_host_owned_var("VK_DRIVER_FILES"));
    assert!(!is_host_owned_var("WINEPREFIX"));
    assert!(!is_host_owned_var("PATH"));
    assert!(!is_host_owned_var("LD_LIBRARY_PATH"));
  }
}
