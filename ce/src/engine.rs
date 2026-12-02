//! Single, shared, CE Lua interpreter owned by a dedicated engine thread.
//!
//! The application only ever holds a [`CeEngineHandle`] (a thread-safe channel
//! handle), so `mlua::Lua` never crosses a thread boundary. All Lua execution
//! happens on the engine thread, serialised, which makes the interpreter free
//! of races by construction.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crossbeam::channel::{Receiver, RecvTimeoutError, Sender, unbounded};
use parking_lot::Mutex;
use script::Host;

use crate::api;
use crate::{EntryBridge, RunReply};

/// Messages the engine sends to the application's timer bridge (GTK main
/// loop). The bridge owns the actual timer sources; each tick sends
/// [`Job::FireTimer`] back to the engine.
#[derive(Debug, Clone)]
pub enum TimerMsg {
  Start { id: u64, interval_ms: u64 },
  Restart { id: u64, interval_ms: u64 },
  Stop { id: u64 },
}

/// Which logical context a Lua run belongs to.
#[derive(Debug, Clone)]
pub enum JobTag {
  Editor,
  Entry { id: u64 },
  Timer { id: u64 },
}

/// Work items queued to the engine thread.
pub enum Job {
  /// Execute a script (table entry enable/disable, editor run).
  Run(RunRequest),
  /// A timer tick from the application-side timer bridge.
  FireTimer { id: u64 },
  /// Graceful engine shutdown.
  Shutdown,
}

/// One script-execution request.
pub struct RunRequest {
  pub code: String,
  pub host: Option<Arc<Host>>,
  pub tag: JobTag,
  pub reply: Sender<RunReply>,
}

/// Instruction budget shared with the Lua count hook. Each activation resets
/// it; the hook raises a contained Lua error once the budget is exhausted, so
/// runaway loops terminate without poisoning the interpreter.
pub struct Budget {
  limit: AtomicU64,
  used: AtomicU64,
}

impl Budget {
  fn new(limit: u64) -> Self { Self { limit: AtomicU64::new(limit), used: AtomicU64::new(0) } }

  pub fn reset(&self, limit: u64) {
    self.limit.store(limit, Ordering::Relaxed);
    self.used.store(0, Ordering::Relaxed);
  }

  /// Called (via the Lua count hook) roughly every N instructions.
  pub fn tick(&self) -> Result<(), mlua::Error> {
    let used = self.used.fetch_add(1, Ordering::Relaxed) + 1;
    let limit = self.limit.load(Ordering::Relaxed);
    if limit > 0 && used > limit {
      return Err(mlua::Error::RuntimeError(format!("script exceeded instruction budget ({used} × {})", if limit == u64::MAX { "unbounded" } else { "steps" })));
    }
    Ok(())
  }
}

struct RunState {
  host: Option<Arc<Host>>,
  tag: JobTag,
  buffer: String,
}

/// Per-timer side effects that must live on the Rust side (the Lua table for
/// a timer holds `Interval`/`Enabled`/`OnTimer`/params in the registry).
#[derive(Clone)]
pub struct TimerMeta {
  pub host: Option<Arc<Host>>,
}

/// Shared, engine-thread-only context captured by every Lua API closure.
pub struct RunCtx {
  pub budget: Arc<Budget>,
  /// Stack of active activations (outer script + nested timer fires).
  stack: Mutex<Vec<RunState>>,
  /// Timers whose ticks may be processed while a script sleeps.
  pub job_rx: Receiver<Job>,
  /// Jobs received mid-`sleep()` that the loop must run afterwards.
  pub pending: Mutex<VecDeque<Job>>,
  pub default_output: Sender<String>,
  pub timers: Sender<TimerMsg>,
  pub entries: Arc<dyn EntryBridge>,
  pub next_timer_id: AtomicU64,
  pub timer_meta: Mutex<HashMap<u64, TimerMeta>>,
}

impl RunCtx {
  pub fn push(&self, host: Option<Arc<Host>>, tag: JobTag) { self.stack.lock().push(RunState { host, tag, buffer: String::new() }); }

  pub fn pop(&self) { self.stack.lock().pop(); }

  pub fn host(&self) -> Option<Arc<Host>> { self.stack.lock().last().and_then(|s| s.host.clone()) }

  pub fn tag(&self) -> JobTag { self.stack.lock().last().map(|s| s.tag.clone()).unwrap_or(JobTag::Editor) }

  /// Forward a printed line to the default console and the buffer of the
  /// innermost active activation (so the RunScript reply can include it).
  pub fn print(&self, s: &str) {
    if let Some(top) = self.stack.lock().last_mut() {
      top.buffer.push_str(s);
      if !s.ends_with('\n') {
        top.buffer.push('\n');
      }
    }
    let _ = self.default_output.send(s.to_string());
  }

  fn take_buffer(&self) -> String { self.stack.lock().last_mut().map(|s| std::mem::take(&mut s.buffer)).unwrap_or_default() }
}

/// Thread-safe handle to the running engine.
#[derive(Clone)]
pub struct CeEngineHandle {
  tx: Sender<Job>,
}

impl CeEngineHandle {
  pub fn run(&self, req: RunRequest) { let _ = self.tx.send(Job::Run(req)); }

  pub fn fire_timer(&self, id: u64) { let _ = self.tx.send(Job::FireTimer { id }); }

  pub fn shutdown(&self) { let _ = self.tx.send(Job::Shutdown); }
}

/// Spawn the engine thread.
pub fn spawn_engine(entries: Arc<dyn EntryBridge>, default_output: Sender<String>, timers: Sender<TimerMsg>, budget_limit: u64) -> Result<CeEngineHandle, String> {
  let (tx, rx) = unbounded::<Job>();
  let ctx = Arc::new(RunCtx {
    budget: Arc::new(Budget::new(budget_limit)),
    stack: Mutex::new(Vec::new()),
    job_rx: rx.clone(),
    pending: Mutex::new(VecDeque::new()),
    default_output,
    timers,
    entries,
    next_timer_id: AtomicU64::new(1),
    timer_meta: Mutex::new(HashMap::new()),
  });

  let _thread = std::thread::Builder::new()
    .name("ce-lua".into())
    .spawn(move || {
      let lua = match mlua::Lua::new_with(mlua::StdLib::ALL_SAFE, mlua::LuaOptions::default()) {
        Ok(l) => l,
        Err(e) => {
          eprintln!("[ce-lua] failed to create Lua state: {e}");
          return;
        }
      };
      if let Err(e) = api::install(&lua, &ctx) {
        eprintln!("[ce-lua] failed to install API: {e}");
        return;
      }
      install_hook(&lua, &ctx);
      eprintln!("[ce-lua] engine ready");
      loop {
        // Any jobs received while a script slept.
        while let Some(job) = ctx.pending.lock().pop_front() {
          if matches!(job, Job::Shutdown) {
            eprintln!("[ce-lua] shutdown (pending)");
            return;
          }
          dispatch_job(&lua, &ctx, job);
        }
        match rx.recv() {
          Ok(Job::Shutdown) => {
            eprintln!("[ce-lua] shutdown");
            return;
          }
          Ok(job) => dispatch_job(&lua, &ctx, job),
          Err(_) => {
            eprintln!("[ce-lua] engine channel disconnected, exiting");
            return;
          }
        }
      }
    })
    .map_err(|e| format!("failed to spawn ce-lua thread: {e}"))?;

  Ok(CeEngineHandle { tx })
}

fn dispatch_job(lua: &mlua::Lua, ctx: &Arc<RunCtx>, job: Job) {
  match job {
    Job::Run(req) => run_request(lua, ctx, req),
    Job::FireTimer { id } => fire_timer(lua, ctx, id),
    Job::Shutdown => {}
  }
}

fn run_request(lua: &mlua::Lua, ctx: &Arc<RunCtx>, req: RunRequest) {
  ctx.push(req.host, req.tag);
  let result = {
    ctx.budget.reset(ctx.budget.limit.load(Ordering::Relaxed));
    run_chunk(lua, &req.code)
  };
  let buffer = ctx.take_buffer();
  ctx.pop();
  let _ = req.reply.send(match result {
    Ok(()) => RunReply::ok(buffer),
    Err(e) => RunReply::err(buffer, e.to_string()),
  });
}

fn run_chunk(lua: &mlua::Lua, code: &str) -> Result<(), mlua::Error> {
  let name = format!("ce_script");
  lua.load(code).set_name(&name).call::<mlua::MultiValue>(())?;
  Ok(())
}

fn fire_timer(lua: &mlua::Lua, ctx: &Arc<RunCtx>, id: u64) {
  let meta = ctx.timer_meta.lock().get(&id).cloned();
  let Some(meta) = meta else { return };
  ctx.push(meta.host, JobTag::Timer { id });
  let result = (|| -> Result<(), mlua::Error> {
    ctx.budget.reset(ctx.budget.limit.load(Ordering::Relaxed));
    let globals = lua.globals();
    let timers: mlua::Table = globals.get("_ce_timers")?;
    let tbl: mlua::Table = timers.get::<mlua::Table>(id)?;
    let enabled: bool = tbl.get("Enabled")?;
    if !enabled {
      return Ok(());
    }
    let func: mlua::Function = tbl.get("OnTimer")?;
    // Rebuild the creation params (stored as an array table) into a call.
    let params: mlua::Table = tbl.get("__params")?;
    let mut ms = mlua::MultiValue::new();
    let len = params.raw_len();
    for i in 1..=len {
      ms.push_back(params.raw_get::<mlua::Value>(i as i64)?);
    }
    func.call::<()>(ms)?;
    Ok(())
  })();
  if let Err(e) = result {
    let text = e.to_string();
    ctx.print(&format!("timer {id} error: {text}"));
  }
  ctx.pop();
}

/// Install the runaway-loop interrupter. A count hook raises a contained Lua
/// error once the per-activation [`Budget`] is exhausted.
fn install_hook(lua: &mlua::Lua, ctx: &Arc<RunCtx>) {
  let budget = ctx.budget.clone();
  let triggers = mlua::HookTriggers::new().every_nth_instruction(8192);
  lua.set_hook(triggers, move |_lua, _debug: mlua::Debug| {
    budget.tick()?;
    Ok(mlua::VmState::Continue)
  });
}

/// `sleep()` helper: keep servicing timer ticks while the script waits, and
/// defer any other arrived jobs until the sleep returns.
pub fn lua_sleep(lua: &mlua::Lua, ctx: &Arc<RunCtx>, ms: u64) {
  let deadline = std::time::Instant::now() + std::time::Duration::from_millis(ms);
  let rx = ctx.job_rx.clone();
  loop {
    let now = std::time::Instant::now();
    if now >= deadline {
      break;
    }
    let remaining = deadline - now;
    match rx.recv_timeout(remaining) {
      Ok(Job::FireTimer { id }) => fire_timer(lua, ctx, id),
      Ok(job) => ctx.pending.lock().push_back(job),
      Err(RecvTimeoutError::Timeout) | Err(RecvTimeoutError::Disconnected) => break,
    }
  }
}

#[allow(dead_code)]
fn _unused(_: ReceiveErrType) {}
#[allow(dead_code)]
type ReceiveErrType = RecvTimeoutError;

/// A `RunCtx` with an empty address list and no host, for registration tests.
///
/// `api::install` only stores `Arc<RunCtx>` into each closure; it never reaches
/// for a host at registration time.  That lets the API-surface test build a
/// context without attaching to a process.
#[cfg(test)]
pub(crate) fn test_ctx() -> Arc<RunCtx> {
  struct NoBridge;
  impl EntryBridge for NoBridge {
    fn snapshot(&self) -> Vec<crate::EntrySnapshot> { Vec::new() }
    fn by_id(&self, _id: u64) -> Option<crate::EntrySnapshot> { None }
    fn by_description(&self, _desc: &str) -> Option<u64> { None }
    fn action(&self, _id: u64, _action: &str) {}
    fn set_attr(&self, _id: u64, _key: &str, _value: String) {}
    fn output(&self, _text: String) {}
  }
  let (_job_tx, job_rx) = unbounded::<crate::Job>();
  let (default_output, _out_rx) = unbounded::<String>();
  let (timers, _timer_rx) = unbounded::<crate::TimerMsg>();
  Arc::new(RunCtx {
    budget: Arc::new(Budget::new(0)),
    stack: Mutex::new(Vec::new()),
    job_rx,
    pending: Mutex::new(VecDeque::new()),
    default_output,
    timers,
    entries: Arc::new(NoBridge),
    next_timer_id: AtomicU64::new(0),
    timer_meta: Mutex::new(HashMap::new()),
  })
}
