use crate::api::{Host, HostApi};
use std::sync::Arc;

/// A single command in the BBS script AST.
///
/// Parsed from text by [`parse_bbs_script`] and executed by [`BbsEngine::execute`].
#[derive(Debug, Clone)]
pub enum Command {
  /// `process "<name>"` — attach to a process by name.
  Process(String),
  /// `scan <name> <value>` — memory scan, store first hit in symbols.
  Scan { name: String, pattern: String, vt: common::VType },
  /// `write <addr> <value>` — typed memory write.
  Write { address: Expression, value: Expression, vt: common::VType },
  /// `freeze <addr> <value>` — write then remember for periodic refresh.
  Freeze { address: Expression, value: Expression, vt: common::VType },
  /// `unfreeze <name>` — stop freezing an address.
  Unfreeze(String),
  /// `hook <addr>` — place a software breakpoint.
  Hook { address: Expression },
  /// `hook_patch <name> <addr> <asm>` — place a patch hook.
  HookPatch { name: String, address: Expression, assembly: String },
  /// `hook_detour <name> <addr> <asm>` — place a detour hook.
  HookDetour { name: String, address: Expression, assembly: String },
  /// `return` — no‑op (placeholder).
  Return,
  /// `enable <name>` — enable a hook.
  Enable(String),
  /// `disable <name>` — disable a hook.
  Disable(String),
  /// `timer <N>ms` … `end` — spawn a thread that repeats the body every N ms.
  Timer { interval_ms: u64, body: Vec<Command> },
  /// `if <condition>` … `end` — execute body when the condition is non‑zero.
  If { condition: Expression, body: Vec<Command> },
  /// `<reg> = <value>` — set a CPU register.
  SetRegister { reg: String, value: Expression },
  /// `label <name>` or `<name>:` — a named position in the script.
  Label(String),
  /// `jmp <target>` — set RIP to a symbol / label address.
  Jump(String),
  /// `call <addr>` — set RIP and log the return address.
  Call(Expression),
  /// `alloc <name> [size]` — allocate memory (stub, logs a warning).
  Alloc { name: String, size: usize },
  /// `dealloc <name>` — remove an allocation / symbol.
  Dealloc(String),
  /// `allocations` — list all tracked allocations.
  ListAllocations,
  /// `free_allocations` — free all tracked allocations.
  FreeAllocations,
  /// `list_hooks` — list all active hooks.
  ListHooks,
  /// `pause` / `resume` — control the target's execution.
  Pause,
  Resume,
  /// `terminate` — end the target process.
  Terminate,
  /// `step_in` / `step_over` — single-step the target.
  Step { over: bool },
  /// `step_out` — run until the current function returns.
  StepOut,
  /// `read <name> <addr> [type]` — read a value and bind it to a symbol.
  Read { name: String, address: Expression, vt: common::VType },
  /// `read_str <name> <addr> [len]` — read a C string and bind its address.
  ReadString { name: String, address: Expression, len: usize },
  /// `symbol <name>` — resolve and print a symbol.
  ShowSymbol(String),
  /// `set_symbol <name> <value>` — define a symbol, locally and in the host.
  SetSymbol { name: String, value: Expression },
  /// `remove_symbol <name>` — remove a symbol.
  RemoveSymbol(String),
  /// `symbols` — list all known symbols.
  ListSymbols,
  /// `modules` — list the target's loaded modules.
  ListModules,
  /// `maps` — list the target's memory regions.
  ListMaps,
  /// `processes` — list running processes.
  ListProcesses,
  /// `disasm <addr> [count]` — disassemble at an address.
  Disasm { address: Expression, count: usize },
  /// `hwbp <addr> [size] [cond]` — place a hardware breakpoint.
  HwBp { address: Expression, size: u8, cond: String },
  /// `refresh_maps` — re-read the target's memory map.
  RefreshMaps,
  /// `overlay_show` / `overlay_hide` / `overlay_info` — control the overlay.
  OverlayShow,
  OverlayHide,
  OverlayInfo,
  /// `trace <steps>` — run an instruction trace and print the entries.
  Trace { steps: u64 },
  /// `file_id <path>` — print a file's build fingerprint.
  FileId(String),
  /// `nop` — no operation.
  Nop,
}

/// An expression that evaluates to a `u64` value.
///
/// Used inside write, freeze, hook, if, call, set‑register and timer commands.
#[derive(Debug, Clone)]
pub enum Expression {
  /// Literal integer (decimal or `0x`‑prefixed).
  Constant(u64),
  /// Raw address.
  Address(usize),
  /// String literal.
  String(String),
  /// Named symbol (from a previous scan, label or alloc).
  Symbol(String),
  /// `lhs + rhs`.
  Add(Box<Expression>, Box<Expression>),
  /// `lhs - rhs`.
  Sub(Box<Expression>, Box<Expression>),
  /// `lhs * rhs`.
  Mul(Box<Expression>, Box<Expression>),
  /// `lhs / rhs`.
  Div(Box<Expression>, Box<Expression>),
  /// `[addr]` — read memory at `addr` with the given type.
  ReadMem { addr: Box<Expression>, vt: common::VType },
  /// Read a CPU register by name.
  ReadReg(String),
  /// Boolean comparison (`==`, `!=`, `<`, `>`, `<=`, `>=`).
  Comparison { lhs: Box<Expression>, op: CompOp, rhs: Box<Expression> },
}

/// Comparison operator used in [`Expression::Comparison`].
#[derive(Debug, Clone)]
pub enum CompOp {
  Eq,
  Ne,
  Lt,
  Gt,
  Le,
  Ge,
}

/// A parsed BBS script — a sequence of commands plus label indices.
#[derive(Debug, Clone, Default)]
pub struct Script {
  pub commands: Vec<Command>,
  pub labels: std::collections::HashMap<String, usize>,
}

/// Runtime state machine for executing a [`Script`].
///
/// Holds the [`Host`] handle, resolved symbol addresses, frozen entries and
/// allocations.  Methods are `&mut self` because each command may mutate
/// internal state (new symbols, frozen values, etc.).
pub struct BbsEngine {
  host: Arc<Host>,
  symbols: std::collections::HashMap<String, u64>,
  frozen: std::collections::HashMap<String, (usize, Vec<u8>)>,
  allocations: std::collections::HashMap<String, usize>,
}

impl BbsEngine {
  pub fn new(host: Arc<Host>) -> Self {
    Self {
      host,
      symbols: std::collections::HashMap::new(),
      frozen: std::collections::HashMap::new(),
      allocations: std::collections::HashMap::new(),
    }
  }

  /// Execute every command in `script` sequentially.
  ///
  /// # Errors
  ///
  /// Returns an error if a process name is not found, an address is
  /// inaccessible, a symbol is undefined, or any host call fails.
  pub fn execute(&mut self, script: &Script) -> Result<(), Box<dyn std::error::Error>> {
    for cmd in &script.commands {
      self.execute_cmd(cmd)?;
    }
    Ok(())
  }

  fn execute_cmd(&mut self, cmd: &Command) -> Result<(), Box<dyn std::error::Error>> {
    match cmd {
      Command::Process(name) => {
        let procs = self.host.process_by_name(name)?;
        if let Some(p) = procs.first() {
          self.host.set_process(p.proc);
          println!("Attached to {} (pid={})", p.name, p.id);
        } else {
          return Err(format!("Process '{}' not found", name).into());
        }
      }
      Command::Scan { name, pattern, vt } => {
        let addrs = self.host.scan_value(pattern, *vt)?;
        println!("Scan '{}': found {} results", name, addrs.len());
        if let Some(&addr) = addrs.first() {
          let addr = addr as u64;
          self.symbols.insert(name.clone(), addr);
          self.host.set_symbol(name, addr);
          println!("  -> {} = 0x{:x}", name, addr);
        }
      }
      Command::Write { address, value, vt } => {
        let addr = self.eval_expr(address)?;
        let val = self.eval_expr(value)?;
        let bytes = match vt {
          common::VType::Bit8 => vec![val as u8],
          common::VType::Bit16 => (val as u16).to_ne_bytes().to_vec(),
          common::VType::Bit32 => (val as u32).to_ne_bytes().to_vec(),
          common::VType::Bit64 => val.to_ne_bytes().to_vec(),
          common::VType::Float32 => (val as f32).to_ne_bytes().to_vec(),
          _ => return Err("Unsupported write type".into()),
        };
        self.host.write_bytes(addr as usize, &bytes)?;
        println!("Wrote {} bytes to 0x{:x}", bytes.len(), addr);
      }
      Command::Freeze { address, value, vt } => {
        let addr = self.eval_expr(address)?;
        let val = self.eval_expr(value)?;
        let bytes = match vt {
          common::VType::Bit8 => vec![val as u8],
          common::VType::Bit16 => (val as u16).to_ne_bytes().to_vec(),
          common::VType::Bit32 => (val as u32).to_ne_bytes().to_vec(),
          common::VType::Bit64 => val.to_ne_bytes().to_vec(),
          common::VType::Float32 => (val as f32).to_ne_bytes().to_vec(),
          _ => return Err("Unsupported freeze type".into()),
        };
        self.host.write_bytes(addr as usize, &bytes)?;
        let key = format!("{:x}", addr);
        println!("Frozen 0x{:x} = {:?}", addr, bytes);
        self.frozen.insert(key, (addr as usize, bytes));
      }
      Command::Unfreeze(name) => {
        self.frozen.remove(name);
      }
      Command::Hook { address } => {
        let addr = self.eval_expr(address)? as usize;
        self.host.attach_debugger()?;
        self.host.place_bp(addr)?;
        println!("Breakpoint placed at {:#X}", addr);
      }
      Command::HookPatch { name, address, assembly } => {
        let addr = self.eval_expr(address)? as usize;
        self.host.attach_debugger()?;
        self.host.place_hook(dbg::HookInfo {
          name: name.clone(),
          address: addr,
          typ: dbg::HookType::Patch,
          assembly: assembly.clone(),
          org_bytes: Vec::new(),
          jmp_size: 0,
          jumping_address: 0,
          trampoline_size: 0,
          enabled: false,
        })?;
        println!("Patch hook '{}' placed at 0x{:x}", name, addr);
      }
      Command::HookDetour { name, address, assembly } => {
        let addr = self.eval_expr(address)? as usize;
        self.host.attach_debugger()?;
        self.host.place_hook(dbg::HookInfo {
          name: name.clone(),
          address: addr,
          typ: dbg::HookType::Detour,
          assembly: assembly.clone(),
          org_bytes: Vec::new(),
          jmp_size: 0,
          jumping_address: 0,
          trampoline_size: 0,
          enabled: false,
        })?;
        println!("Detour hook '{}' placed at 0x{:x}", name, addr);
      }
      Command::Return => {
        println!("Return");
      }
      Command::Enable(name) => {
        self.host.enable_hook(dbg::HookLookup::Name(name.clone()))?;
        println!("Enabled hook '{}'", name);
      }
      Command::Disable(name) => {
        self.host.disable_hook(dbg::HookLookup::Name(name.clone()))?;
        println!("Disabled hook '{}'", name);
      }
      Command::Timer { interval_ms, body } => {
        println!("Timer every {}ms with {} commands", interval_ms, body.len());
        let host = self.host.clone();
        let cmds = body.clone();
        let millis = *interval_ms;
        let symbols = self.symbols.clone();
        std::thread::spawn(move || {
          loop {
            std::thread::sleep(std::time::Duration::from_millis(millis));
            let mut engine = BbsEngine {
              host: host.clone(),
              symbols: symbols.clone(),
              frozen: std::collections::HashMap::new(),
              allocations: std::collections::HashMap::new(),
            };
            for cmd in &cmds {
              if let Err(e) = engine.execute_cmd(cmd) {
                eprintln!("Timer error: {}", e);
              }
            }
          }
        });
      }
      Command::If { condition, body } => {
        let result = self.eval_expr(condition)?;
        if result != 0 {
          for cmd in body {
            self.execute_cmd(cmd)?;
          }
        }
      }
      Command::SetRegister { reg, value } => {
        let val = self.eval_expr(value)?;
        let mut regs = self.host.registers()?;
        match reg.to_lowercase().as_str() {
          "rax" => regs.rax = val,
          "rbx" => regs.rbx = val,
          "rcx" => regs.rcx = val,
          "rdx" => regs.rdx = val,
          "rsi" => regs.rsi = val,
          "rdi" => regs.rdi = val,
          "rbp" => regs.rbp = val,
          "rsp" => regs.rsp = val,
          "rip" => regs.rip = val,
          "r8" => regs.r8 = val,
          "r9" => regs.r9 = val,
          "r10" => regs.r10 = val,
          "r11" => regs.r11 = val,
          "r12" => regs.r12 = val,
          "r13" => regs.r13 = val,
          "r14" => regs.r14 = val,
          "r15" => regs.r15 = val,
          _ => return Err(format!("Unknown register: {}", reg).into()),
        }
        self.host.set_registers(&regs)?;
      }
      Command::Label(_) => {}
      Command::Jump(target) => {
        if let Some(&addr) = self.symbols.get(target) {
          let mut regs = self.host.registers()?;
          regs.rip = addr;
          self.host.set_registers(&regs)?;
        }
      }
      Command::Call(expr) => {
        let addr = self.eval_expr(expr)?;
        let mut regs = self.host.registers()?;
        let ret_addr = regs.rip;
        regs.rip = addr;
        self.host.set_registers(&regs)?;
        println!("Call 0x{:x} (return to 0x{:x})", addr, ret_addr);
      }
      Command::Alloc { name, size } => {
        let addr = self.host.allocate(*size)?;
        println!("Allocated {} bytes at 0x{:x} as '{}'", size, addr, name);
        self.symbols.insert(name.clone(), addr);
        self.host.set_symbol(name, addr);
        self.allocations.insert(name.clone(), *size);
      }
      Command::Dealloc(name) => {
        if let Some(&addr) = self.symbols.get(name) {
          if let Some(&size) = self.allocations.get(name) {
            self.host.deallocate(addr, size)?;
            println!("Deallocated '{}' (0x{:x})", name, addr);
          } else {
            println!("Warning: '{}' is not tracked as an allocation, removing symbol", name);
          }
        }
        self.allocations.remove(name);
        self.symbols.remove(name);
      }
      Command::ListAllocations => {
        let allocs = self.host.allocations()?;
        if allocs.is_empty() {
          println!("No tracked allocations");
        } else {
          println!("Tracked allocations ({}):", allocs.len());
          for (i, (addr, size)) in allocs.iter().enumerate() {
            let name = self.allocations.iter().find(|(_, s)| *s == size).map(|(n, _)| n.as_str()).unwrap_or("");
            println!("  [{}] 0x{:x} ({} bytes) {}", i, addr, size, name);
          }
        }
      }
      Command::FreeAllocations => {
        self.host.free_allocations()?;
        self.allocations.clear();
        println!("Freed all tracked allocations");
      }
      Command::ListHooks => {
        let hooks = self.host.hooks()?;
        if hooks.is_empty() {
          println!("No active hooks");
        } else {
          println!("Active hooks ({}):", hooks.len());
          for (i, h) in hooks.iter().enumerate() {
            println!("  [{}] '{}' @ 0x{:x} ({:?}, enabled: {})", i, h.name, h.address, h.typ, h.enabled);
          }
        }
      }
      Command::Nop => {}
      Command::Pause => {
        self.host.pause()?;
        println!("Paused");
      }
      Command::Resume => {
        self.host.resume()?;
        println!("Resumed");
      }
      Command::Terminate => {
        self.host.terminate()?;
        println!("Terminated");
      }
      Command::Step { over } => {
        let ev = if *over { self.host.step_over()? } else { self.host.step_in()? };
        println!("Step: {:?}", ev);
      }
      Command::StepOut => {
        let ev = self.host.step_out()?;
        println!("Step out: {:?}", ev);
      }
      Command::Read { name, address, vt } => {
        let addr = self.eval_expr(address)? as usize;
        let value = match vt {
          common::VType::Bit8 => self.host.read_u8(addr)? as u64,
          common::VType::Bit16 => self.host.read_u16(addr)? as u64,
          common::VType::Bit32 => self.host.read_u32(addr)? as u64,
          common::VType::Bit64 => self.host.read_u64(addr)?,
          common::VType::Float32 => self.host.read_f32(addr)? as u64,
          common::VType::Float64 => self.host.read_f64(addr)? as u64,
          _ => return Err("Unsupported read type".into()),
        };
        println!("Read '{}' = 0x{:x} ({})", name, value, value);
        self.symbols.insert(name.clone(), value);
      }
      Command::ReadString { name, address, len } => {
        let addr = self.eval_expr(address)? as usize;
        let bytes = self.host.read_bytes(addr, *len)?;
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        println!("Read '{}' = \"{}\"", name, String::from_utf8_lossy(&bytes[..end]));
        self.symbols.insert(name.clone(), addr as u64);
      }
      Command::SetSymbol { name, value } => {
        let v = self.eval_expr(value)?;
        self.symbols.insert(name.clone(), v);
        self.host.set_symbol(name, v);
        println!("Symbol '{}' = 0x{:x}", name, v);
      }
      Command::RemoveSymbol(name) => {
        self.symbols.remove(name);
        self.host.remove_symbol(name);
        println!("Removed symbol '{}'", name);
      }
      Command::ShowSymbol(name) => {
        match self.symbols.get(name).copied().or_else(|| self.host.get_symbol(name)) {
          Some(a) => println!("Symbol '{}' = 0x{:x}", name, a),
          None => println!("Symbol '{}' is not defined", name),
        }
      }
      Command::ListSymbols => {
        let syms = self.host.symbols();
        println!("Symbols ({}):", syms.len());
        for (name, addr) in syms {
          println!("  {} = 0x{:x}", name, addr);
        }
      }
      Command::ListModules => {
        let mods = self.host.modules()?;
        println!("Modules ({}):", mods.len());
        for m in mods {
          println!("  {:#x} +{:#x} {}", m.address, m.size, m.name);
        }
      }
      Command::ListMaps => {
        let maps = self.host.maps()?;
        println!("Memory regions ({}):", maps.len());
        for r in maps {
          println!("  {:#x}-{:#x} {} {}", r.start, r.end, r.perms, r.pathname.unwrap_or_default());
        }
      }
      Command::ListProcesses => {
        let procs = self.host.processes()?;
        println!("Processes ({}):", procs.len());
        for p in procs {
          println!("  {} (pid {})", p.name, p.id);
        }
      }
      Command::Disasm { address, count } => {
        let addr = self.eval_expr(address)?;
        let instrs = self.host.disassemble(addr, *count)?;
        println!("Disassembly at 0x{:x} ({} instructions):", addr, instrs.len());
        for ins in instrs {
          println!("  {:#x}  {}", ins.address, ins.formatted());
        }
      }
      Command::HwBp { address, size, cond } => {
        let addr = self.eval_expr(address)? as usize;
        let id = self.host.place_hw_bp(addr, *size, hw_cond_from_name(cond))?;
        println!("Hardware breakpoint #{} at {:#x}", id, addr);
      }
      Command::RefreshMaps => {
        self.host.refresh_maps(std::time::Duration::from_secs(5))?;
        println!("Maps refreshed");
      }
      Command::OverlayShow => {
        self.host.overlay_show()?;
        println!("Overlay shown");
      }
      Command::OverlayHide => {
        self.host.overlay_hide()?;
        println!("Overlay hidden");
      }
      Command::OverlayInfo => {
        println!(
          "Overlay: shown={}, frames={}, rows={}",
          self.host.overlay_is_shown(),
          self.host.overlay_frames(),
          self.host.overlay_rows()
        );
      }
      Command::Trace { steps } => {
        let mut cfg = dbg::trace::TraceConfig::default();
        cfg.step_count = *steps;
        let entries = self.host.run_trace(cfg)?;
        println!("Trace recorded {} entries:", entries.len());
        for e in entries {
          println!("  {:#x}  {}", e.address, e.disasm_text);
        }
      }
      Command::FileId(path) => {
        match self.host.file_id(path) {
          Some(id) => println!("file_id(\"{}\") = {}", path, id),
          None => println!("file_id(\"{}\") = <none>", path),
        }
      }
    }
    Ok(())
  }

  fn eval_expr(&self, expr: &Expression) -> Result<u64, Box<dyn std::error::Error>> {
    match expr {
      Expression::Constant(v) => Ok(*v),
      Expression::Address(v) => Ok(*v as u64),
      Expression::String(_) => Ok(0),
      Expression::Symbol(name) => self.symbols.get(name).copied().or_else(|| self.host.get_symbol(name)).ok_or_else(|| format!("Undefined symbol: {}", name).into()),
      Expression::Add(l, r) => Ok(self.eval_expr(l)? + self.eval_expr(r)?),
      Expression::Sub(l, r) => Ok(self.eval_expr(l)? - self.eval_expr(r)?),
      Expression::Mul(l, r) => Ok(self.eval_expr(l)? * self.eval_expr(r)?),
      Expression::Div(l, r) => Ok(self.eval_expr(l)? / self.eval_expr(r)?),
      Expression::ReadMem { addr, vt } => {
        let a = self.eval_expr(addr)? as usize;
        match vt {
          common::VType::Bit8 => Ok(self.host.read_u8(a)? as u64),
          common::VType::Bit16 => Ok(self.host.read_u16(a)? as u64),
          common::VType::Bit32 => Ok(self.host.read_u32(a)? as u64),
          common::VType::Bit64 => self.host.read_u64(a),
          common::VType::Float32 => Ok(self.host.read_f32(a)? as u64),
          common::VType::Float64 => Ok(self.host.read_f64(a)? as u64),
          _ => Err("Unsupported type for read".into()),
        }
      }
      Expression::ReadReg(name) => {
        let regs = self.host.registers()?;
        match name.to_lowercase().as_str() {
          "rax" => Ok(regs.rax),
          "rbx" => Ok(regs.rbx),
          "rcx" => Ok(regs.rcx),
          "rdx" => Ok(regs.rdx),
          "rsi" => Ok(regs.rsi),
          "rdi" => Ok(regs.rdi),
          "rbp" => Ok(regs.rbp),
          "rsp" => Ok(regs.rsp),
          "rip" => Ok(regs.rip),
          "r8" => Ok(regs.r8),
          "r9" => Ok(regs.r9),
          "r10" => Ok(regs.r10),
          "r11" => Ok(regs.r11),
          "r12" => Ok(regs.r12),
          "r13" => Ok(regs.r13),
          "r14" => Ok(regs.r14),
          "r15" => Ok(regs.r15),
          _ => Err(format!("Unknown register: {}", name).into()),
        }
      }
      Expression::Comparison { lhs, op, rhs } => {
        let l = self.eval_expr(lhs)?;
        let r = self.eval_expr(rhs)?;
        Ok(match op {
          CompOp::Eq => (l == r) as u64,
          CompOp::Ne => (l != r) as u64,
          CompOp::Lt => (l < r) as u64,
          CompOp::Gt => (l > r) as u64,
          CompOp::Le => (l <= r) as u64,
          CompOp::Ge => (l >= r) as u64,
        })
      }
    }
  }
}

fn parse_u64(s: &str) -> Option<u64> {
  let s = s.trim();
  if s.is_empty() {
    return None;
  }
  if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) { u64::from_str_radix(hex, 16).ok() } else { s.parse::<u64>().ok() }
}

/// Map a hardware-breakpoint condition name from a script onto the enum.
fn hw_cond_from_name(s: &str) -> dbg::HwCondition {
  match s.to_lowercase().replace(['_', '-', ' '], "").as_str() {
    "execute" | "exec" | "x" => dbg::HwCondition::Execute,
    "read" | "r" => dbg::HwCondition::Read,
    "executecount" | "xcount" => dbg::HwCondition::ExecuteCount,
    "writecount" | "wcount" => dbg::HwCondition::WriteCount,
    "readcount" | "rcount" => dbg::HwCondition::ReadCount,
    _ => dbg::HwCondition::Write,
  }
}

fn parse_vt(s: &str) -> Option<common::VType> {
  match s.to_lowercase().as_str() {
    "u8" | "byte" => Some(common::VType::Bit8),
    "u16" | "word" => Some(common::VType::Bit16),
    "u32" | "dword" => Some(common::VType::Bit32),
    "u64" | "qword" => Some(common::VType::Bit64),
    "f32" | "float" => Some(common::VType::Float32),
    "f64" | "double" => Some(common::VType::Float64),

    "aob" | "bytes" => Some(common::VType::ByteArray),
    "str" | "string" => Some(common::VType::Str),
    _ => None,
  }
}

/// Parse a BBS script from its text representation.
///
/// Supported syntax:
///
/// ```text
/// process "target.exe"
/// scan score 100                        # auto‑typed (u32)
/// scan_u32 score2 42                    # explicit type
/// scan_aob pattern "90 91 ?? 93"
/// scan_str greeting "hello"
/// write score 9999
/// write_u64 addr 0x7f123456
/// freeze addr 100
/// unfreeze addr
/// hook 0xdeadbeef
/// alloc buffer 0x1000
/// dealloc buffer
/// rax = 0x1234
/// rbx = rax + 0x10
/// jmp score_addr
/// call 0x7f123400
/// nop
/// return
/// enable
/// disable
///
/// timer 1000ms
///   write addr 0
/// end
///
/// if [score] == 100
///   write addr 1
/// end
/// ```
///
/// Lines starting with `//` are ignored. Block keywords (`timer`, `if`) must
/// be terminated by `end`.
pub fn parse_bbs_script(input: &str) -> Result<Script, Box<dyn std::error::Error>> {
  let mut commands = Vec::new();
  let mut labels = std::collections::HashMap::new();
  let lines: Vec<String> = input
    .lines()
    .map(|l| {
      let trimmed = l.trim();
      if let Some(comment_idx) = trimmed.find("//") { trimmed[..comment_idx].trim().to_string() } else { trimmed.to_string() }
    })
    .filter(|l| !l.is_empty())
    .collect();
  let lines: Vec<&str> = lines.iter().map(|s| s.as_str()).collect();

  let mut i = 0;
  while i < lines.len() {
    let line = lines[i];
    let parts: Vec<&str> = line.splitn(2, char::is_whitespace).collect();
    let cmd = parts[0].to_lowercase();
    let rest = parts.get(1).unwrap_or(&"").trim();

    match cmd.as_str() {
      "process" => {
        let name = rest.trim_matches('"');
        commands.push(Command::Process(name.to_string()));
      }
      "scan" => {
        let tokens: Vec<&str> = rest.splitn(2, char::is_whitespace).collect();
        if tokens.len() < 2 {
          return Err("scan <name> <value>".into());
        }
        let name = tokens[0];
        let value = tokens[1].trim_matches('"');
        let vt = if value.contains('?') || value.contains('*') || value.contains(' ') { common::VType::ByteArray } else { common::VType::Bit32 };
        commands.push(Command::Scan { name: name.to_string(), pattern: value.to_string(), vt });
      }
      "scan_u8" | "scan_u16" | "scan_u32" | "scan_u64" | "scan_f32" | "scan_f64" | "scan_aob" | "scan_str" | "scan_string" => {
        let vt_name = &cmd[5..];
        let tokens: Vec<&str> = rest.splitn(2, char::is_whitespace).collect();
        if tokens.len() < 2 {
          return Err(format!("{} <name> <value>", cmd).into());
        }
        let name = tokens[0];
        let value = tokens[1].trim_matches('"');
        let vt = parse_vt(vt_name).ok_or(format!("Unknown type: {}", vt_name))?;
        commands.push(Command::Scan { name: name.to_string(), pattern: value.to_string(), vt });
      }
      "write" => {
        let tokens: Vec<&str> = rest.splitn(2, char::is_whitespace).collect();
        if tokens.len() < 2 {
          return Err("write <address> <value>".into());
        }
        let addr = parse_expr(tokens[0])?;
        let value = parse_expr(tokens[1])?;
        commands.push(Command::Write { address: addr, value, vt: common::VType::Bit32 });
      }
      "write_u8" | "write_u16" | "write_u32" | "write_u64" | "write_f32" | "write_f64" | "write_ptr" => {
        let vt_name = &cmd[6..];
        let tokens: Vec<&str> = rest.splitn(2, char::is_whitespace).collect();
        if tokens.len() < 2 {
          return Err(format!("{} <address> <value>", cmd).into());
        }
        let addr = parse_expr(tokens[0])?;
        let value = parse_expr(tokens[1])?;
        let vt = parse_vt(vt_name).ok_or(format!("Unknown type: {}", vt_name))?;
        commands.push(Command::Write { address: addr, value, vt });
      }
      "freeze" => {
        let tokens: Vec<&str> = rest.splitn(2, char::is_whitespace).collect();
        if tokens.len() < 2 {
          return Err("freeze <address> <value>".into());
        }
        let addr = parse_expr(tokens[0])?;
        let value = parse_expr(tokens[1])?;
        commands.push(Command::Freeze { address: addr, value, vt: common::VType::Bit32 });
      }
      "unfreeze" => {
        commands.push(Command::Unfreeze(rest.to_string()));
      }
      "hook" => {
        let addr = parse_expr(rest)?;
        commands.push(Command::Hook { address: addr });
      }
      "hook_patch" => {
        let tokens: Vec<&str> = rest.splitn(3, char::is_whitespace).collect();
        if tokens.len() < 3 {
          return Err("hook_patch <name> <addr> <assembly>".into());
        }
        let name = tokens[0].to_string();
        let addr = parse_expr(tokens[1])?;
        let assembly = tokens[2].trim_matches('"').to_string();
        commands.push(Command::HookPatch { name, address: addr, assembly });
      }
      "hook_detour" => {
        let tokens: Vec<&str> = rest.splitn(3, char::is_whitespace).collect();
        if tokens.len() < 3 {
          return Err("hook_detour <name> <addr> <assembly>".into());
        }
        let name = tokens[0].to_string();
        let addr = parse_expr(tokens[1])?;
        let assembly = tokens[2].trim_matches('"').to_string();
        commands.push(Command::HookDetour { name, address: addr, assembly });
      }
      "return" => {
        commands.push(Command::Return);
      }
      "enable" => {
        let name = rest.trim().to_string();
        commands.push(Command::Enable(name));
      }
      "disable" => {
        let name = rest.trim().to_string();
        commands.push(Command::Disable(name));
      }
      "alloc" => {
        let tokens: Vec<&str> = rest.splitn(2, char::is_whitespace).collect();
        let name = tokens[0];
        let size = tokens.get(1).and_then(|s| parse_u64(s)).unwrap_or(0x1000) as usize;
        commands.push(Command::Alloc { name: name.to_string(), size });
      }
      "dealloc" => {
        commands.push(Command::Dealloc(rest.to_string()));
      }
      "label" => {
        commands.push(Command::Label(rest.to_string()));
      }
      "jmp" => {
        commands.push(Command::Jump(rest.to_string()));
      }
      "call" => {
        let addr = parse_expr(rest)?;
        commands.push(Command::Call(addr));
      }
      "nop" => {
        commands.push(Command::Nop);
      }
      "allocations" => {
        commands.push(Command::ListAllocations);
      }
      "free_allocations" => {
        commands.push(Command::FreeAllocations);
      }
      "list_hooks" => {
        commands.push(Command::ListHooks);
      }
      "pause" => commands.push(Command::Pause),
      "resume" => commands.push(Command::Resume),
      "terminate" => commands.push(Command::Terminate),
      "step_in" => commands.push(Command::Step { over: false }),
      "step_over" => commands.push(Command::Step { over: true }),
      "step_out" => commands.push(Command::StepOut),
      "set_register" => {
        let tokens: Vec<&str> = rest.splitn(2, char::is_whitespace).collect();
        if tokens.len() < 2 {
          return Err("set_register <register> <value>".into());
        }
        commands.push(Command::SetRegister {
          reg: tokens[0].to_string(),
          value: parse_expr(tokens[1])?,
        });
      }
      "read" => {
        let tokens: Vec<&str> = rest.splitn(3, char::is_whitespace).collect();
        if tokens.len() < 2 {
          return Err("read <name> <address> [type]".into());
        }
        let name = tokens[0].to_string();
        let address = parse_expr(tokens[1])?;
        let vt = match tokens.get(2) {
          Some(t) => parse_vt(t).ok_or(format!("Unknown type: {}", t))?,
          None => common::VType::Bit32,
        };
        commands.push(Command::Read { name, address, vt });
      }
      "read_str" | "read_string" => {
        let tokens: Vec<&str> = rest.splitn(3, char::is_whitespace).collect();
        if tokens.len() < 2 {
          return Err("read_str <name> <address> [length]".into());
        }
        let name = tokens[0].to_string();
        let address = parse_expr(tokens[1])?;
        let len = tokens.get(2).and_then(|s| parse_u64(s)).unwrap_or(64) as usize;
        commands.push(Command::ReadString { name, address, len });
      }
      "set_symbol" => {
        let tokens: Vec<&str> = rest.splitn(2, char::is_whitespace).collect();
        if tokens.len() < 2 {
          return Err("set_symbol <name> <value>".into());
        }
        let name = tokens[0].to_string();
        let value = parse_expr(tokens[1])?;
        commands.push(Command::SetSymbol { name, value });
      }
      "remove_symbol" => commands.push(Command::RemoveSymbol(rest.to_string())),
      "symbol" => commands.push(Command::ShowSymbol(rest.to_string())),
      "symbols" => commands.push(Command::ListSymbols),
      "modules" => commands.push(Command::ListModules),
      "maps" => commands.push(Command::ListMaps),
      "processes" => commands.push(Command::ListProcesses),
      "disasm" => {
        let tokens: Vec<&str> = rest.splitn(2, char::is_whitespace).collect();
        let address = parse_expr(tokens[0])?;
        let count = tokens.get(1).and_then(|s| parse_u64(s)).unwrap_or(10) as usize;
        commands.push(Command::Disasm { address, count });
      }
      "hwbp" => {
        let tokens: Vec<&str> = rest.splitn(3, char::is_whitespace).collect();
        if tokens.is_empty() {
          return Err("hwbp <address> [size] [cond]".into());
        }
        let address = parse_expr(tokens[0])?;
        let size = tokens.get(1).and_then(|s| parse_u64(s)).unwrap_or(1) as u8;
        let cond = tokens.get(2).map(|s| s.to_string()).unwrap_or_else(|| "write".to_string());
        commands.push(Command::HwBp { address, size, cond });
      }
      "refresh_maps" => commands.push(Command::RefreshMaps),      "overlay_show" => commands.push(Command::OverlayShow),
      "overlay_hide" => commands.push(Command::OverlayHide),
      "overlay_info" => commands.push(Command::OverlayInfo),
      "trace" => {
        let steps = parse_u64(rest).unwrap_or(1000);
        commands.push(Command::Trace { steps });
      }
      "file_id" => commands.push(Command::FileId(rest.trim_matches('"').to_string())),
      "timer" => {
        let tokens: Vec<&str> = rest.splitn(2, char::is_whitespace).collect();
        let interval_str = tokens[0];
        let interval_ms = interval_str.trim_end_matches("ms").parse::<u64>()?;
        let body = parse_block(&lines, &mut i)?;
        commands.push(Command::Timer { interval_ms, body });
      }
      "if" => {
        let cond = parse_expr(rest)?;
        let body = parse_block(&lines, &mut i)?;
        commands.push(Command::If { condition: cond, body });
      }
      _ => {
        if let Some(stripped) = rest.strip_suffix(':') {
          if cmd == stripped {
            labels.insert(cmd.to_string(), commands.len());
            commands.push(Command::Label(cmd.to_string()));
          } else {
            return Err(format!("Unknown command: {}", cmd).into());
          }
        } else if let Some(pos) = line.find('=') {
          let reg = line[..pos].trim().to_string();
          let val_expr = parse_expr(line[pos + 1..].trim())?;
          commands.push(Command::SetRegister { reg, value: val_expr });
        } else {
          return Err(format!("Unknown command: {}", cmd).into());
        }
      }
    }
    i += 1;
  }

  Ok(Script { commands, labels })
}

fn parse_block(lines: &[&str], i: &mut usize) -> Result<Vec<Command>, Box<dyn std::error::Error>> {
  let mut cmds = Vec::new();
  *i += 1;
  while *i < lines.len() {
    let line = lines[*i];
    let parts: Vec<&str> = line.splitn(2, char::is_whitespace).collect();
    let cmd = parts[0].to_lowercase();
    if cmd == "end" {
      break;
    }
    let rest = parts.get(1).unwrap_or(&"").trim();
    match cmd.as_str() {
      "write" => {
        let tokens: Vec<&str> = rest.splitn(2, char::is_whitespace).collect();
        let addr = parse_expr(tokens[0])?;
        let value = parse_expr(tokens[1])?;
        cmds.push(Command::Write { address: addr, value, vt: common::VType::Bit32 });
      }
      "nop" => cmds.push(Command::Nop),
      _ => return Err(format!("Unknown command in block: {}", cmd).into()),
    }
    *i += 1;
  }
  Ok(cmds)
}

fn parse_expr(s: &str) -> Result<Expression, Box<dyn std::error::Error>> {
  let s = s.trim();
  if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
    return Ok(Expression::Constant(u64::from_str_radix(hex, 16)?));
  }
  if s.parse::<u64>().is_ok() {
    return Ok(Expression::Constant(s.parse::<u64>().unwrap()));
  }
  if s.starts_with('"') && s.ends_with('"') {
    return Ok(Expression::String(s[1..s.len() - 1].to_string()));
  }
  let regs = ["rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", "rip", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];
  for reg in regs {
    if s.eq_ignore_ascii_case(reg) {
      return Ok(Expression::ReadReg(reg.to_string()));
    }
  }
  if s.contains('+') || s.contains('-') || s.contains('*') || s.contains('/') {
    return parse_binary(s);
  }
  Ok(Expression::Symbol(s.to_string()))
}

fn parse_binary(s: &str) -> Result<Expression, Box<dyn std::error::Error>> {
  let s = s.trim();
  let op_idx = s.rfind(|c: char| c == '+' || c == '-' || c == '*' || c == '/');
  if let Some(idx) = op_idx {
    if idx == 0 {
      return Ok(Expression::Symbol(s.to_string()));
    }
    let lhs = parse_expr(s[..idx].trim())?;
    let rhs = parse_expr(s[idx + 1..].trim())?;
    match s[idx..].chars().next() {
      Some('+') => Ok(Expression::Add(Box::new(lhs), Box::new(rhs))),
      Some('-') => Ok(Expression::Sub(Box::new(lhs), Box::new(rhs))),
      Some('*') => Ok(Expression::Mul(Box::new(lhs), Box::new(rhs))),
      Some('/') => Ok(Expression::Div(Box::new(lhs), Box::new(rhs))),
      _ => Ok(Expression::Symbol(s.to_string())),
    }
  } else {
    Ok(Expression::Symbol(s.to_string()))
  }
}

/// Convenience helper: parse `input` and execute it immediately against `host`.
///
/// Equivalent to:
/// ```ignore
/// let script = parse_bbs_script(input)?;
/// BbsEngine::new(host).execute(&script)
/// ```
pub fn run_bbs_script(host: Arc<Host>, input: &str) -> Result<(), Box<dyn std::error::Error>> {
  let script = parse_bbs_script(input)?;
  let mut engine = BbsEngine::new(host);
  engine.execute(&script)
}

// ── Completion and Mock helpers ────────────────────────────────────

/// All valid BBS command keywords.
pub static BBS_KEYWORDS: &[&str] = &[
  "process", "scan", "write", "freeze", "unfreeze",
  "hook", "hook_patch", "hook_detour",
  "enable", "disable", "timer", "if", "end",
  "label", "jmp", "call", "alloc", "dealloc",
  "nop", "return", "allocations", "free_allocations",
  "list_hooks", "set_register",
  "pause", "resume", "terminate", "step_in", "step_over", "step_out",
  "read", "read_str", "read_string",
  "symbol", "symbols", "set_symbol", "remove_symbol",
  "modules", "maps", "processes",
  "disasm", "hwbp", "refresh_maps",
  "overlay_show", "overlay_hide", "overlay_info",
  "trace", "file_id",
];

/// BBS builtin scan functions.
pub static BBS_BUILTINS: &[&str] = &[
  "scan_u8", "scan_u16", "scan_u32", "scan_u64",
  "scan_f32", "scan_f64", "scan_aob", "scan_string",
];

/// BBS type names.
pub static BBS_TYPES: &[&str] = &[
  "u8", "u16", "u32", "u64", "f32", "f64",
  "byte", "word", "dword", "qword", "float", "double",
  "aob", "bytes", "str", "string",
];

/// Return completion suggestions for a given prefix.
pub fn bbs_completions(prefix: &str) -> Vec<String> {
  let mut results: Vec<String> = BBS_KEYWORDS.iter()
    .filter(|c| c.starts_with(prefix))
    .map(|c| c.to_string())
    .collect::<Vec<_>>();
  for b in BBS_BUILTINS {
    if b.starts_with(prefix) && !results.contains(&b.to_string()) {
      results.push(b.to_string());
    }
  }
  for t in BBS_TYPES {
    if t.starts_with(prefix) && !results.contains(&t.to_string()) {
      results.push(t.to_string());
    }
  }
  results
}

/// Generate a human-readable mock description of a BBS script (no side effects).
pub fn describe_bbs_script(script: &Script) -> String {
  let mut out = String::from("── BBS Mock Run ──\n\n");
  for cmd in &script.commands {
    out.push_str(&describe_bbs_cmd(cmd));
    out.push('\n');
  }
  out
}

/// Describe a single BBS expression as a human-readable string.
pub fn bbs_expr_str(expr: &Expression) -> String {
  match expr {
    Expression::Constant(v) => format!("{:#x}", v),
    Expression::Address(v) => format!("{:#x}", v),
    Expression::String(s) => format!("\"{}\"", s),
    Expression::Symbol(name) => name.clone(),
    Expression::Add(l, r) => format!("({} + {})", bbs_expr_str(l), bbs_expr_str(r)),
    Expression::Sub(l, r) => format!("({} - {})", bbs_expr_str(l), bbs_expr_str(r)),
    Expression::Mul(l, r) => format!("({} * {})", bbs_expr_str(l), bbs_expr_str(r)),
    Expression::Div(l, r) => format!("({} / {})", bbs_expr_str(l), bbs_expr_str(r)),
    Expression::ReadMem { addr, vt } => format!("[{:?}]{}", vt, bbs_expr_str(addr)),
    Expression::ReadReg(name) => format!("reg[{}]", name),
    Expression::Comparison { lhs, op, rhs } => {
      let op_str = match op {
        CompOp::Eq => "==",
        CompOp::Ne => "!=",
        CompOp::Lt => "<",
        CompOp::Gt => ">",
        CompOp::Le => "<=",
        CompOp::Ge => ">=",
      };
      format!("({} {} {})", bbs_expr_str(lhs), op_str, bbs_expr_str(rhs))
    }
  }
}

fn describe_bbs_cmd(cmd: &Command) -> String {
  match cmd {
    Command::Process(name) => format!("  attach to process \"{}\"", name),
    Command::Scan { name, pattern, vt } => format!("  scan \"{}\" for {:?} value {}", name, vt, pattern),
    Command::Write { address, value, vt } => format!("  write {:?} {} at address {}", vt, bbs_expr_str(value), bbs_expr_str(address)),
    Command::Freeze { address, value, vt } => format!("  freeze {:?} = {} at {}", vt, bbs_expr_str(value), bbs_expr_str(address)),
    Command::Unfreeze(name) => format!("  unfreeze \"{}\"", name),
    Command::Hook { address } => format!("  place breakpoint at {}", bbs_expr_str(address)),
    Command::HookPatch { name, address, .. } => format!("  place patch hook \"{}\" at {}", name, bbs_expr_str(address)),
    Command::HookDetour { name, address, .. } => format!("  place detour hook \"{}\" at {}", name, bbs_expr_str(address)),
    Command::Return => "  return".into(),
    Command::Enable(name) => format!("  enable hook \"{}\"", name),
    Command::Disable(name) => format!("  disable hook \"{}\"", name),
    Command::Timer { interval_ms, body } => format!("  timer every {}ms ({} commands)", interval_ms, body.len()),
    Command::If { condition, body } => format!("  if {} ({} commands)", bbs_expr_str(condition), body.len()),
    Command::SetRegister { reg, value } => format!("  set register {} = {}", reg, bbs_expr_str(value)),
    Command::Label(name) => format!("  label \"{}\"", name),
    Command::Jump(target) => format!("  jump to \"{}\"", target),
    Command::Call(addr) => format!("  call {}", bbs_expr_str(addr)),
    Command::Alloc { name, size } => format!("  allocate {} bytes as \"{}\"", size, name),
    Command::Dealloc(name) => format!("  deallocate \"{}\"", name),
    Command::ListAllocations => "  list allocations".into(),
    Command::FreeAllocations => "  free all allocations".into(),
    Command::ListHooks => "  list hooks".into(),
    Command::Pause => "  pause".into(),
    Command::Resume => "  resume".into(),
    Command::Terminate => "  terminate".into(),
    Command::Step { over: true } => "  step over".into(),
    Command::Step { over: false } => "  step in".into(),
    Command::StepOut => "  step out".into(),
    Command::Read { name, address, vt } => format!("  read {:?} \"{}\" from {}", vt, name, bbs_expr_str(address)),
    Command::ReadString { name, address, len } => format!("  read string \"{}\" ({} bytes) from {}", name, len, bbs_expr_str(address)),
    Command::ShowSymbol(name) => format!("  show symbol \"{}\"", name),
    Command::SetSymbol { name, value } => format!("  set symbol \"{}\" = {}", name, bbs_expr_str(value)),
    Command::RemoveSymbol(name) => format!("  remove symbol \"{}\"", name),
    Command::ListSymbols => "  list symbols".into(),
    Command::ListModules => "  list modules".into(),
    Command::ListMaps => "  list memory regions".into(),
    Command::ListProcesses => "  list processes".into(),
    Command::Disasm { address, count } => format!("  disassemble {} instructions at {}", count, bbs_expr_str(address)),
    Command::HwBp { address, size, cond } => format!("  hardware breakpoint ({} byte, {}) at {}", size, cond, bbs_expr_str(address)),
    Command::RefreshMaps => "  refresh memory maps".into(),
    Command::OverlayShow => "  show overlay".into(),
    Command::OverlayHide => "  hide overlay".into(),
    Command::OverlayInfo => "  overlay info".into(),
    Command::Trace { steps } => format!("  trace {} steps", steps),
    Command::FileId(path) => format!("  file id for \"{}\"", path),
    Command::Nop => "  nop".into(),
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn assert_cmd_eq(parsed: &Command, expected: &str) {
    let s = format!("{:?}", parsed);
    assert!(s.starts_with(expected), "\ngot:      {}\nexpected: {}", s, expected);
  }

  #[test]
  fn parse_process() {
    let s = parse_bbs_script(r#"process "target.exe""#).unwrap();
    assert_cmd_eq(&s.commands[0], "Process(\"target.exe\")");
  }

  #[test]
  fn parse_scan() {
    let s = parse_bbs_script("scan score 100").unwrap();
    assert_cmd_eq(&s.commands[0], "Scan { name: \"score\", pattern: \"100\", vt: Bit32");
  }

  #[test]
  fn parse_scan_aob() {
    let s = parse_bbs_script(r#"scan_aob pattern "90 ?? 91 ?? 93""#).unwrap();
    assert_cmd_eq(&s.commands[0], "Scan { name: \"pattern\", pattern: \"90 ?? 91 ?? 93\", vt: ByteArray");
  }

  #[test]
  fn parse_scan_str() {
    let s = parse_bbs_script(r#"scan_str greeting "hello""#).unwrap();
    assert_cmd_eq(&s.commands[0], "Scan { name: \"greeting\", pattern: \"hello\", vt: Str");
  }

  #[test]
  fn parse_write() {
    let s = parse_bbs_script("write 0x7f123456 9999").unwrap();
    assert_cmd_eq(&s.commands[0], "Write { address: Constant(2131899478), value: Constant(9999), vt: Bit32");
  }

  #[test]
  fn parse_write_u64() {
    let s = parse_bbs_script("write_u64 score 0x100").unwrap();
    assert_cmd_eq(&s.commands[0], "Write { address: Symbol(\"score\"), value: Constant(256), vt: Bit64");
  }

  #[test]
  fn parse_freeze() {
    let s = parse_bbs_script("freeze score 100").unwrap();
    assert_cmd_eq(&s.commands[0], "Freeze { address: Symbol(\"score\"), value: Constant(100), vt: Bit32");
  }

  #[test]
  fn parse_alloc_dealloc() {
    let s = parse_bbs_script("alloc buffer 0x1000\ndealloc buffer").unwrap();
    assert_cmd_eq(&s.commands[0], "Alloc { name: \"buffer\", size: 4096 }");
    assert_cmd_eq(&s.commands[1], "Dealloc(\"buffer\")");
  }

  #[test]
  fn parse_allocations() {
    let s = parse_bbs_script("allocations\nfree_allocations").unwrap();
    assert_cmd_eq(&s.commands[0], "ListAllocations");
    assert_cmd_eq(&s.commands[1], "FreeAllocations");
  }

  #[test]
  fn parse_hook() {
    let s = parse_bbs_script("hook 0xdeadbeef").unwrap();
    assert_cmd_eq(&s.commands[0], "Hook { address: Constant(3735928559) }");
  }

  #[test]
  fn parse_set_register() {
    let s = parse_bbs_script("rax = 0x1234").unwrap();
    assert_cmd_eq(&s.commands[0], "SetRegister { reg: \"rax\", value: Constant(4660) }");
  }

  #[test]
  fn parse_label_and_jump() {
    let s = parse_bbs_script("label loop\njmp loop").unwrap();
    assert_cmd_eq(&s.commands[0], "Label(\"loop\")");
    assert_cmd_eq(&s.commands[1], "Jump(\"loop\")");
  }

  #[test]
  fn parse_timer_block() {
    let input = "timer 1000ms\n  write addr 0\nend";
    let s = parse_bbs_script(input).unwrap();
    assert_cmd_eq(
      &s.commands[0],
      "Timer { interval_ms: 1000, body: [Write { address: Symbol(\"addr\"), value: Constant(0), vt: Bit32",
    );
  }

  #[test]
  fn parse_if_block() {
    let input = "if score == 100\n  write addr 1\nend";
    let s = parse_bbs_script(input).unwrap();
    if let Command::If { condition: _, body } = &s.commands[0] {
      assert_eq!(body.len(), 1);
      assert_cmd_eq(&body[0], "Write { address: Symbol(\"addr\"), value: Constant(1), vt: Bit32");
    } else {
      panic!("Expected If command");
    }
  }

  #[test]
  fn parse_comments_are_ignored() {
    let input = "// this is a comment\nnop\n// another comment\nreturn";
    let s = parse_bbs_script(input).unwrap();
    assert_eq!(s.commands.len(), 2);
    assert_cmd_eq(&s.commands[0], "Nop");
    assert_cmd_eq(&s.commands[1], "Return");
  }

  #[test]
  fn parse_expression_arithmetic() {
    let s = parse_bbs_script("write score score + 0x10").unwrap();
    if let Command::Write { value, .. } = &s.commands[0] {
      assert!(matches!(value, Expression::Add(..)));
    } else {
      panic!("Expected Write with Add expression");
    }
  }

  #[test]
  fn parse_expression_symbol() {
    let s = parse_bbs_script("write score my_var").unwrap();
    if let Command::Write { value, .. } = &s.commands[0] {
      assert!(matches!(value, Expression::Symbol(n) if n == "my_var"));
    } else {
      panic!("Expected Write with Symbol expression");
    }
  }

  #[test]
  fn parse_empty_script() {
    let s = parse_bbs_script("").unwrap();
    assert!(s.commands.is_empty());
  }

  #[test]
  fn parse_nop() {
    let s = parse_bbs_script("nop").unwrap();
    assert_cmd_eq(&s.commands[0], "Nop");
  }

  #[test]
  fn parse_return() {
    let s = parse_bbs_script("return").unwrap();
    assert_cmd_eq(&s.commands[0], "Return");
  }

  #[test]
  fn parse_enable_disable() {
    let s = parse_bbs_script("enable myhook\ndisable myhook").unwrap();
    assert_cmd_eq(&s.commands[0], r#"Enable("myhook")"#);
    assert_cmd_eq(&s.commands[1], r#"Disable("myhook")"#);
  }

  #[test]
  fn parse_hook_patch() {
    let s = parse_bbs_script(r#"hook_patch myhook 0x400000 "mov rax, 0; ret""#).unwrap();
    assert_cmd_eq(
      &s.commands[0],
      r#"HookPatch { name: "myhook", address: Constant(4194304), assembly: "mov rax, 0; ret" }"#,
    );
  }

  #[test]
  fn parse_hook_detour() {
    let s = parse_bbs_script(r#"hook_detour myhook score "push rbx; mov rax, 5; pop rbx""#).unwrap();
    if let Command::HookDetour { name, address: _, assembly } = &s.commands[0] {
      assert_eq!(name, "myhook");
      assert_eq!(assembly, "push rbx; mov rax, 5; pop rbx");
    } else {
      panic!("Expected HookDetour");
    }
  }

  #[test]
  fn parse_list_hooks() {
    let s = parse_bbs_script("list_hooks").unwrap();
    assert_cmd_eq(&s.commands[0], "ListHooks");
  }

  #[test]
  fn parse_process_control() {
    let s = parse_bbs_script("pause\nresume\nterminate\nstep_in\nstep_over\nstep_out").unwrap();
    assert_cmd_eq(&s.commands[0], "Pause");
    assert_cmd_eq(&s.commands[1], "Resume");
    assert_cmd_eq(&s.commands[2], "Terminate");
    assert_cmd_eq(&s.commands[3], "Step { over: false }");
    assert_cmd_eq(&s.commands[4], "Step { over: true }");
    assert_cmd_eq(&s.commands[5], "StepOut");
  }

  #[test]
  fn parse_read_binds_a_symbol() {
    let s = parse_bbs_script("read score 0x400000 u32").unwrap();
    assert_cmd_eq(&s.commands[0], "Read { name: \"score\", address: Constant(4194304), vt: Bit32");
    // Type defaults to u32 when omitted.
    let s = parse_bbs_script("read hp 0x1000").unwrap();
    assert_cmd_eq(&s.commands[0], "Read { name: \"hp\", address: Constant(4096), vt: Bit32");
  }

  #[test]
  fn parse_symbols_and_introspection() {
    let s = parse_bbs_script(
      "set_symbol base 0x400000\nsymbol base\nsymbols\nremove_symbol base\nmodules\nmaps\nprocesses",
    )
    .unwrap();
    assert_cmd_eq(&s.commands[0], "SetSymbol { name: \"base\", value: Constant(4194304) }");
    assert_cmd_eq(&s.commands[1], "ShowSymbol(\"base\")");
    assert_cmd_eq(&s.commands[2], "ListSymbols");
    assert_cmd_eq(&s.commands[3], "RemoveSymbol(\"base\")");
    assert_cmd_eq(&s.commands[4], "ListModules");
    assert_cmd_eq(&s.commands[5], "ListMaps");
    assert_cmd_eq(&s.commands[6], "ListProcesses");
  }

  #[test]
  fn parse_disasm_hwbp_and_misc() {
    let s = parse_bbs_script(
      "disasm 0x400000 8\nhwbp 0x400000 4 write\nrefresh_maps\noverlay_show\noverlay_hide\noverlay_info\ntrace 500\nfile_id \"/bin/ls\"",
    )
    .unwrap();
    assert_cmd_eq(&s.commands[0], "Disasm { address: Constant(4194304), count: 8 }");
    assert_cmd_eq(&s.commands[1], "HwBp { address: Constant(4194304), size: 4, cond: \"write\" }");
    assert_cmd_eq(&s.commands[2], "RefreshMaps");
    assert_cmd_eq(&s.commands[3], "OverlayShow");
    assert_cmd_eq(&s.commands[4], "OverlayHide");
    assert_cmd_eq(&s.commands[5], "OverlayInfo");
    assert_cmd_eq(&s.commands[6], "Trace { steps: 500 }");
    assert_cmd_eq(&s.commands[7], "FileId(\"/bin/ls\")");
  }

  #[test]
  fn every_keyword_parses_as_a_command() {
    // Guard against a keyword being added to the completion list without a
    // matching parser arm (or vice versa).  Every keyword that stands alone
    // must produce exactly one command.
    for kw in BBS_KEYWORDS {
      // These are block openers/markers or take mandatory arguments and are
      // covered by their own tests; skip the ones that need operands.
      if matches!(
        *kw,
        "if" | "end" | "label" | "jmp" | "call" | "timer"
      ) {
        continue;
      }
      let minimal = match *kw {
        "process" => "process \"x\"",
        "scan" => "scan n 1",
        "write" => "write 0x0 0x1",
        "freeze" => "freeze 0x0 0x1",
        "unfreeze" => "unfreeze n",
        "hook" => "hook 0x0",
        "hook_patch" => "hook_patch n 0x0 \"nop\"",
        "hook_detour" => "hook_detour n 0x0 \"nop\"",
        "enable" => "enable n",
        "disable" => "disable n",
        "alloc" => "alloc n 16",
        "dealloc" => "dealloc n",
        "set_register" => "set_register rax 1",
        "read" => "read n 0x0",
        "read_str" | "read_string" => "read_str n 0x0",
        "set_symbol" => "set_symbol n 0x0",
        "remove_symbol" => "remove_symbol n",
        "symbol" => "symbol n",
        "disasm" => "disasm 0x0",
        "hwbp" => "hwbp 0x0",
        "trace" => "trace 1",
        "file_id" => "file_id \"/x\"",
        other => other,
      };
      let script = parse_bbs_script(minimal)
        .unwrap_or_else(|e| panic!("keyword {:?} failed to parse as {:?}: {}", kw, minimal, e));
      assert!(
        !script.commands.is_empty(),
        "keyword {:?} parsed to no command",
        kw
      );
    }
  }

  #[test]
  fn every_builtin_parses_as_a_command() {
    // `BBS_BUILTINS` drives completion; every entry must be a real command.
    for b in BBS_BUILTINS {
      let minimal = format!("{} name 1", b);
      let script = parse_bbs_script(&minimal)
        .unwrap_or_else(|e| panic!("builtin {:?} failed to parse as {:?}: {}", b, minimal, e));
      assert!(
        !script.commands.is_empty(),
        "builtin {:?} parsed to no command",
        b
      );
    }
  }
}
