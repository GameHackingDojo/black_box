use crate::api::{Host, HostApi};
use std::io::Write;
use std::sync::Arc;

/// A single command in the CE Auto Assembler script AST.
#[derive(Debug, Clone)]
pub enum CeCommand {
  /// `label(name)` — declare a symbol at the current code position.
  Label(String),
  /// `alloc(name, size[, preferredRegion])` — allocate memory.
  Alloc { name: String, size: usize, preferred_region: Option<String> },
  /// `dealloc(name)` — deallocate previously allocated memory.
  Dealloc(String),
  /// `globalAlloc(name, size)` — allocate memory shared across scripts.
  GlobalAlloc { name: String, size: usize },
  /// `fullAccess(address, size)` — set page protection to RWX.
  FullAccess { address: u64, size: usize },
  /// `registerSymbol(name)` — add a user-defined symbol.
  RegisterSymbol(String),
  /// `unregisterSymbol(name)` — remove a user-defined symbol.
  UnregisterSymbol(String),
  /// `define(name, text)` — preprocessor text substitution.
  Define(String, String),
  /// `defineBytes(name, "hex_bytes")` — label pointing to raw bytes.
  DefineBytes { name: String, bytes: Vec<u8> },
  /// `align(size)` — align next code/data.
  Align(usize),
  /// `createThread(address)` — spawn a thread at address.
  CreateThread(u64),
  /// `createThreadAndWait(address)` — spawn thread and wait for completion.
  CreateThreadAndWait(u64),
  /// `loadLibrary(path)` — inject a DLL.
  LoadLibrary(String),
  /// `loadBinary(address, path)` — load a binary file into memory.
  LoadBinary { address: u64, path: String },
  /// `readmem(name, size)` — read memory into the script.
  ReadMem { name: String, size: usize },
  /// `reassemble(name)` — write the assembled code at the label.
  Reassemble { name: String },
  /// `aobScan(name, "AA BB ?? DD")` — scan entire memory for byte pattern.
  AobScan { name: String, pattern: String },
  /// `aobScanModule(name, "module.dll", "AA BB ?? DD")` — scan a module.
  AobScanModule { name: String, module: String, pattern: String },
  /// `aobScanRegion(name, start, stop, "AA BB ?? DD")` — scan a memory range.
  AobScanRegion { name: String, start: u64, stop: u64, pattern: String },
  /// `aobScanRegionModule(name, start, stop, module, "AA BB ?? DD")` — scan
  /// a specific module within a given address range.
  AobScanRegionModule { name: String, start: u64, stop: u64, module: String, pattern: String },
  /// `assert(address, "AA BB CC")` — verify memory matches expected bytes.
  Assert { address: u64, bytes: Vec<u8> },
  /// `include(path)` — include another script file.
  Include(String),
  /// `{$STRICT}` — enable strict mode.
  Strict,
  /// `{$TRY}` / `{$EXCEPT}` — try-except block.
  TryExcept { body: Vec<CeCommand>, handler: Vec<CeCommand> },
  /// `write(address, value, type)` — typed memory write.
  Write { address: u64, value: u64, vt: common::VType },
  /// `freeze(address, value, type)` — freeze a value.
  Freeze { address: u64, value: u64, vt: common::VType },
  /// `label+N:` — label definition with optional offset.
  LabelDef { name: String, offset: i64 },
  /// `db hex_bytes` — declare raw bytes.
  DataBytes(Vec<u8>),
  /// `dw value` — declare word (16-bit).
  DataWord(u16),
  /// `dd value` — declare dword (32-bit).
  DataDword(u32),
  /// `dq value` — declare qword (64-bit).
  DataQword(u64),
  /// Raw assembly line (pass-through comment).
  Assembly(String),
  /// Section marker: [ENABLE] or [DISABLE].
  Section(String),
  /// Comment line.
  Comment(String),
  /// No operation.
  Nop,
}

/// A parsed CE script.
#[derive(Debug, Clone, Default)]
pub struct CeScript {
  pub commands: Vec<CeCommand>,
  pub defines: std::collections::HashMap<String, String>,
}

/// A pending operation buffered during forward-reference resolution.
enum PendingOp {
  /// Assembly line to assemble on flush, plus pre-assembled bytes (for size tracking).
  PreAsmLine(String, Vec<u8>),
  /// Gap for an unresolved deferred entry (estimated size).
  DeferredGap(usize),
  /// Raw data bytes.
  Data(Vec<u8>),
  DataWord(u16),
  DataDword(u32),
  DataQword(u64),
  /// Label definition — position is relative to the pending buffer.
  LabelDef { name: String, offset: i64 },
  /// Assembly line to write at an absolute address (outside the pending
  /// cave region — e.g. the hook `jmp newmem`) on flush.  Buffered so the
  /// hook is installed only AFTER the cave content has been written; a
  /// running target must never execute a hook into a half-built cave.
  WriteAsmAt(u64, String),
  /// Raw bytes to write at an absolute address (outside the pending cave
  /// region) on flush, ordered after the cave content.
  WriteDataAt(u64, Vec<u8>),
}

fn hex_bytes(bytes: &[u8]) -> String {
  bytes.iter().map(|b| format!("{:02x}", b)).collect::<Vec<_>>().join(" ")
}

/// Runtime executor for CE Auto Assembler scripts.
pub struct CeEngine {
  host: Arc<Host>,
  symbols: std::collections::HashMap<String, u64>,
  /// Names with a real address (from alloc, aobscan, etc.) not placeholder labels.
  known_addresses: std::collections::HashSet<String>,
  frozen: std::collections::HashMap<String, (usize, Vec<u8>)>,
  allocations: std::collections::HashMap<String, (u64, usize)>,
  defined_bytes: std::collections::HashMap<String, Vec<u8>>,
  /// Current assembly cursor — next instruction/data is written here.
  cursor: u64,
  strict: bool,
  /// Names defined via LabelDef in the current script (for forward references).
  label_defs: std::collections::HashSet<String>,
  /// Names that appear in an `alloc` command (pre-scanned).  These labels
  /// must have their entry in `known_addresses` (i.e. `alloc` must have
  /// already run) before forward-references are considered resolved.
  alloc_labels: std::collections::HashSet<String>,
  /// Assembly instructions deferred due to forward references:
  /// (cursor_at_call, resolved_assembly_line, original_line, estimated_size)
  deferred_assemblies: Vec<(u64, String, String, u64)>,
  /// Buffered ops accumulated while deferred_assemblies is non-empty.
  pending_ops: Vec<PendingOp>,
  /// Cursor position when the first deferred entry was created.
  pending_origin: u64,
  /// Virtual offset from pending_origin during buffering (cursor is NOT
  /// advanced during pending mode; virtual_offset tracks the layout instead).
  virtual_offset: u64,
  /// What the enable side overwrote outside its own caves, so the disable side
  /// can undo the patch by its actual extent rather than the script's guess.
  patch_journal: PatchJournal,
  /// Addresses the script copied out into one of its own caves, and how much it
  /// copied: the extent it *meant* to replace, which is what the patch is then
  /// measured against.
  intended_replaces: std::collections::HashMap<u64, usize>,
}

/// The bytes an ENABLE run overwrote in memory the engine does not own, kept so
/// the matching DISABLE can put them back exactly.
///
/// A code patch is measured in instructions, and the only trustworthy record of
/// how many instructions it covered is the bytes it replaced -- not the number
/// the script worked out in advance. A jump into a cave the allocator placed out
/// of short-jump range cannot be encoded in five bytes, so the assembler grows
/// it to a fourteen-byte absolute form; a script that saved twelve bytes and
/// restores twelve then leaves the rest of its own patch sitting in the target's
/// code, to be decoded as instructions the next time that path runs. And while
/// the patch is live, the code the script meant to replace is *gone*, so the
/// return lands wherever the padding happened to end rather than on the
/// instruction after the ones that were replaced.
///
/// So the engine keeps what it overwrote, and a restore comes from here. That is
/// the actual inverse of the patch, which is the one thing the script's
/// arithmetic cannot be.
#[derive(Debug, Default)]
struct PatchJournal {
  /// Address -> the byte that was there before, for every byte this engine has
  /// overwritten in memory it does not own. Ordered, so the region covering an
  /// address is a walk rather than a search.
  saved: std::collections::BTreeMap<u64, u8>,
}

impl PatchJournal {
  /// Remember `before` as the content of `[start, start + before.len())`.
  ///
  /// Bytes already recorded win. A second write over a region the enable has
  /// already patched must not file the *patched* bytes as the originals, or the
  /// restore would faithfully put the patch back.
  fn record(&mut self, start: u64, before: &[u8]) {
    for (i, b) in before.iter().enumerate() {
      self.saved.entry(start + i as u64).or_insert(*b);
    }
  }

  /// Take the saved bytes covering `addr`, if this journal has them.
  ///
  /// Returns where the region starts and the saved bytes from there, so the
  /// caller can write back everything the enable clobbered rather than the
  /// number of bytes the script asked for. Taking removes them: a restore is
  /// the last thing that happens to a patch, and running it twice should not
  /// write a second time.
  fn take_restore(&mut self, addr: u64) -> Option<(u64, Vec<u8>)> {
    // The nearest saved byte at or below `addr` is in the only region that could
    // cover it -- and may be in the *middle* of it, if the script's label points
    // into the middle of its own patch -- so the region is walked out to both
    // ends from there.
    let mut start = *self.saved.range(..=addr).next_back()?.0;
    while let Some((&prev, _)) = self.saved.range(..start).next_back() {
      if prev + 1 != start {
        break;
      }
      start = prev;
    }
    let mut end = start;
    while let Some((&next, _)) = self.saved.range(end.saturating_add(1)..).next() {
      if next != end + 1 {
        break;
      }
      end = next;
    }
    if end < addr {
      // `addr` is not covered: the byte below it ends an earlier region and
      // nothing between the two is ours to restore.
      return None;
    }
    let bytes = (start..=end)
      .map(|a| self.saved.remove(&a).expect("address came from the map"))
      .collect();
    Some((start, bytes))
  }

  /// The recorded regions as `(start, len)` in address order, which is the
  /// shape a report wants: how much code was replaced, and where.
  ///
  /// Read at the end of a run. After an enable this is the live patch, and more
  /// to the point its *real* size -- the number a script's padding has to guess
  /// and cannot know. After a disable, anything still listed is code the script
  /// left patched with nothing left to take it back.
  fn regions(&self) -> Vec<(u64, usize)> {
    let mut out: Vec<(u64, usize)> = Vec::new();
    let mut addrs: Vec<u64> = self.saved.keys().copied().collect();
    addrs.sort_unstable();
    for addr in addrs {
      match out.last_mut() {
        Some(last) if last.0 + last.1 as u64 == addr => last.1 += 1,
        _ => out.push((addr, 1)),
      }
    }
    out
  }
}

/// Known x86-64 register names that must not be substituted in assembly.
const REGISTERS_64: &[&str] = &[
  "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
  "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
  "eax", "ebx", "ecx", "edx", "esi", "edi", "ebp", "esp",
  "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d",
  "ax", "bx", "cx", "dx", "si", "di", "bp", "sp",
  "r8w", "r9w", "r10w", "r11w", "r12w", "r13w", "r14w", "r15w",
  "al", "bl", "cl", "dl", "sil", "dil", "bpl", "spl",
  "r8b", "r9b", "r10b", "r11b", "r12b", "r13b", "r14b", "r15b",
  "ah", "bh", "ch", "dh",
  "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
  "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
  "rip",
];

impl CeEngine {
  pub fn new(host: Arc<Host>) -> Self {
    Self {
      host,
      symbols: std::collections::HashMap::new(),
      known_addresses: std::collections::HashSet::new(),
      frozen: std::collections::HashMap::new(),
      allocations: std::collections::HashMap::new(),
      defined_bytes: std::collections::HashMap::new(),
      cursor: 0,
      strict: false,
      label_defs: std::collections::HashSet::new(),
      alloc_labels: std::collections::HashSet::new(),
      deferred_assemblies: Vec::new(),
      pending_ops: Vec::new(),
      pending_origin: 0,
      virtual_offset: 0,
      patch_journal: PatchJournal::default(),
      intended_replaces: std::collections::HashMap::new(),
    }
  }

  /// Collect LabelDef and Alloc names so we can detect forward references.
  fn collect_labels(&mut self, commands: &[CeCommand]) {
    for cmd in commands {
      match cmd {
        CeCommand::LabelDef { name, .. } => {
          self.label_defs.insert(name.clone());
        }
        CeCommand::Alloc { name, .. } | CeCommand::GlobalAlloc { name, .. } => {
          self.alloc_labels.insert(name.clone());
        }
        _ => {}
      }
    }
  }

  /// Resolve ALL deferred entries and flush ALL pending ops in one pass
  /// from `pending_origin` using the virtual-offset layout.
  /// Only called when all deferred entries are resolvable.  Every buffered
  /// assembly line is re-assembled at its final position so relative
  /// offsets (jumps, calls) are correct.
  fn flush_all(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    let bitness = dbg::process_bitness(&self.host.process()).ok().unwrap_or(64);

    // --- Pass 1: assemble all deferred entries with current symbols ---
    // to determine exact sizes (don't write anything yet).
    let deferred: Vec<_> = self.deferred_assemblies.drain(..).collect();
    // (cursor_at, original_line, assembled_bytes)
    let mut deferred_states: Vec<(u64, String, Vec<u8>)> = Vec::new();

    for (cursor_at, _resolved, original, _est_size) in &deferred {
      let cursor_at = *cursor_at;
      let original = original.clone();
      let prepd = if bitness == 32 {
        Self::map_64bit_regs_to_32bit_regs(&original)
      } else {
        original.clone()
      };
      let re_resolved = self.resolve_asm_symbols(&prepd);
      let hex_asm = Self::ensure_hex_prefix(&re_resolved);
      let bytes = match self.host.assemble(&hex_asm, cursor_at) {
        Ok(b) => b,
        Err(e1) => {
          match self.try_encode_mov_mem_with_hex_address(&re_resolved, cursor_at) {
            Ok(b) => b,
            Err(_) => {
              eprintln!("[asm] ERROR: fallback also failed for: {}", re_resolved);
              return Err(e1);
            }
          }
        }
      };
      println!(
        "[size] deferred {} → {} bytes at 0x{:x}",
        original, bytes.len(), cursor_at
      );
      eprintln!(
        "[size] deferred {} → {} bytes at 0x{:x}",
        original, bytes.len(), cursor_at
      );
      std::io::stdout().flush().ok();
      deferred_states.push((cursor_at, original, bytes));
    }

    let ops: Vec<_> = self.pending_ops.drain(..).collect();

    // --- Convergence loop: compact layout, update symbols, re-assemble, repeat ---
    // until all deferred-instruction sizes stabilise.  Sizes only shrink (as
    // labels move closer due to prior compaction), so convergence is fast and
    // guaranteed (finite number of encoding sizes).
    // DeferredGap ops and deferred_states entries are in 1:1 order.
    for _iter in 0..4 {
      let mut compacted_offset = 0u64;
      let mut di = 0usize;
      for op in &ops {
        let write_pos = self.pending_origin + compacted_offset;
        match op {
          PendingOp::DeferredGap(_) => {
            if let Some(d) = deferred_states.get_mut(di) {
              d.0 = write_pos; // update cursor_at to compacted position
              compacted_offset += d.2.len() as u64;
              di += 1;
            }
          }
          PendingOp::PreAsmLine(_, pre) => {
            compacted_offset += pre.len() as u64;
          }
          PendingOp::Data(bytes) => {
            compacted_offset += bytes.len() as u64;
          }
          PendingOp::DataWord(_) => compacted_offset += 2,
          PendingOp::DataDword(_) => compacted_offset += 4,
          PendingOp::DataQword(_) => compacted_offset += 8,
          PendingOp::LabelDef { name, offset: off } => {
            let pos = write_pos.wrapping_add(*off as u64);
            if pos != 0 {
              self.symbols.insert(name.clone(), pos);
            }
          }
          PendingOp::WriteAsmAt(_, _) | PendingOp::WriteDataAt(_, _) => {
            // Absolute writes outside the cave region don't consume cave
            // space and don't affect the compacted layout.
          }
        }
      }

      // Re-assemble deferred entries with updated symbols
      let mut changed = false;
      for &mut (ref _cursor_at, ref original, ref mut bytes) in &mut deferred_states {
        let prepd = if bitness == 32 {
          Self::map_64bit_regs_to_32bit_regs(original)
        } else {
          original.clone()
        };
        let re_resolved = self.resolve_asm_symbols(&prepd);
        let hex_asm = Self::ensure_hex_prefix(&re_resolved);
        let new_bytes = match self.host.assemble(&hex_asm, *_cursor_at) {
          Ok(b) => b,
          Err(e1) => {
            match self.try_encode_mov_mem_with_hex_address(&re_resolved, *_cursor_at) {
              Ok(b) => b,
              Err(_) => {
                eprintln!("[asm] ERROR: fallback also failed for: {}", re_resolved);
                return Err(e1);
              }
            }
          }
        };
        if new_bytes.len() != bytes.len() {
          changed = true;
        }
        *bytes = new_bytes;
      }

      if !changed {
        break;
      }
    }

    // --- Write pass: write everything at compacted positions (no NOPs) ---
    let mut compacted_offset = 0u64;
    let mut di = 0usize;
    for op in ops {
      let write_pos = self.pending_origin + compacted_offset;
      match op {
        PendingOp::DeferredGap(_) => {
          // Each DeferredGap corresponds 1:1 to a deferred_states entry at index di
          let (cursor_at, ref original, ref _cached_bytes) = deferred_states[di];
          // Re-assemble with fully-converged symbols at the compacted cursor_at
          let prepd = if bitness == 32 {
            Self::map_64bit_regs_to_32bit_regs(original)
          } else {
            original.clone()
          };
          let re_resolved = self.resolve_asm_symbols(&prepd);
          let hex_asm = Self::ensure_hex_prefix(&re_resolved);
          let bytes = match self.host.assemble(&hex_asm, cursor_at) {
            Ok(b) => b,
            Err(e1) => {
              match self.try_encode_mov_mem_with_hex_address(&re_resolved, cursor_at) {
                Ok(b) => b,
                Err(_) => {
                  eprintln!("[asm] ERROR: fallback also failed for: {}", re_resolved);
                  return Err(e1);
                }
              }
            }
          };
          self.write_patched(cursor_at, &bytes)?;
          eprintln!(
            "[asm] deferred {} → {} bytes at 0x{:x} [{}]",
            original,
            bytes.len(),
            cursor_at,
            hex_bytes(&bytes)
          );
          std::io::stdout().flush().ok();
          compacted_offset += bytes.len() as u64;
          di += 1;
        }
        PendingOp::PreAsmLine(asm_line, _preassembled) => {
          let hex_asm = Self::ensure_hex_prefix(&asm_line);
          let bytes = match self.host.assemble(&hex_asm, write_pos) {
            Ok(b) => b,
            Err(e1) => {
              match self.try_encode_mov_mem_with_hex_address(&asm_line, write_pos) {
                Ok(b) => b,
                Err(_) => {
                  eprintln!("[asm] ERROR: fallback also failed for: {}", asm_line);
                  return Err(e1);
                }
              }
            }
          };
          if !bytes.is_empty() {
            self.write_patched(write_pos, &bytes)?;
            eprintln!(
              "[asm] {} → {} bytes at 0x{:x} (flush) [{}]",
              asm_line,
              bytes.len(),
              write_pos,
              hex_bytes(&bytes)
            );
            std::io::stdout().flush().ok();
            compacted_offset += bytes.len() as u64;
          }
        }
        PendingOp::Data(bytes) => {
          if !bytes.is_empty() {
            self.write_patched(write_pos, bytes.as_slice())?;
            println!("[data] {} bytes at 0x{:x} (flush)", bytes.len(), write_pos);
            std::io::stdout().flush().ok();
          }
          compacted_offset += bytes.len() as u64;
        }
        PendingOp::DataWord(val) => {
          let bytes = val.to_ne_bytes();
          self.write_patched(write_pos, &bytes)?;
          println!("[data] dw 0x{:x} at 0x{:x} (flush)", val, write_pos);
          compacted_offset += 2;
        }
        PendingOp::DataDword(val) => {
          let bytes = val.to_ne_bytes();
          self.write_patched(write_pos, &bytes)?;
          println!("[data] dd 0x{:x} at 0x{:x} (flush)", val, write_pos);
          compacted_offset += 4;
        }
        PendingOp::DataQword(val) => {
          let bytes = val.to_ne_bytes();
          self.write_patched(write_pos, &bytes)?;
          println!("[data] dq 0x{:x} at 0x{:x} (flush)", val, write_pos);
          compacted_offset += 8;
        }
        PendingOp::LabelDef { name, offset: off } => {
          let pos = write_pos.wrapping_add(off as u64);
          if pos != 0 {
            self.symbols.insert(name.clone(), pos);
            println!("Label '{}' = 0x{:x} (flush)", name, pos);
            eprintln!("Label '{}' = 0x{:x} (flush)", name, pos);
            std::io::stdout().flush().ok();
          }
        }
        PendingOp::WriteAsmAt(addr, original) => {
          // Written here, AFTER all cave content, so the hook only becomes
          // live once the cave it jumps into is fully in place.
          let prepd = if bitness == 32 {
            Self::map_64bit_regs_to_32bit_regs(&original)
          } else {
            original.clone()
          };
          let re_resolved = self.resolve_asm_symbols(&prepd);
          let hex_asm = Self::ensure_hex_prefix(&re_resolved);
          let bytes = match self.host.assemble(&hex_asm, addr) {
            Ok(b) => b,
            Err(e1) => {
              match self.try_encode_mov_mem_with_hex_address(&re_resolved, addr) {
                Ok(b) => b,
                Err(_) => {
                  eprintln!("[asm] ERROR: fallback also failed for: {}", re_resolved);
                  return Err(e1);
                }
              }
            }
          };
          if !bytes.is_empty() {
            self.write_patched(addr, &bytes)?;
            eprintln!(
              "[asm] {} → {} bytes at 0x{:x} (flush, deferred-write) [{}]",
              original,
              bytes.len(),
              addr,
              hex_bytes(&bytes)
            );
            std::io::stdout().flush().ok();
          }
        }
        PendingOp::WriteDataAt(addr, bytes) => {
          if !bytes.is_empty() {
            self.write_patched(addr, bytes.as_slice())?;
            println!("[data] {} bytes at 0x{:x} (flush, deferred-write)", bytes.len(), addr);
            std::io::stdout().flush().ok();
          }
        }
      }
    }

    self.cursor = self.pending_origin + compacted_offset;
    self.pending_origin = 0;
    self.virtual_offset = 0;
    Ok(())
  }

  /// True when cursor is in the same code region as the deferred entries
  /// (within 64KB of the first deferred instruction's cursor).
  fn in_pending_region(&self) -> bool {
    if self.deferred_assemblies.is_empty() || self.pending_origin == 0 {
      return false;
    }
    let diff = if self.cursor > self.pending_origin { self.cursor - self.pending_origin } else { self.pending_origin - self.cursor };
    diff < 0x10000
  }

  /// Returns true when ALL deferred entries can now be resolved (their
  /// forward-referenced labels have known addresses).
  fn all_deferred_resolvable(&self) -> bool {
    if self.deferred_assemblies.is_empty() {
      return false;
    }
    self.deferred_assemblies
      .iter()
      .all(|(_, _, original, _)| !self.has_forward_ref(original))
  }

  /// Whether `[addr, addr + len)` lies inside a cave this engine allocated.
  ///
  /// The caves are the script's own scratch space: their contents are whatever
  /// the script put there, and journalling them would have every DISABLE put
  /// the script's own bytes back over the script's own cave.
  fn is_own_allocation(&self, addr: u64, len: usize) -> bool {
    let end = addr.saturating_add(len as u64);
    self
      .allocations
      .values()
      .any(|&(start, size)| addr < start.saturating_add(size as u64) && start < end)
  }

  /// Write assembled or scripted bytes to `addr`, recording what they replaced.
  ///
  /// Every code and data write a script makes outside its own caves goes through
  /// here. The journal has to see *all* of them to be worth anything, and no
  /// single call site can promise that: the size of an assembled patch is not
  /// knowable until the assembler has had it, and a patch can arrive as one
  /// instruction, as a jump plus its padding, or as a `db` line.
  ///
  /// Deliberately not used for the three writes that are not patches: the
  /// zeroing a `dealloc` does before unmapping a cave (a cave, and the cave is
  /// about to go away), the value writes of `write`/`freeze` (those change data,
  /// and the script puts data back by value), and the bytes a `readmem`
  /// restores -- that write *is* the un-patching, and journalling it would file
  /// the patch as the original and restore it in place of the code.
  fn write_patched(&mut self, addr: u64, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    if !bytes.is_empty() && !self.is_own_allocation(addr, bytes.len()) {
      // Read before writing, or the journal would file the patch as the
      // original -- which restores the patch on disable and leaves the target
      // patched with no way back.
      let before = self.host.read_bytes(addr as usize, bytes.len())?;
      self.patch_journal.record(addr, &before);
    }
    self.host.write_bytes(addr as usize, bytes)
  }

  /// Say so when the script's saved copy disagrees with what the journal
  /// recorded, and by how much.
  ///
  /// They are two independent accounts of the same original bytes -- one kept by
  /// the script in a cave, one kept by the engine as it wrote -- so a difference
  /// means something changed under the script between the two: the target patched
  /// itself, another script touched the same code, or the process was replaced.
  /// The journal wins either way, since it is the record of what was actually
  /// overwritten, but the disagreement is worth a line in the log.
  fn check_restore_matches(&self, source: &[u8], recorded: &[u8], skip: usize, name: &str) {
    let shared = source.len().min(recorded.len().saturating_sub(skip));
    if let Some(offset) = (0..shared).find(|&i| source[i] != recorded[skip + i]) {
      println!(
        "  ⚠ '{}' holds {:02x} where the patched code had {:02x} at +{:#x} — the code changed under this script since it was enabled",
        name,
        source[offset],
        recorded[skip + offset],
        offset
      );
      std::io::stdout().flush().ok();
    }
  }

  /// Bind an `aobScan*` result to `name`, or abort the script.
  ///
  /// A pattern that matches nothing is not a value the script can carry on from.
  /// The name stays whatever a `Label` left it -- 0 -- so every later `[name]`,
  /// `registersymbol` or jump resolves to the null page, and the writes that
  /// follow either fail there or land on top of whatever a previous activation
  /// patched at 0.  Reporting it is the only outcome that says the target was not
  /// touched the way the script asked, and it hands `execute` a reason to release
  /// the caves it already opened on the way here.
  fn bind_aob(
    &mut self,
    name: &str,
    addrs: &[usize],
    pattern: &str,
    searched: &str,
  ) -> Result<u64, Box<dyn std::error::Error>> {
    let addr = match aob_result(name, addrs, pattern, searched) {
      Ok(addr) => addr,
      Err(why) => {
        // Drop the placeholder, so nothing downstream can mistake it for an address.
        self.symbols.remove(name);
        self.host.remove_symbol(name);
        self.known_addresses.remove(name);
        return Err(why.into());
      }
    };
    self.symbols.insert(name.to_string(), addr);
    self.host.set_symbol(name, addr);
    self.known_addresses.insert(name.to_string());
    Ok(addr)
  }

  /// Release the caves this run opened, so a run that failed part-way does not
  /// leave a fresh hole in the target on every attempt after it.
  ///
  /// Only when the run wrote no patch of its own.  A cave is scratch space the
  /// script fills, but a patch is very often a jump into one, and unmapping a cave
  /// that a live jump points at turns a script which stopped early into a crash the
  /// next time anything calls into the patched code.  When a patch does exist the
  /// caves have to stay: `patch_journal` holds the target's original bytes, and that
  /// is what a disable uses to put them back.
  fn rollback_run_allocations(&mut self, already_open: &[String], reason: &str) {
    let mine: Vec<String> = self
      .allocations
      .keys()
      .filter(|k| !already_open.contains(k))
      .cloned()
      .collect();
    if mine.is_empty() {
      return;
    }
    // A failed disable has nothing to give back: its caves were opened by the enable,
    // which is what `already_open` holds.
    if !self.patch_journal.regions().is_empty() {
      println!(
        "[alloc] {} cave(s) kept: the target carries a patch, which may be a jump into one of them",
        mine.len()
      );
      return;
    }
    let mut freed = 0usize;
    for name in &mine {
      if let Some(&(addr, size)) = self.allocations.get(name) {
        match self.host.deallocate(addr, size) {
          Ok(()) => freed += size,
          Err(e) => println!("[alloc] could not release '{}' (0x{:x}): {}", name, addr, e),
        }
      }
      self.allocations.remove(name);
      self.host.remove_symbol(name);
    }
    println!(
      "[alloc] released {} cave(s), {} bytes, after the run failed: {}",
      mine.len(),
      freed,
      reason
    );
    std::io::stdout().flush().ok();
  }

  /// The command loop, split out so `execute` can undo it.
  fn run_commands(&mut self, script: &CeScript) -> Result<(), Box<dyn std::error::Error>> {
    for cmd in &script.commands {
      self.execute_cmd(cmd)?;
      // If all deferred entries are now resolvable, flush everything at once
      // from pending_origin using the virtual-offset layout.
      if self.all_deferred_resolvable() {
        self.flush_all()?;
      }
    }

    // If any still remain, report the first as an error
    if let Some((_, _, original, _)) = self.deferred_assemblies.first() {
      return Err(format!(
        "Forward reference could not be resolved for: {}",
        original
      )
      .into());
    }
    Ok(())
  }

  pub fn execute(&mut self, script: &CeScript) -> Result<(), Box<dyn std::error::Error>> {
    // Collect all label names so forward references can be deferred.
    self.collect_labels(&script.commands);

    let already_open: Vec<String> = self.allocations.keys().cloned().collect();
    if let Err(e) = self.run_commands(script) {
      self.rollback_run_allocations(&already_open, &e.to_string());
      return Err(e);
    }

    // Say what this run replaced, in bytes that were measured rather than
    // predicted. On an enable that is the patch now live; on a disable, anything
    // still on file is code the script did not put back.
    let regions = self.patch_journal.regions();
    for (start, len) in &regions {
      println!(
        "[patch] {} byte(s) replaced at {:#x}..{:#x}",
        len,
        start,
        start + *len as u64
      );
      // The dangerous direction is a patch that outgrew the instructions it was
      // meant to replace: the extra bytes are whatever followed, and while the
      // patch is live they are not instructions any more -- the code that comes
      // back from the cave lands past them, and any other path into them runs
      // them. It is reported here, while the target is still alive, because it is
      // not something a disable can put right.
      if let Some(&intended) = self.intended_replaces.get(start) {
        if len > &intended {
          println!(
            "  ⚠ the script replaced {} byte(s) at {:#x} but the patch covers {} — {} byte(s) beyond the replaced instructions now hold the patch",
            intended,
            start,
            len,
            len - intended
          );
        }
      }
    }
    if !regions.is_empty() {
      std::io::stdout().flush().ok();
    }
    Ok(())
  }

  /// Check if the given assembly line contains forward-referenced
  /// label names — identifiers that are defined later in the script.
  /// Must receive the ORIGINAL (pre-resolution) line so label names
  /// haven't yet been replaced with `0x0`.
  fn has_forward_ref(&self, line: &str) -> bool {
    let mut rest = line;
    while !rest.is_empty() {
      let start = rest.find(|c: char| c.is_alphanumeric() || c == '_');
      match start {
        None => break,
        Some(i) => {
          rest = &rest[i..];
          let end = rest
            .find(|c: char| !c.is_alphanumeric() && c != '_' && c != '#')
            .unwrap_or(rest.len());
          let ident = &rest[..end];
          rest = &rest[end..];
          if !REGISTERS_64.contains(&ident.to_lowercase().as_str())
            && self.label_defs.contains(ident)
          {
            let val = self.symbols.get(ident).copied().unwrap_or(0);
            if val == 0 {
              return true;
            }
            // If this label has an associated alloc (pre-scanned in
            // collect_labels), the placeholder value from LabelDef is
            // not final — wait until alloc has run and added it to
            // known_addresses.
            if self.alloc_labels.contains(ident)
              && !self.known_addresses.contains(ident)
            {
              return true;
            }
          }
        }
      }
    }
    false
  }

  /// Evaluate a CE address expression:
  /// - `0x1234` or `1234` → literal
  /// - `symbol` → symbol lookup
  /// - `symbol + N` or `symbol - N` → arithmetic
  /// - `"module.dll"+N` or `'module.dll'+N` → module+offset with quoted names
  fn eval_expression(&self, expr: &str) -> Result<u64, Box<dyn std::error::Error>> {
    let expr = expr.trim();
    if let Some(val) = parse_u64_arg(expr) {
      return Ok(val);
    }
    // Repeatedly peel trailing `+N` / `-N` suffixes so chained offsets like
    // `aob_instant_build + C + 3` (CE) resolve to base + 12 + 3.  Offsets
    // without a `0x` prefix fall back to CE-style bare hex (`C` → 12).
    let mut rest = expr.to_string();
    let mut total: i64 = 0;
    let mut peeled = false;
    loop {
      let trimmed = rest.trim_end();
      let mut split: Option<(usize, char)> = None;
      for (i, ch) in trimmed.char_indices().rev() {
        if ch == '+' || ch == '-' {
          split = Some((i, ch));
          break;
        }
      }
      let (i, ch) = match split {
        Some(s) => s,
        None => break,
      };
      let off_part = trimmed[i + 1..].trim();
      let off = match parse_u64_arg(off_part).or_else(|| parse_ce_offset_hex(off_part)) {
        Some(o) => o,
        None => break,
      };
      total = if ch == '+' {
        total.wrapping_add(off as i64)
      } else {
        total.wrapping_sub(off as i64)
      };
      rest = trimmed[..i].trim().to_string();
      peeled = true;
    }
    if peeled {
      let base_name = rest.trim_matches(|c: char| c == '"' || c == '\'');
      return Ok(self.resolve_symbol(base_name)?.wrapping_add_signed(total));
    }
    // Plain symbol (strip quotes if present)
    let stripped = expr.trim_matches(|c: char| c == '"' || c == '\'');
    self.resolve_symbol(stripped)
  }

  fn resolve_symbol(&self, name: &str) -> Result<u64, Box<dyn std::error::Error>> {
    if let Some(&addr) = self.symbols.get(name) {
      return Ok(addr);
    }
    if let Some(addr) = self.host.get_symbol(name) {
      return Ok(addr);
    }
    Err(format!("Symbol '{}' not found", name).into())
  }

  /// Return the known address for a name (from alloc/aobscan or persistent host),
  /// or `None` if the name is a placeholder label (value 0).
  #[allow(dead_code)]
  fn known_address_or_host(&self, name: &str) -> Option<u64> {
    if self.known_addresses.contains(name) {
      self.symbols.get(name).copied()
    } else if let Some(addr) = self.host.get_symbol(name) {
      if addr != 0 {
        Some(addr)
      } else {
        None
      }
    } else {
      None
    }
  }

  /// Replace `module_name+hex` references (e.g. `target.exe+635DB4`) with
  /// their resolved numeric addresses before standard symbol resolution.
  /// Also accepts quoted names for modules with spaces (e.g. `"proc.dll"+47F73`).
  fn resolve_module_refs(&self, line: &str) -> String {
    let mut out = String::new();
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0;
    while i < chars.len() {
      // Check for +HEX suffix after a candidate name and resolve if possible.
      let try_resolve = |candidate: &str, after: usize, out: &mut String| -> usize {
        if after < chars.len() && chars[after] == '+' {
          let mut hex_start = after + 1;
          // Accept an optional `0x`/`0X` prefix, as the display form emits.
          if hex_start + 1 < chars.len()
            && chars[hex_start] == '0'
            && (chars[hex_start + 1] == 'x' || chars[hex_start + 1] == 'X')
          {
            hex_start += 2;
          }
          let mut hex_end = hex_start;
          while hex_end < chars.len() && chars[hex_end].is_ascii_hexdigit() {
            hex_end += 1;
          }
          if hex_end > hex_start {
            let offset_str: String = chars[hex_start..hex_end].iter().collect();
            if let Ok(offset) = u64::from_str_radix(&offset_str, 16) {
              if let Some(mod_info) = (self.host).module_by_name(candidate) {
                let addr = (mod_info.address as u64).wrapping_add(offset);
                out.push_str(&format!("0x{:x}", addr));
                return hex_end;
              }
            }
          }
        }
        out.push_str(candidate);
        after
      };

      if chars[i] == '"' || chars[i] == '\'' {
        // Quoted module name: "proc.dll"+47F73
        let quote = chars[i];
        i += 1;
        let start = i;
        while i < chars.len() && chars[i] != quote {
          i += 1;
        }
        let candidate: String = chars[start..i].iter().collect();
        if i < chars.len() { i += 1; } // skip closing quote
        i = try_resolve(&candidate, i, &mut out);
      } else if chars[i].is_alphanumeric() {
        let start = i;
        while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '.') {
          i += 1;
        }
        let candidate: String = chars[start..i].iter().collect();
        i = try_resolve(&candidate, i, &mut out);
      } else {
        out.push(chars[i]);
        i += 1;
      }
    }
    out
  }

  /// Replace symbol names in an assembly line with their hex values.
  /// Registers and other identifiers are left untouched.
  fn resolve_asm_symbols(&self, line: &str) -> String {
    // Pre-process module references (target.exe+XXXXXX) before tokenization.
    let line = self.resolve_module_refs(line);
    let mut out = String::new();
    let mut rest = line.as_str();
    while !rest.is_empty() {
      let start = rest.find(|c: char| c.is_alphanumeric() || c == '_');
      match start {
        None => {
          out.push_str(rest);
          break;
        }
        Some(i) => {
          out.push_str(&rest[..i]);
          rest = &rest[i..];
          let end = rest
            .find(|c: char| !c.is_alphanumeric() && c != '_' && c != '#')
            .unwrap_or(rest.len());
          let ident = &rest[..end];
          rest = &rest[end..];
          if REGISTERS_64.contains(&ident.to_lowercase().as_str()) {
            out.push_str(ident);
          } else if let Some(&addr) = self.symbols.get(ident) {
            out.push_str(&format!("0x{:x}", addr));
          } else if let Some(addr) = self.host.get_symbol(ident) {
            out.push_str(&format!("0x{:x}", addr));
          } else {
            // Tokens that start with a digit (but not already 0x-prefixed)
            // are hex literals (e.g. 1B4, 635DB4). Our custom assembler's
            // parse_imm treats bare numbers as hex, so pass through as-is.
            out.push_str(ident);
          }
        }
      }
    }
    out
  }

  /// Extract the hex address from a `[0x<hex>]` displacement-only memory operand.
  /// Also handles `[0x<hex>+<off>]` and `[0x<hex>-<off>]` by computing the final
  /// address.  Returns `(start_idx, end_idx, addr)` where indices span the
  /// full `[...]` substring.
  fn find_hex_mem_operand(s: &str) -> Option<(usize, usize, u64)> {
    let bytes = s.as_bytes();
    let len = bytes.len();
    if len < 5 {
      return None;
    }
    // Find `[0x` prefix
    let pos = s.find("[0x")?;
    let hex_start = pos + 3;
    let mut hex_end = hex_start;
    while hex_end < len
      && matches!(bytes[hex_end], b'0'..=b'9' | b'a'..=b'f' | b'A'..=b'F')
    {
      hex_end += 1;
    }
    if hex_end <= hex_start {
      return None;
    }
    let hex_str = std::str::from_utf8(&bytes[hex_start..hex_end]).ok()?;
    let mut addr = u64::from_str_radix(hex_str, 16).ok()?;

    if hex_end < len && (bytes[hex_end] == b'+' || bytes[hex_end] == b'-') {
      let sign: i64 = if bytes[hex_end] == b'+' { 1 } else { -1 };
      let off_start = hex_end + 1;
      let mut off_end = off_start;
      while off_end < len
        && matches!(bytes[off_end], b'0'..=b'9' | b'a'..=b'f' | b'A'..=b'F')
      {
        off_end += 1;
      }
      if off_end > off_start && off_end < len && bytes[off_end] == b']' {
        let off_str = std::str::from_utf8(&bytes[off_start..off_end]).ok()?;
        let offset = u64::from_str_radix(off_str, 16).ok()?;
        if sign == 1 {
          addr = addr.wrapping_add(offset);
        } else {
          addr = addr.wrapping_sub(offset);
        }
        Some((pos, off_end + 1, addr))
      } else {
        None
      }
    } else if hex_end < len && bytes[hex_end] == b']' {
      Some((pos, hex_end + 1, addr))
    } else {
      None
    }
  }

  /// Register codes for ModRM.reg field.
  fn reg_code(name: &str) -> Option<u8> {
    let code = match name.to_lowercase().as_str() {
      "rax" | "eax" | "ax" | "al" => 0,
      "rcx" | "ecx" | "cx" | "cl" => 1,
      "rdx" | "edx" | "dx" | "dl" => 2,
      "rbx" | "ebx" | "bx" | "bl" => 3,
      "rsp" | "esp" | "sp" | "spl" => 4,
      "rbp" | "ebp" | "bp" | "bpl" => 5,
      "rsi" | "esi" | "si" | "sil" => 6,
      "rdi" | "edi" | "di" | "dil" => 7,
      "r8" | "r8d" | "r8w" | "r8b" => 0,
      "r9" | "r9d" | "r9w" | "r9b" => 1,
      "r10" | "r10d" | "r10w" | "r10b" => 2,
      "r11" | "r11d" | "r11w" | "r11b" => 3,
      "r12" | "r12d" | "r12w" | "r12b" => 4,
      "r13" | "r13d" | "r13w" | "r13b" => 5,
      "r14" | "r14d" | "r14w" | "r14b" => 6,
      "r15" | "r15d" | "r15w" | "r15b" => 7,
      _ => return None,
    };
    Some(code)
  }

  /// Check if a register name is 64-bit (needs REX.W) or 8-bit (needs special handling).
  fn reg_is_64bit(name: &str) -> bool {
    matches!(
      name.to_lowercase().as_str(),
      "rax" | "rbx" | "rcx" | "rdx" | "rsi" | "rdi" | "rbp" | "rsp"
        | "r8" | "r9" | "r10" | "r11" | "r12" | "r13" | "r14" | "r15"
    )
  }

  fn reg_is_32bit(name: &str) -> bool {
    matches!(
      name.to_lowercase().as_str(),
      "eax" | "ebx" | "ecx" | "edx" | "esi" | "edi" | "ebp" | "esp"
        | "r8d" | "r9d" | "r10d" | "r11d" | "r12d" | "r13d" | "r14d" | "r15d"
    )
  }

  fn reg_is_16bit(name: &str) -> bool {
    matches!(
      name.to_lowercase().as_str(),
      "ax" | "bx" | "cx" | "dx" | "si" | "di" | "bp" | "sp"
        | "r8w" | "r9w" | "r10w" | "r11w" | "r12w" | "r13w" | "r14w" | "r15w"
    )
  }

  fn reg_is_8bit(name: &str) -> bool {
    matches!(
      name.to_lowercase().as_str(),
      "al" | "bl" | "cl" | "dl" | "sil" | "dil" | "bpl" | "spl" | "ah" | "bh" | "ch" | "dh"
        | "r8b" | "r9b" | "r10b" | "r11b" | "r12b" | "r13b" | "r14b" | "r15b"
    )
  }

  /// Map 64-bit register names (rax-rsp) to 32-bit equivalents (eax-esp).
  /// Used when the target process is 32-bit — CE auto-assembler maps rXX→eXX
  /// transparently.  r8–r15 are NOT mapped (they require REX, which doesn't
  /// exist in 32-bit mode and should properly error).
  fn map_64bit_regs_to_32bit_regs(line: &str) -> String {
    let mut out = String::new();
    let mut rest = line;
    while !rest.is_empty() {
      let start = rest.find(|c: char| c.is_ascii_alphabetic() || c == '_');
      match start {
        None => { out.push_str(rest); break; }
        Some(i) => {
          out.push_str(&rest[..i]);
          rest = &rest[i..];
          let end = rest
            .find(|c: char| !c.is_alphanumeric() && c != '_' && c != '#')
            .unwrap_or(rest.len());
          let ident = &rest[..end];
          rest = &rest[end..];
          let lower = ident.to_lowercase();
          match lower.as_str() {
            "rax" => out.push_str("eax"),
            "rbx" => out.push_str("ebx"),
            "rcx" => out.push_str("ecx"),
            "rdx" => out.push_str("edx"),
            "rsi" => out.push_str("esi"),
            "rdi" => out.push_str("edi"),
            "rbp" => out.push_str("ebp"),
            "rsp" => out.push_str("esp"),
            _ => out.push_str(ident),
          }
        }
      }
    }
    out
  }

  /// Check if a register is r8–r15 (needs REX.R or REX.B extension).
  fn reg_is_extended(name: &str) -> bool {
    matches!(
      name.to_lowercase().as_str(),
      "r8" | "r9" | "r10" | "r11" | "r12" | "r13" | "r14" | "r15"
        | "r8d" | "r9d" | "r10d" | "r11d" | "r12d" | "r13d" | "r14d" | "r15d"
        | "r8w" | "r9w" | "r10w" | "r11w" | "r12w" | "r13w" | "r14w" | "r15w"
        | "r8b" | "r9b" | "r10b" | "r11b" | "r12b" | "r13b" | "r14b" | "r15b"
    )
  }

  /// Build the REX prefix byte for a ModRM-encoded instruction with `[rip+disp32]`.
  /// For `[rip+disp32]`, rm=101 (no base), so REX.B is irrelevant.
  /// REX.W (bit 3) for 64-bit operands, REX.R (bit 2) for r8–r15 in reg field.
  fn rex_prefix(wide: bool, ext_reg: bool) -> u8 {
    0x40 | if wide { 0x08 } else { 0x00 } | if ext_reg { 0x04 } else { 0x00 }
  }

  /// opcode extension for the ModRM.reg field.
  fn opcode_ext(opcode: &str) -> Option<u8> {
    Some(match opcode {
      "add" => 0,
      "or" => 1,
      "adc" => 2,
      "sbb" => 3,
      "and" => 4,
      "sub" => 5,
      "xor" => 6,
      "cmp" => 7,
      "test" | "mov" => 0,
      _ => return None,
    })
  }

  /// Parse a simple immediate (hex with 0x/0X prefix, hex with h/H suffix,
  /// or bare hex per CE convention).
  fn parse_simple_imm(s: &str) -> Option<i64> {
    let s = s.trim();
    if s.is_empty() {
      return None;
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
      i64::from_str_radix(hex, 16).ok()
    } else if s.ends_with('h') || s.ends_with('H') {
      i64::from_str_radix(&s[..s.len() - 1], 16).ok()
    } else {
      // CE convention: bare numbers in assembly are hex
      i64::from_str_radix(s, 16).ok()
    }
  }

  /// Pre-process an assembly line to add `0x` prefix to bare hex numbers.
  /// iced_x86's assembler interprets bare numbers as decimal, while CE scripts
  /// treat them as hex.  This ensures both iced_x86 and the manual fallback see
  /// the same hex values.
  ///
  /// Heuristic to avoid mangling identifiers that happen to be hex-like
  /// (e.g. `call` → `ca` is all hex, `add` → `ad`, `je` → `e`):
  /// only prefix tokens that start with a digit (0-9) OR are >= 3 chars.
  fn ensure_hex_prefix(line: &str) -> String {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut out = Vec::with_capacity(len + 16);
    let mut i = 0;
    while i < len {
      let c = bytes[i];
      let is_hex_digit = matches!(c, b'0'..=b'9' | b'a'..=b'f' | b'A'..=b'F');
      if is_hex_digit
        && (i == 0 || matches!(bytes[i-1], b' ' | b',' | b'\t' | b'+' | b'-' | b'(' | b'['))
      {
        // Skip if already 0x/0X
        if i + 2 < len && bytes[i] == b'0' && (bytes[i+1] == b'x' || bytes[i+1] == b'X') {
          out.push(c);
          i += 1;
          continue;
        }
        let start = i;
        while i < len && matches!(bytes[i], b'0'..=b'9' | b'a'..=b'f' | b'A'..=b'F') {
          i += 1;
        }
        let token = &line[start..i];
        let pure_hex = token.chars().all(|ch| ch.is_ascii_hexdigit());
        if pure_hex {
          // Only prefix if it starts with a digit (e.g. 55a120, 1B4).
          // Avoids mangling opcodes like `call`, `je`, `add`, `mov`.
          // Letter-starting hex literals like `F000` must use explicit `0x` prefix.
          if token.as_bytes()[0].is_ascii_digit() {
            out.extend_from_slice(b"0x");
            out.extend_from_slice(token.as_bytes());
          } else {
            out.extend_from_slice(token.as_bytes());
          }
        } else {
          out.extend_from_slice(token.as_bytes());
        }
      } else {
        out.push(c);
        i += 1;
      }
    }
    unsafe { String::from_utf8_unchecked(out) }
  }

  /// Emit the common `ModRM + disp32` tail for `[rip+disp32]` (64-bit) or
  /// `[disp32]` (32-bit).  `imm_size` is the number of immediate bytes that
  /// will follow this addressing tail (0 for reg-only ops, 1 for imm8, 4 for
  /// imm32, etc.).  Any prefix bytes (REX, 0x66) should already have been
  /// pushed into `bytes` before calling.
  fn emit_modrm_disp32(
    bytes: &mut Vec<u8>,
    opcode: u8,
    reg_field: u8,
    target_addr: u64,
    cursor: u64,
    bitness: u32,
    imm_size: u32,
  ) {
    // All bytes emitted so far count as prefix (REX, 0x66, etc.)
    let prefix_len = bytes.len() as u64;
    // Instruction layout: [prefix] [opcode] [ModRM] [disp32] [immediate]
    let base_len = 1u64       // opcode
      + 1                     // ModRM
      + 4;                    // disp32
    let total = prefix_len + base_len + imm_size as u64;

    if bitness == 32 {
      // [disp32] absolute — displacement IS the target address
      bytes.push(opcode);
      bytes.push((reg_field << 3) | 5);
      bytes.extend_from_slice(&(target_addr as u32).to_le_bytes());
    } else {
      // [rip+disp32] — displacement relative to the next instruction
      let disp = (target_addr as i64)
        .wrapping_sub(cursor as i64)
        .wrapping_sub(total as i64);
      bytes.push(opcode);
      bytes.push((reg_field << 3) | 5);
      bytes.extend_from_slice(&(disp as i32).to_le_bytes());
    }
  }

  /// Encode `opcode <qualifier> ptr [0xXXXX], imm` for common ALU ops.
  fn encode_alu_imm_to_mem(
    &self,
    opcode: &str,
    size: u32,
    target_addr: u64,
    cursor: u64,
    imm: i64,
    bitness: u32,
  ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let op_ext = Self::opcode_ext(opcode)
      .ok_or_else(|| format!("unsupported opcode '{}' for [mem],imm encoding", opcode))?;
    let is_mov = opcode == "mov";
    let is_test = opcode == "test";

    let mut bytes = Vec::new();

    // Opcode byte for byte-sized / dword-sized operations:
    //   mov: C6 / C7     test: F6 / F7     others: 80 / 81
    let (byte_op, dword_op) = if is_mov {
      (0xC6u8, 0xC7u8)
    } else if is_test {
      (0xF6u8, 0xF7u8)
    } else {
      (0x80u8, 0x81u8)
    };

    match size {
      1 => {
        Self::emit_modrm_disp32(&mut bytes, byte_op, op_ext, target_addr, cursor, bitness, 1);
        bytes.push(imm as u8);
      }
      2 => {
        bytes.push(0x66);
        Self::emit_modrm_disp32(&mut bytes, dword_op, op_ext, target_addr, cursor, bitness, 2);
        bytes.extend_from_slice(&(imm as u16).to_le_bytes());
      }
      4 => {
        Self::emit_modrm_disp32(&mut bytes, dword_op, op_ext, target_addr, cursor, bitness, 4);
        bytes.extend_from_slice(&(imm as u32).to_le_bytes());
      }
      8 => {
        bytes.push(0x48); // REX.W
        Self::emit_modrm_disp32(&mut bytes, dword_op, op_ext, target_addr, cursor, bitness, 4);
        bytes.extend_from_slice(&(imm as u32).to_le_bytes());
      }
      _ => return Err("unsupported operand size".into()),
    }
    Ok(bytes)
  }

  /// Encode `opcode reg, [addr]` or `opcode [addr], reg` for ALU ops.
  fn encode_alu_reg_mem(
    &self,
    opcode: &str,
    size: u32,
    reg_code: u8,
    reg_name: &str,
    target_addr: u64,
    cursor: u64,
    bitness: u32,
    is_mem_dst: bool,
  ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let ext_reg = Self::reg_is_extended(reg_name);

    // For ALU reg <-> mem:
    //   opcode r/m, r32: 01 /r (mem as dst)  or 03 /r (mem as src)  for add
    //   opcode r/m8, r8:  00 /r                or 02 /r
    //   The base opcode differs per direction (dst/src).
    //   8-bit uses the 0x00-series (or 0x88 for mov); 16/32/64-bit uses the
    //   0x01-series (or 0x89 for mov), sized by 0x66 / REX.W prefixes.
    //   For CMP: 38 /r (mem dst), 3A /r (mem src)
    //   For TEST: 84 /r (mem dst), 84 /r (mem src) … actually test is symmetric
    //   For MOV: 88 /r (mem dst), 8A /r (mem src)   [8-bit]
    //            89 /r (mem dst), 8B /r (mem src)   [16/32/64-bit]
    //   For ADD: 00 /r (mem dst), 02 /r (mem src)
    //   For SUB: 28 /r (mem dst), 2A /r (mem src)
    //   For AND: 20 /r (mem dst), 22 /r (mem src)
    let (opcode_dst, opcode_src) = match opcode {
      "add" => if size == 1 { (0x00, 0x02) } else { (0x01, 0x03) },
      "or"  => if size == 1 { (0x08, 0x0A) } else { (0x09, 0x0B) },
      "adc" => if size == 1 { (0x10, 0x12) } else { (0x11, 0x13) },
      "sbb" => if size == 1 { (0x18, 0x1A) } else { (0x19, 0x1B) },
      "and" => if size == 1 { (0x20, 0x22) } else { (0x21, 0x23) },
      "sub" => if size == 1 { (0x28, 0x2A) } else { (0x29, 0x2B) },
      "xor" => if size == 1 { (0x30, 0x32) } else { (0x31, 0x33) },
      "cmp" => if size == 1 { (0x38, 0x3A) } else { (0x39, 0x3B) },
      "mov" => if size == 1 { (0x88, 0x8A) } else { (0x89, 0x8B) },
      "test" => if size == 1 { (0x84, 0x84) } else { (0x85, 0x85) }, // symmetric
      _ => return Err(format!("unsupported opcode '{}' for reg/mem", opcode).into()),
    };

    let op_byte = if is_mem_dst { opcode_dst } else { opcode_src };

    let mut bytes = Vec::new();

    if bitness == 64 && size == 8 {
      bytes.push(0x48); // REX.W
    }
    if bitness == 32 && size == 2 {
      bytes.push(0x66);
    } else if bitness == 64 && size == 2 {
      bytes.push(0x66);
    }

    let rex_needed = size == 8 || (size == 1 && ext_reg);
    if bitness == 64 && (rex_needed || ext_reg) {
      if bytes.last() != Some(&0x48) {
        let rex = Self::rex_prefix(size == 8, ext_reg);
        if rex != 0x40 {
          bytes.push(rex);
        }
      }
    }

    Self::emit_modrm_disp32(&mut bytes, op_byte, reg_code, target_addr, cursor, bitness, 0);
    Ok(bytes)
  }

  /// Encode `sub rsp,<imm>` / `add rsp,<imm>` and general register-immediate
  /// ALU operations that iced_x86's CodeAssembler may reject in non-64-bit mode.
  fn try_encode_reg_imm(
    &self,
    opcode: &str,
    reg_name: &str,
    imm: i64,
    bitness: u32,
  ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    // Map 64-bit register names to 32-bit equivalents when assembling for 32-bit
    let reg_name = if bitness == 32 {
      match reg_name.to_lowercase().as_str() {
        "rax" => "eax", "rbx" => "ebx", "rcx" => "ecx", "rdx" => "edx",
        "rsi" => "esi", "rdi" => "edi", "rbp" => "ebp", "rsp" => "esp",
        _ => reg_name,
      }
    } else {
      reg_name
    };
    let reg_code =
      Self::reg_code(reg_name).ok_or_else(|| format!("unrecognized register '{}'", reg_name))?;
    let is_64 = Self::reg_is_64bit(reg_name);
    let is_32 = Self::reg_is_32bit(reg_name);
    let is_16 = Self::reg_is_16bit(reg_name);
    let is_8 = Self::reg_is_8bit(reg_name);
    let ext = Self::reg_is_extended(reg_name);

    let mut bytes = Vec::new();

    match opcode {
      "mov" => {
        if is_8 {
          if ext { bytes.push(0x41); }
          bytes.push(0xB0 | (reg_code & 7));
          bytes.push(imm as u8);
        } else if is_16 {
          bytes.push(0x66);
          if ext { bytes.push(0x41); }
          bytes.push(0xB8 | (reg_code & 7));
          bytes.extend_from_slice(&(imm as u16).to_le_bytes());
        } else if is_32 {
          if ext { bytes.push(0x41); }
          bytes.push(0xB8 | (reg_code & 7));
          bytes.extend_from_slice(&(imm as u32).to_le_bytes());
        } else if is_64 {
          if imm >= i32::MIN as i64 && imm <= i32::MAX as i64 {
            // mov r64, imm32 (sign-extended): 48 C7 /0 id
            bytes.push(0x48 | if ext { 0x01 } else { 0x00 });
            bytes.push(0xC7);
            bytes.push(0xC0 | (reg_code & 7));
            bytes.extend_from_slice(&(imm as i32).to_le_bytes());
          } else {
            // movabs r64, imm64: 48 B8+rd iq
            bytes.push(0x48 | if ext { 0x01 } else { 0x00 });
            bytes.push(0xB8 | (reg_code & 7));
            bytes.extend_from_slice(&imm.to_le_bytes());
          }
        }
      }
      "push" => {
        bytes.push(if ext { 0x41 } else { 0x50 | (reg_code & 7) });
        if ext { bytes.push(0x50 | (reg_code & 7)); }
      }
      "pop" => {
        bytes.push(if ext { 0x41 } else { 0x58 | (reg_code & 7) });
        if ext { bytes.push(0x58 | (reg_code & 7)); }
      }
      // ALU ops: add, or, adc, sbb, and, sub, xor, cmp, test
      _ => {
        let op_ext = Self::opcode_ext(opcode)
          .ok_or_else(|| format!("unsupported opcode '{}' for register-immediate", opcode))?;

        let is_test = opcode == "test";

        // REX prefix
        if is_64 {
          bytes.push(0x48 | if ext { 0x01 } else { 0x00 });
        } else if ext {
          bytes.push(0x41);
        }
        // 16-bit operand size prefix
        if is_16 {
          bytes.push(0x66);
        }

        if is_8 {
          let op_byte = if is_test { 0xF6 } else { 0x80 };
          let modrm = 0xC0 | (op_ext << 3) | (reg_code & 7);
          bytes.push(op_byte);
          bytes.push(modrm);
          bytes.push(imm as u8);
        } else if is_test {
          // test r/m, imm32: F7 /0 id
          let modrm = 0xC0 | (reg_code & 7);
          bytes.push(0xF7);
          bytes.push(modrm);
          bytes.extend_from_slice(&(imm as i32).to_le_bytes());
        } else if imm >= -128 && imm <= 127 {
          // imm8 sign-extended: 83 /r ib
          let modrm = 0xC0 | (op_ext << 3) | (reg_code & 7);
          bytes.push(0x83);
          bytes.push(modrm);
          bytes.push(imm as u8);
        } else {
          // imm32: 81 /r id
          let modrm = 0xC0 | (op_ext << 3) | (reg_code & 7);
          bytes.push(0x81);
          bytes.push(modrm);
          bytes.extend_from_slice(&(imm as i32).to_le_bytes());
        }
      }
    }

    Ok(bytes)
  }

  /// Encode `mov <reg>, <reg>` (register-register) manually.
  fn try_encode_mov_reg_reg(
    &self,
    dst: &str,
    src: &str,
    bitness: u32,
  ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let (dst, src) = if bitness == 32 {
      let d = match dst.to_lowercase().as_str() {
        "rax" => "eax", "rbx" => "ebx", "rcx" => "ecx", "rdx" => "edx",
        "rsi" => "esi", "rdi" => "edi", "rbp" => "ebp", "rsp" => "esp",
        _ => dst,
      };
      let s = match src.to_lowercase().as_str() {
        "rax" => "eax", "rbx" => "ebx", "rcx" => "ecx", "rdx" => "edx",
        "rsi" => "esi", "rdi" => "edi", "rbp" => "ebp", "rsp" => "esp",
        _ => src,
      };
      (d, s)
    } else {
      (dst, src)
    };
    let dst_code = Self::reg_code(dst).ok_or_else(|| format!("unrecognized register '{}'", dst))?;
    let src_code = Self::reg_code(src).ok_or_else(|| format!("unrecognized register '{}'", src))?;
    let is_64 = Self::reg_is_64bit(dst) && Self::reg_is_64bit(src);
    let is_16 = Self::reg_is_16bit(dst) && Self::reg_is_16bit(src);
    let is_8 = Self::reg_is_8bit(dst) && Self::reg_is_8bit(src);
    let ext_dst = Self::reg_is_extended(dst);
    let ext_src = Self::reg_is_extended(src);

    let mut bytes = Vec::new();

    // REX prefix: REX.W (0x08) for 64-bit, REX.R (0x04) for ext_src, REX.B (0x01) for ext_dst
    let rex = 0x40
      | (if is_64 { 0x08 } else { 0x00 })
      | (if ext_src { 0x04 } else { 0x00 })
      | (if ext_dst { 0x01 } else { 0x00 });
    if rex != 0x40 {
      bytes.push(rex);
    }
    // 16-bit prefix
    if is_16 {
      bytes.push(0x66);
    }

    // Use 89 /r encoding: move src (reg field) to dst (rm field)
    // ModRM = 11 (mod) | src_code<<3 (reg) | dst_code (rm)
    if is_8 {
      bytes.push(0x88); // mov r/m8, r8
    } else {
      bytes.push(0x89); // mov r/m, r
    }
    let modrm = 0xC0 | ((src_code & 7) << 3) | (dst_code & 7);
    bytes.push(modrm);

    Ok(bytes)
  }

  /// Encode `mov <qualifier> ptr [0xXXXX], imm` and `mov reg, [0xXXXX]` /
  /// `mov [0xXXXX], reg` using `[rip+disp32]` addressing.  Also handles
  /// `cmp`, `test`, `add`, `sub`, `and`, `or`, `xor` with memory operands
  /// containing hex addresses — bypassing `iced_x86`'s code_asm which
  /// cannot encode displacement-only 64-bit addresses with non-accumulator
  /// registers.  Also handles register-register `mov` and register-immediate
  /// ALU ops (`sub rsp,20` etc.) that fail with the iced_x86 assembler.
  fn try_encode_mov_mem_with_hex_address(
    &self,
    line: &str,
    cursor: u64,
  ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let lower = line.trim().to_lowercase();

    // Parse: <opcode> <operands>
    let space = lower.find(' ').ok_or("expected opcode + operands")?;
    let opcode = &lower[..space];
    let rest = lower[space + 1..].trim();

    let proc = self.host.process();
    let bitness = dbg::process_bitness(&proc).ok().unwrap_or(64);

    // Single-operand instructions (push/pop with register)
    if opcode == "push" || opcode == "pop" {
      let reg = rest;
      if Self::reg_code(reg).is_some() {
        return self.try_encode_reg_imm(opcode, reg, 0, bitness);
      }
      return Err("unrecognized register for push/pop".into());
    }

    let parts: Vec<&str> = rest.split(',').map(|s| s.trim()).collect();
    if parts.len() != 2 {
      return Err("expected 2 operands".into());
    }

    let op0 = parts[0];
    let op1 = parts[1];

    // ── No memory operand: register-immediate or register-register ──
    if !op0.contains('[') && !op1.contains('[') {
      if let (Some(_), Some(_)) = (Self::reg_code(op0), Self::reg_code(op1)) {
        if opcode == "mov" {
          return self.try_encode_mov_reg_reg(op0, op1, bitness);
        }
      }
      if let Some(imm) = Self::parse_simple_imm(op1) {
        if Self::reg_code(op0).is_some() {
          return self.try_encode_reg_imm(opcode, op0, imm, bitness);
        }
      }
      return Err("no memory operand and not a recognized register-immediate pattern".into());
    }

    let mem_op = if op0.contains('[') {
      op0
    } else if op1.contains('[') {
      op1
    } else {
      return Err("no memory operand".into());
    };
    let other_op = if op0.contains('[') { op1 } else { op0 };
    let is_mem_dst = op0.contains('[');

    let (_start, _end, target_addr) = Self::find_hex_mem_operand(mem_op)
      .ok_or_else(|| format!("no [0x<hex>] in '{}'", mem_op))?;

    // Determine size from qualifier, falling back to the register operand
    // width when no explicit `ptr` qualifier is present.
    let size = {
      let m = mem_op.to_lowercase();
      if m.starts_with("byte ptr ") {
        1
      } else if m.starts_with("word ptr ") {
        2
      } else if m.starts_with("dword ptr ") {
        4
      } else if m.starts_with("qword ptr ") {
        8
      } else if Self::reg_is_64bit(other_op) {
        8
      } else if Self::reg_is_32bit(other_op) {
        4
      } else if Self::reg_is_16bit(other_op) {
        2
      } else if Self::reg_is_8bit(other_op) {
        1
      } else {
        return Err("cannot determine operand size: add a size qualifier (byte/dword/qword ptr)".into());
      }
    };

    let other_trim = other_op.trim();
    let other_reg_code = Self::reg_code(other_trim);
    let imm_val = if other_reg_code.is_none() {
      Self::parse_simple_imm(other_trim)
    } else {
      None
    };

    let bytes: Vec<u8> = if let Some(imm) = imm_val {
      // ── memory <-> immediate ──
      self.encode_alu_imm_to_mem(opcode, size, target_addr, cursor, imm, bitness)?
    } else if let Some(_reg_code) = other_reg_code {
      // ── memory <-> register (ALU or mov) ──
      self.encode_alu_reg_mem(
        opcode, size, _reg_code, other_trim,
        target_addr, cursor, bitness, is_mem_dst,
      )?
    } else {
      return Err("unrecognized operand".into());
    };

    println!(
      "[asm] {} → manual hex-addr {} bytes at 0x{:x}",
      line,
      bytes.len(),
      cursor
    );
    Ok(bytes)
  }

  fn execute_cmd(&mut self, cmd: &CeCommand) -> Result<(), Box<dyn std::error::Error>> {
    match cmd {
      CeCommand::Label(name) => {
        if self.strict
          && !self.symbols.contains_key(name)
          && self.host.get_symbol(name).is_none()
        {
          return Err(
            format!("Strict mode: label '{}' not previously declared", name).into(),
          );
        }
        self.symbols.entry(name.clone()).or_insert(0);
        if self.host.get_symbol(name).is_none() {
          self.host.set_symbol(name, 0);
        }
        println!("Label '{}' declared", name);
        std::io::stdout().flush().ok();
      }
      CeCommand::Alloc {
        name,
        size,
        preferred_region,
      } => {
        eprintln!("[CeEngine::Alloc] name={:?} size={} preferred_region={:?}", name, size, preferred_region);
        let addr = if let Some(reg) = preferred_region {
          if let Some(addr) = parse_u64_arg(reg) {
            eprintln!("[CeEngine::Alloc] calling allocate_near(size={}, target={:#x})", size, addr);
            let r = self.host.allocate_near(*size, addr);
            eprintln!("[CeEngine::Alloc] allocate_near result: {:?}", r.as_ref().map(|a| format!("{:#x}", a)));
            r?
          } else if let Some(mod_info) = self.host.module_by_name(reg) {
            eprintln!("[CeEngine::Alloc] calling allocate_near(size={}, near_mod={}@{:#x})", size, reg, mod_info.address as u64);
            match self.host.allocate_near(*size, mod_info.address as u64) {
              Ok(addr) => addr,
              Err(e) => {
                eprintln!("[CeEngine::Alloc] allocate_near failed ({}); falling back to plain allocate", e);
                println!("Warning: allocate_near near {} failed ({}); falling back to plain mmap", reg, e);
                std::io::stdout().flush().ok();
                eprintln!("[CeEngine::Alloc] calling allocate(size={})", size);
                let addr = self.host.allocate(*size)?;
                // A cave that cannot be reached by a short jump is not a
                // fallback that works, it is a patch that will not fit, so say
                // how far away it landed rather than leaving the size of the
                // jump to be discovered when the target's code does not run.
                let distance = addr.abs_diff(mod_info.address as u64);
                if distance > 0x8000_0000 {
                  println!(
                    "  ⚠ the cave is {:#x} bytes from {}, which is outside a short jump's reach — a `jmp` written into it will be {} bytes, not 5, and will need that many bytes of the target code",
                    distance,
                    reg,
                    14
                  );
                  std::io::stdout().flush().ok();
                }
                addr
              }
            }
          } else {
            println!("Warning: preferred_region '{}' is neither a hex address nor a known module name; falling back to plain mmap", reg);
            std::io::stdout().flush().ok();
            eprintln!("[CeEngine::Alloc] calling allocate(size={}) (fallback, unknown region)", size);
            self.host.allocate(*size)?
          }
        } else {
          eprintln!("[CeEngine::Alloc] calling allocate(size={}) (no preferred region)", size);
          self.host.allocate(*size)?
        };
        println!("Allocated {} bytes at 0x{:x} as '{}'", size, addr, name);
        std::io::stdout().flush().ok();
        self.symbols.insert(name.clone(), addr);
        self.host.set_symbol(name, addr);
        self.known_addresses.insert(name.clone());
        self.allocations.insert(name.clone(), (addr, *size));
        self.cursor = addr;
      }
      CeCommand::Dealloc(name) => {
        if name == "*" {
          for (name_key, (addr, size)) in
            self.allocations.iter().map(|(k, v)| (k.clone(), *v)).collect::<Vec<_>>()
          {
            let _ = self.host.write_bytes(addr as usize, &vec![0u8; size]);
            if let Err(e) = self.host.deallocate(addr, size) {
              println!("Warning: dealloc '{}' failed: {}", name_key, e);
            }
            self.symbols.remove(&name_key);
          }
          self.allocations.clear();
          println!("All allocations deallocated");
        } else if let Some(&(addr, size)) = self.allocations.get(name) {
          let _ = self.host.write_bytes(addr as usize, &vec![0u8; size]);
          self.host.deallocate(addr, size)?;
          println!("Deallocated '{}' (0x{:x})", name, addr);
          self.allocations.remove(name);
          self.symbols.remove(name);
        } else if let Some(addr) = self.host.get_symbol(name) {
          // Not in local map but known to host — deallocate via address.
          let _ = self.host.write_bytes(addr as usize, &vec![0u8; 1]);
          self.host.deallocate(addr, 0)?;
          println!("Deallocated '{}' (0x{:x}) via host symbol", name, addr);
          self.symbols.remove(name);
        } else {
          println!("Warning: '{}' is not tracked as an allocation", name);
          self.allocations.remove(name);
          self.symbols.remove(name);
        }
      }
      CeCommand::GlobalAlloc { name, size } => {
        if self.host.get_symbol(name).is_some() || self.symbols.contains_key(name) {
          println!("globalAlloc '{}' already exists, reusing", name);
        } else {
          let addr = self.host.allocate(*size)?;
          println!(
            "globalAlloc {} bytes at 0x{:x} as '{}'",
            size, addr, name
          );
          self.symbols.insert(name.clone(), addr);
          self.host.set_symbol(name, addr);
          self.known_addresses.insert(name.clone());
          self.allocations.insert(name.clone(), (addr, *size));
          self.cursor = addr;
        }
      }
      CeCommand::FullAccess { address, size } => {
        println!(
          "fullAccess(0x{:x}, {}) — not implemented on this platform",
          address, size
        );
      }
      CeCommand::RegisterSymbol(name) => {
        // An unknown name has no address, and registering it at 0 is worse than
        // refusing: every `[name]` after this then reads the null page and the script
        // fails somewhere far from the mistake, or worse, writes there.
        //
        // Zero counts as no address.  `Label` puts every name it sees into `symbols`
        // with a placeholder 0 until something binds it for real, so a name that is
        // simply absent is the rarer case -- and the placeholder is exactly the value
        // that must not be published.
        match self.symbols.get(name) {
          Some(&addr) if addr != 0 => {
            self.host.set_symbol(name, addr);
            println!("Symbol '{}' registered at 0x{:x}", name, addr);
          }
          Some(_) => {
            return Err(format!(
              "registerSymbol('{}'): the name is declared but nothing has given it an address",
              name
            )
            .into());
          }
          None => {
            return Err(
              format!("registerSymbol('{}'): no such symbol has an address", name).into(),
            );
          }
        }
      }
      CeCommand::UnregisterSymbol(name) => {
        if name == "*" {
          for key in self.symbols.keys().cloned().collect::<Vec<_>>() {
            self.host.remove_symbol(&key);
            self.symbols.remove(&key);
          }
          println!("All symbols unregistered");
        } else {
          self.host.remove_symbol(name);
          self.symbols.remove(name);
          println!("Symbol '{}' unregistered", name);
        }
      }
      CeCommand::Define(_, _) => {}
      CeCommand::DefineBytes { name, bytes } => {
        self.defined_bytes.insert(name.clone(), bytes.clone());
        self.symbols.entry(name.clone()).or_insert(0);
        self.host.set_symbol(name, 0);
        println!("defineBytes '{}' ({} bytes)", name, bytes.len());
      }
      CeCommand::Align(size) => {
        if self.cursor != 0 {
          let aligned = (self.cursor + *size as u64 - 1) & !(*size as u64 - 1);
          let pad = aligned - self.cursor;
          if pad > 0 {
            // Write NOP padding
            let nops = vec![0x90u8; pad as usize];
            self.write_patched(self.cursor, &nops)?;
            println!(
              "align({}) from 0x{:x} to 0x{:x} ({} nop bytes)",
              size, self.cursor, aligned, pad
            );
            self.cursor = aligned;
          } else {
            println!("align({}) at 0x{:x} — already aligned", size, self.cursor);
          }
        } else {
          println!("align({}) — no cursor set, skipping", size);
        }
      }
      CeCommand::CreateThread(address) => {
        println!("createThread(0x{:x}) — not implemented", address);
      }
      CeCommand::CreateThreadAndWait(address) => {
        println!("createThreadAndWait(0x{:x}) — not implemented", address);
      }
      CeCommand::LoadLibrary(path) => {
        println!("loadLibrary('{}') — not implemented", path);
      }
      CeCommand::LoadBinary { address, path } => {
        println!("loadBinary(0x{:x}, '{}') — not implemented", address, path);
      }
      CeCommand::ReadMem { name, size } => {
        // Resolve through `eval_expression` so `readmem(addr + N, size)`
        // (label + offset) works, not just plain symbol names.
        let addr_u64 = self.eval_expression(name)?;
        let addr = addr_u64 as usize;
        let source = self.host.read_bytes(addr, *size)?;
        println!(
          "readMem '{}' = {} bytes from 0x{:x}",
          name,
          source.len(),
          addr
        );
        std::io::stdout().flush().ok();
        if self.cursor != 0 {
          // A `readmem` that lands inside one of the script's own caves is the
          // script saving the code it is about to replace -- the enable
          // direction -- and its size is the extent it means to replace. Note
          // it so the patch can be measured against it at the end of the run.
          if self.is_own_allocation(self.cursor, source.len()) {
            self.intended_replaces.insert(addr_u64, source.len());
          }
          // A restore is the mirror of a patch, and this engine wrote that
          // patch: if the cursor is sitting on bytes we replaced, then what
          // belongs there is what was there before -- all of it, not the number
          // of bytes the script saved. The script's copy is still read, above,
          // and is what a cursor we never patched falls back to.
          let restore = self.patch_journal.take_restore(self.cursor);
          let bytes = match restore {
            Some((start, original)) => {
              // The region may begin below the cursor if the script's label
              // points into the middle of its own patch; the bytes below the
              // cursor are not ours to write from here.
              let skip = (self.cursor - start) as usize;
              let tail = original[skip..].to_vec();
              if skip > 0 {
                println!(
                  "  ⚠ the patch recorded for this site starts {:#x} below the cursor — restoring its tail only",
                  skip
                );
              }
              if *size != tail.len() {
                // The interesting case, and the reason this exists: the enable
                // wrote a different number of bytes than the script predicted,
                // so restoring the script's number would leave part of the
                // patch in place for the target to execute.
                println!(
                  "  ⚠ script asked to restore {} byte(s); the enable replaced {} — restoring the recorded {}",
                  size,
                  original.len(),
                  tail.len()
                );
              }
              self.check_restore_matches(&source, &tail, skip, name);
              tail
            }
            None => source,
          };
          self.host.write_bytes(self.cursor as usize, &bytes)?;
          println!(
            "  → wrote {} bytes at cursor 0x{:x}",
            bytes.len(),
            self.cursor
          );
          std::io::stdout().flush().ok();
          self.cursor += bytes.len() as u64;
        } else {
          println!("  → cursor=0, skipping write");
          std::io::stdout().flush().ok();
        }
        self.symbols.insert(name.clone(), addr_u64);
        self.host.set_symbol(name, addr_u64);
      }
      CeCommand::Reassemble { name } => {
        let src_addr = self.eval_expression(name)?;
        if self.cursor == 0 {
          return Err("reassemble: cursor is 0 (no allocation)".into());
        }
        // Read up to 16 bytes from the source address
        let bytes = self.host.read_bytes(src_addr as usize, 16)?;
        // Disassemble one instruction to get its length
        let instrs = self.host.disassemble(src_addr, 1)?;
        let probed = instrs.first();
        let len = probed
          .map(|i| i.bytes.len())
          .unwrap_or(1)
          .min(bytes.len());
        let actual = &bytes[..len];
        // Relative branches (jcc/jmp/call) must be RE-FITTED to the new
        // location: copying the original bytes verbatim keeps the original
        // displacement, which now points into unrelated cave content (it was
        // computed against the original site).  Re-assemble the branch to the
        // same absolute target; iced picks rel8 or rel32 automatically.
        let refit = probed
          .filter(|i| i.near_branch_target.is_some())
          .and_then(|i| {
            let mnemonic = i
              .tokens
              .first()
              .map(|t| t.text.trim().to_string())
              .unwrap_or_else(|| "jmp".into());
            let line = format!("{} 0x{:x}", mnemonic, i.near_branch_target.unwrap());
            self.host.assemble(&line, self.cursor).ok()
          });
        // An IP-relative *memory* operand is position-dependent just like a
        // branch, but `near_branch_target` is blind to it: `mov rax, [rip+X]`
        // carries no branch target, so the refit above never fires and the
        // bytes fall through to a verbatim copy below.  Catch it separately.
        let refit_ip = probed
          .and_then(|i| i.ip_rel_address)
          .and_then(|target| refit_ip_relative(actual, src_addr, target, self.cursor));
        // Prefer the length-preserving refit.  The cave has to come out exactly
        // as wide as the `oldBytes` it replaced, or the trailing `jmp` back
        // lands in the middle of an instruction.
        let out = refit_ip.or(refit).unwrap_or_else(|| actual.to_vec());
        self.host
          .write_bytes(self.cursor as usize, &out)?;
        eprintln!(
          "[asm] reassemble {} from 0x{:x} → {} bytes at 0x{:x} [{}]",
          name,
          src_addr,
          out.len(),
          self.cursor,
          out.iter().map(|b| format!("{:02x}", b)).collect::<Vec<_>>().join(" ")
        );
        println!(
          "Reassemble {} from 0x{:x} ({} bytes) → 0x{:x}",
          name, src_addr, out.len(), self.cursor
        );
        self.cursor += out.len() as u64;
      }
      CeCommand::AobScan { name, pattern } => {
        let addrs = self.host.scan_aob(pattern)?;
        let addr = self.bind_aob(name, &addrs, pattern, "all memory")?;
        println!("aobScan '{}': found at 0x{:x}", name, addr);
      }
      CeCommand::AobScanModule {
        name,
        module,
        pattern,
      } => {
        let mod_info = self
          .host
          .module_by_name(module)
          .ok_or_else(|| format!("Module '{}' not found", module))?;
        let addrs = self
          .host
          .scan_aob_range(pattern, mod_info.address as usize, (mod_info.address + mod_info.size) as usize)?;
        let addr = self.bind_aob(name, &addrs, pattern, module)?;
        println!(
          "aobScanModule '{}': found at 0x{:x} in {}",
          name, addr, module
        );
      }
      CeCommand::AobScanRegion {
        name,
        start,
        stop,
        pattern,
      } => {
        let start_u = *start as usize;
        let stop_u = *stop as usize;
        let addrs = self.host.scan_aob_range(pattern, start_u, stop_u)?;
        let addr = self.bind_aob(name, &addrs, pattern, "the given range")?;
        println!("aobScanRegion '{}': found at 0x{:x}", name, addr);
      }
      CeCommand::AobScanRegionModule {
        name,
        start,
        stop,
        module,
        pattern,
      } => {
        let start_u = *start as usize;
        let stop_u = *stop as usize;
        let mod_info = self
          .host
          .module_by_name(module)
          .ok_or_else(|| format!("Module '{}' not found", module))?;
        let mod_start = mod_info.address as usize;
        let mod_end = mod_start + mod_info.size;
        // Intersect user range with module range
        let scan_start = start_u.max(mod_start);
        let scan_stop = stop_u.min(mod_end);
        if scan_start >= scan_stop {
          println!(
            "aobScanRegionModule '{}': range {:x}-{:x} does not intersect module '{}' ({:x}-{:x})",
            name, start_u, stop_u, module, mod_start, mod_end
          );
          return Ok(());
        }
        let addrs = self.host.scan_aob_range(pattern, scan_start, scan_stop)?;
        let addr = self.bind_aob(name, &addrs, pattern, &format!("{:#x}-{:#x} within {}", scan_start, scan_stop, module))?;
        println!("aobScanRegionModule '{}': found at 0x{:x}", name, addr);
      }
      CeCommand::Assert { address, bytes } => {
        let addr = *address as usize;
        let actual = self.host.read_bytes(addr, bytes.len())?;
        if actual.as_slice() == bytes.as_slice() {
          println!("Assert at 0x{:x}: match ({} bytes)", addr, bytes.len());
        } else {
          return Err(
            format!(
              "Assert failed at 0x{:x}: expected {:02x?}, got {:02x?}",
              addr, bytes, actual
            )
            .into(),
          );
        }
      }
      CeCommand::Include(_) => {
        println!("include() — not implemented");
      }
      CeCommand::Strict => {
        self.strict = true;
        println!("Strict mode enabled");
      }
      CeCommand::TryExcept { body, handler } => {
        match self.execute_commands(body) {
          Ok(_) => {}
          Err(e) => {
            println!("Exception caught: {}, running handler", e);
            self.execute_commands(handler)?;
          }
        }
      }
      CeCommand::Write { address, value, vt } => {
        let addr = *address as usize;
        let bytes = match vt {
          common::VType::Bit8 => vec![*value as u8],
          common::VType::Bit16 => (*value as u16).to_ne_bytes().to_vec(),
          common::VType::Bit32 => (*value as u32).to_ne_bytes().to_vec(),
          common::VType::Bit64 => value.to_ne_bytes().to_vec(),
          common::VType::Float32 => (*value as f32).to_ne_bytes().to_vec(),
          _ => return Err("Unsupported write type".into()),
        };
        self.host.write_bytes(addr, &bytes)?;
        println!("Wrote {} bytes to 0x{:x}", bytes.len(), addr);
      }
      CeCommand::Freeze { address, value, vt } => {
        let addr = *address as usize;
        let bytes = match vt {
          common::VType::Bit8 => vec![*value as u8],
          common::VType::Bit16 => (*value as u16).to_ne_bytes().to_vec(),
          common::VType::Bit32 => (*value as u32).to_ne_bytes().to_vec(),
          common::VType::Bit64 => value.to_ne_bytes().to_vec(),
          common::VType::Float32 => (*value as f32).to_ne_bytes().to_vec(),
          _ => return Err("Unsupported freeze type".into()),
        };
        self.host.write_bytes(addr, &bytes)?;
        let key = format!("{:x}", addr);
        println!("Frozen 0x{:x} = {:?}", addr, bytes);
        self.frozen.insert(key, (addr, bytes));
      }
      CeCommand::Assembly(line) => {
        if self.cursor == 0 {
          println!("[asm] {} (cursor=0, skipping)", line);
          std::io::stdout().flush().ok();
        } else if self.has_forward_ref(line) {
          // Forward reference — defer this assembly
          let resolved = self.resolve_asm_symbols(line);
          let is_jcc = line.trim().starts_with("je ")
            || line.trim().starts_with("jne ")
            || line.trim().starts_with("jl ")
            || line.trim().starts_with("jg ")
            || line.trim().starts_with("jle ")
            || line.trim().starts_with("jge ")
            || line.trim().starts_with("ja ")
            || line.trim().starts_with("jb ")
            || line.trim().starts_with("jae ")
            || line.trim().starts_with("jbe ")
            || line.trim().starts_with("jo ")
            || line.trim().starts_with("jp ")
            || line.trim().starts_with("js ")
            || line.trim().starts_with("jno ")
            || line.trim().starts_with("jnp ")
            || line.trim().starts_with("jns ")
            || line.trim().starts_with("loop ");
          let est = if line.trim().starts_with("jmp ")
            || line.trim().starts_with("call ")
          {
            5u64
          } else if is_jcc {
            if line.trim().starts_with("loop ") { 2 } else { 6 }
          } else {
            0
          };
          if self.deferred_assemblies.is_empty() {
            self.pending_origin = self.cursor;
            self.virtual_offset = 0;
          }
          let cursor_at = self.pending_origin + self.virtual_offset;
          self.deferred_assemblies
            .push((cursor_at, resolved, line.clone(), est));
          self.pending_ops.push(PendingOp::DeferredGap(est as usize));
          self.virtual_offset += est;
          println!(
            "[asm] {} (deferred, +{} est, cursor_at 0x{:x}, voff +{})",
            line, est, cursor_at, self.virtual_offset
          );
          std::io::stdout().flush().ok();
        } else if !self.deferred_assemblies.is_empty() && self.in_pending_region() {
          // Pending mode (same code region) — buffer for deferred resolution.
          // Assemble at the virtual position to get correct relative offsets
          // and accurate size tracking.
          let resolved = self.resolve_asm_symbols(line);
          let bitness = dbg::process_bitness(&self.host.process()).ok().unwrap_or(64);
          let asm_line = if bitness == 32 { Self::map_64bit_regs_to_32bit_regs(&resolved) } else { resolved };
          let write_pos = self.pending_origin + self.virtual_offset;
          let hex_asm = Self::ensure_hex_prefix(&asm_line);
          let bytes = match self.host.assemble(&hex_asm, write_pos) {
            Ok(b) => b,
            Err(e1) => {
              match self.try_encode_mov_mem_with_hex_address(&asm_line, write_pos) {
                Ok(b) => b,
                Err(_) => {
                  eprintln!("[asm] ERROR: fallback also failed for: {}", asm_line);
                  return Err(e1);
                }
              }
            }
          };
          if !bytes.is_empty() {
            let len = bytes.len();
            self.pending_ops.push(PendingOp::PreAsmLine(asm_line, bytes));
            self.virtual_offset += len as u64;
            println!(
              "[asm] {} → {} bytes (buffered, voff +{}, at 0x{:x})",
              line,
              len,
              self.virtual_offset,
              write_pos,
            );
            std::io::stdout().flush().ok();
          } else {
            println!("[asm] {} → 0 bytes (no-op, buffered)", line);
            std::io::stdout().flush().ok();
          }
        } else if !self.deferred_assemblies.is_empty() && self.pending_origin != 0 {
          // Deferred mode with the cursor moved OUTSIDE the pending cave
          // region (e.g. the hook `jmp newmem` at the original code site).
          // Buffer the write so it happens at flush AFTER the cave content —
          // otherwise the target could execute a hook into a cave that hasn't
          // been written yet.  Cursor still advances so subsequent labels
          // (e.g. the return label after the hook) resolve to the right spot.
          let resolved = self.resolve_asm_symbols(line);
          let bitness = dbg::process_bitness(&self.host.process()).ok().unwrap_or(64);
          let asm_line = if bitness == 32 { Self::map_64bit_regs_to_32bit_regs(&resolved) } else { resolved };
          let hex_asm = Self::ensure_hex_prefix(&asm_line);
          let bytes = match self.host.assemble(&hex_asm, self.cursor) {
            Ok(b) => b,
            Err(e1) => {
              match self.try_encode_mov_mem_with_hex_address(&asm_line, self.cursor) {
                Ok(b) => b,
                Err(_) => {
                  eprintln!("[asm] ERROR: fallback also failed for: {}", asm_line);
                  return Err(e1);
                }
              }
            }
          };
          if !bytes.is_empty() {
            let len = bytes.len();
            self.pending_ops.push(PendingOp::WriteAsmAt(self.cursor, line.clone()));
            self.cursor += len as u64;
            println!(
              "[asm] {} → {} bytes at 0x{:x} (deferred-write, buffered)",
              line, len, self.cursor - len as u64
            );
            std::io::stdout().flush().ok();
          } else {
            println!("[asm] {} → 0 bytes (no-op)", line);
            std::io::stdout().flush().ok();
          }
        } else {
          // Normal case (or cursor moved to a different region) — assemble and write immediately
          let resolved = self.resolve_asm_symbols(line);
          let bitness = dbg::process_bitness(&self.host.process()).ok().unwrap_or(64);
          let asm_line = if bitness == 32 { Self::map_64bit_regs_to_32bit_regs(&resolved) } else { resolved };
          let hex_asm = Self::ensure_hex_prefix(&asm_line);
          let bytes = match self.host.assemble(&hex_asm, self.cursor) {
            Ok(b) => b,
            Err(e1) => {
              match self.try_encode_mov_mem_with_hex_address(&asm_line, self.cursor) {
                Ok(b) => b,
                Err(_) => {
                  eprintln!("[asm] ERROR: fallback also failed for: {}", asm_line);
                  return Err(e1);
                }
              }
            }
          };
          if !bytes.is_empty() {
            self.write_patched(self.cursor, &bytes)?;
            eprintln!(
              "[asm] {} → {} bytes at 0x{:x} [{}]",
              line,
              bytes.len(),
              self.cursor,
              hex_bytes(&bytes)
            );
            std::io::stdout().flush().ok();
            self.cursor += bytes.len() as u64;
          } else {
            println!("[asm] {} → 0 bytes (no-op)", line);
            std::io::stdout().flush().ok();
          }
        }
      }
      CeCommand::LabelDef { name, offset } => {
        if self.known_addresses.contains(name) {
          // Known address (from alloc, aobscan, etc.) — switch cursor to it
          let addr = self
            .symbols
            .get(name)
            .copied()
            .unwrap_or(0)
            .wrapping_add(*offset as u64);
          self.cursor = addr;
          println!(
            "Label '{}' → cursor = 0x{:x} (known address)",
            name, self.cursor
          );
          eprintln!(
            "Label '{}' → cursor = 0x{:x} (known address)",
            name, self.cursor
          );
          std::io::stdout().flush().ok();
        } else if let Some(&addr) = self.symbols.get(name) {
          // Label defined during a previous phase (ENABLE) — reuse its
          // address so DISABLE sections write to the correct location.
          self.cursor = addr.wrapping_add(*offset as u64);
          println!(
            "Label '{}' → cursor = 0x{:x} (reused symbol)",
            name, self.cursor
          );
          eprintln!(
            "Label '{}' → cursor = 0x{:x} (reused symbol)",
            name, self.cursor
          );
          std::io::stdout().flush().ok();
        } else if !self.deferred_assemblies.is_empty() && self.in_pending_region() {
          // Pending mode (same region) — record at virtual position and buffer
          let pos = (self.pending_origin + self.virtual_offset).wrapping_add(*offset as u64);
          if pos != 0 {
            self.symbols.insert(name.clone(), pos);
          }
          self.pending_ops
            .push(PendingOp::LabelDef { name: name.clone(), offset: *offset });
          let pos_str = if pos == 0 {
            "0 (not registered)".to_string()
          } else {
            format!("0x{:x}", pos)
          };
          println!(
            "Label '{}' = {} (buffered, voff {})",
            name, pos_str, self.virtual_offset
          );
          eprintln!(
            "Label '{}' = {} (buffered, voff {})",
            name, pos_str, self.virtual_offset
          );
          std::io::stdout().flush().ok();
        } else {
          // Placeholder or new label — mark current cursor position
          let pos = self.cursor.wrapping_add(*offset as u64);
          if pos == 0 {
            // Don't store 0-address labels in the host; it would corrupt
            // a future ENABLE's label resolution.
            eprintln!(
              "[warn] Label '{}' at cursor=0: not registering (missing aobscan/alloc?)",
              name
            );
            std::io::stderr().flush().ok();
          } else {
            self.symbols.insert(name.clone(), pos);
            println!(
              "Label '{}' = 0x{:x} (cursor position)",
              name, pos
            );
            eprintln!(
              "Label '{}' = 0x{:x} (cursor position)",
              name, pos
            );
            std::io::stdout().flush().ok();
          }
        }
      }
      CeCommand::DataBytes(bytes) => {
        if self.cursor == 0 {
          println!("[data] {} bytes (cursor=0, skipping)", bytes.len());
        } else if !self.deferred_assemblies.is_empty() && self.in_pending_region() {
          self.pending_ops.push(PendingOp::Data(bytes.clone()));
          self.virtual_offset += bytes.len() as u64;
          println!(
            "[data] {} bytes (buffered, voff +{})",
            bytes.len(),
            self.virtual_offset
          );
        } else if !self.deferred_assemblies.is_empty() && self.pending_origin != 0 {
          let len = bytes.len();
          self.pending_ops.push(PendingOp::WriteDataAt(self.cursor, bytes.clone()));
          self.cursor += len as u64;
          println!(
            "[data] {} bytes at 0x{:x} (buffered, deferred-write)",
            len,
            self.cursor - len as u64
          );
        } else {
          self.write_patched(self.cursor, bytes)?;
          println!("[data] {} bytes at 0x{:x}", bytes.len(), self.cursor);
          self.cursor += bytes.len() as u64;
        }
      }
      CeCommand::DataWord(val) => {
        if self.cursor == 0 {
          println!("[data] dw {} (cursor=0, skipping)", val);
        } else if !self.deferred_assemblies.is_empty() && self.in_pending_region() {
          self.pending_ops.push(PendingOp::DataWord(*val));
          self.virtual_offset += 2;
          println!("[data] dw {} (buffered, voff +{})", val, self.virtual_offset);
        } else if !self.deferred_assemblies.is_empty() && self.pending_origin != 0 {
          self.pending_ops.push(PendingOp::WriteDataAt(self.cursor, val.to_ne_bytes().to_vec()));
          println!("[data] dw {} at 0x{:x} (buffered, deferred-write)", val, self.cursor);
          self.cursor += 2;
        } else {
          let bytes = val.to_ne_bytes();
          self.write_patched(self.cursor, &bytes)?;
          println!("[data] dw {} at 0x{:x}", val, self.cursor);
          self.cursor += 2;
        }
      }
      CeCommand::DataDword(val) => {
        if self.cursor == 0 {
          println!("[data] dd {} (cursor=0, skipping)", val);
        } else if !self.deferred_assemblies.is_empty() && self.in_pending_region() {
          self.pending_ops.push(PendingOp::DataDword(*val));
          self.virtual_offset += 4;
          println!("[data] dd {} (buffered, voff +{})", val, self.virtual_offset);
        } else if !self.deferred_assemblies.is_empty() && self.pending_origin != 0 {
          self.pending_ops.push(PendingOp::WriteDataAt(self.cursor, val.to_ne_bytes().to_vec()));
          println!("[data] dd {} at 0x{:x} (buffered, deferred-write)", val, self.cursor);
          self.cursor += 4;
        } else {
          let bytes = val.to_ne_bytes();
          self.write_patched(self.cursor, &bytes)?;
          println!("[data] dd {} at 0x{:x}", val, self.cursor);
          self.cursor += 4;
        }
      }
      CeCommand::DataQword(val) => {
        if self.cursor == 0 {
          println!("[data] dq {} (cursor=0, skipping)", val);
        } else if !self.deferred_assemblies.is_empty() && self.in_pending_region() {
          self.pending_ops.push(PendingOp::DataQword(*val));
          self.virtual_offset += 8;
          println!("[data] dq {} (buffered, voff +{})", val, self.virtual_offset);
        } else if !self.deferred_assemblies.is_empty() && self.pending_origin != 0 {
          self.pending_ops.push(PendingOp::WriteDataAt(self.cursor, val.to_ne_bytes().to_vec()));
          println!("[data] dq {} at 0x{:x} (buffered, deferred-write)", val, self.cursor);
          self.cursor += 8;
        } else {
          let bytes = val.to_ne_bytes();
          self.write_patched(self.cursor, &bytes)?;
          println!("[data] dq {} at 0x{:x}", val, self.cursor);
          self.cursor += 8;
        }
      }
      CeCommand::Section(name) => {
        println!("[Section: {}]", name);
      }
      CeCommand::Comment(_) | CeCommand::Nop => {}
    }
    Ok(())
  }

  fn execute_commands(&mut self, cmds: &[CeCommand]) -> Result<(), Box<dyn std::error::Error>> {
    for cmd in cmds {
      self.execute_cmd(cmd)?;
    }
    Ok(())
  }
}

/// Parse a hex byte string like `"AA BB ?? CC"`, treating `??` as 0x00.
/// Re-point an IP-relative memory operand at a new location.
///
/// `mov rax, [rip+disp32]` encodes its displacement against the address the
/// instruction was assembled at.  Copied verbatim into a code cave the original
/// displacement survives, so the load ends up reading `disp32` past the cave
/// rather than the intended target - a silently wrong pointer that takes the
/// process down a handful of instructions later, well away from the injection
/// site.  Near branches have the same hazard, but a branch target is visible
/// from the instruction itself; an IP-relative *memory* operand is not.
///
/// x86-64 encodes an IP-relative operand as ModRM `mod=00, r/m=101`, so the
/// `disp32` begins one byte past the ModRM and, having no immediate behind it,
/// occupies the last four bytes of the instruction.  Rewriting it in place keeps
/// the encoding and the length identical, which the cave layout depends on.
///
/// Returns `None` when the assumption does not hold - either the instruction is
/// too short to hold a `disp32`, the target is out of `rel32` range at the new
/// address, or the trailing four bytes do not reproduce the address the host
/// reported.  The caller then falls back to copying the original bytes.
fn refit_ip_relative(actual: &[u8], src_addr: u64, target: u64, dst: u64) -> Option<Vec<u8>> {
  if actual.len() < 5 {
    return None;
  }
  let len = actual.len() as u64;
  let field = &actual[actual.len() - 4..];
  // Confirm the field really is the displacement before rewriting it: read back
  // as the original code would have and it has to land on the same address the
  // disassembler reported for this operand.
  let orig = i32::from_le_bytes([field[0], field[1], field[2], field[3]]);
  if src_addr as i64 + len as i64 + orig as i64 != target as i64 {
    return None;
  }
  let want = i32::try_from(target as i64 - (dst as i64 + len as i64)).ok()?;
  let mut out = actual.to_vec();
  let n = out.len();
  out[n - 4..].copy_from_slice(&want.to_le_bytes());
  Some(out)
}
fn parse_hex_pattern(s: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  let mut bytes = Vec::new();
  for tok in s.split_whitespace() {
    if tok == "?" || tok == "??" {
      bytes.push(0);
    } else if tok.len() == 2 {
      bytes.push(u8::from_str_radix(tok, 16).map_err(|_| format!("Invalid hex byte: {}", tok))?);
    } else {
      return Err(format!("Invalid hex token: {}", tok).into());
    }
  }
  Ok(bytes)
}

fn parse_string_arg(s: &str) -> String {
  let s = s.trim();
  if (s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')) {
    s[1..s.len() - 1].to_string()
  } else {
    s.to_string()
  }
}

pub fn parse_u64_arg(s: &str) -> Option<u64> {
  let s = s.trim();
  if s.is_empty() {
    return None;
  }
  if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
    u64::from_str_radix(hex, 16).ok()
  } else {
    s.parse::<u64>().ok()
  }
}

/// CE-style bare-hex offset for `symbol + N` suffixes: CE treats `N` without
/// a `0x` prefix as hex when it can't be decimal — e.g. `aob + C`, `base + 1A`.
/// Only used as a FALLBACK after `parse_u64_arg`, so plain decimal offsets
/// keep their current meaning.
fn parse_ce_offset_hex(s: &str) -> Option<u64> {
  let s = s.trim();
  u64::from_str_radix(s, 16).ok()
}

fn parse_vt(s: &str) -> Option<common::VType> {
  match s.to_lowercase().trim() {
    "byte" | "u8" => Some(common::VType::Bit8),
    "word" | "u16" => Some(common::VType::Bit16),
    "dword" | "u32" => Some(common::VType::Bit32),
    "qword" | "u64" => Some(common::VType::Bit64),
    "float" | "f32" => Some(common::VType::Float32),
    "double" | "f64" => Some(common::VType::Float64),
    "aob" | "bytes" => Some(common::VType::ByteArray),
    "string" | "str" => Some(common::VType::Str),
    _ => None,
  }
}

pub fn parse_ce_number(s: &str) -> Option<i64> {
  let s = s.trim();
  if s.is_empty() {
    return None;
  }
  let lower = s.to_lowercase();
  // CE type prefixes (parsers.pas ConvertHexStrToRealStr): `(int)N` → decimal,
  // `(float)N`/`(double)N` → the raw bit pattern.
  if lower.starts_with("(int)") {
    return s[5..].trim().parse::<i64>().ok();
  }
  if lower.starts_with("(float)") {
    let v: f32 = s[7..].trim().parse().ok()?;
    return Some(v.to_bits() as i64);
  }
  if lower.starts_with("(double)") {
    let v: f64 = s[8..].trim().parse().ok()?;
    return Some(v.to_bits() as i64);
  }
  // CE `#N` → decimal.
  if let Some(r) = s.strip_prefix('#') {
    return r.trim().parse::<i64>().ok();
  }
  // CE treats bare numeric literals in data directives as hexadecimal
  // (e.g. `dq A2` = 0xA2), matching the instruction-immediate convention.
  if let Some(h) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
    i64::from_str_radix(h, 16).ok()
  } else if s.starts_with('-') {
    s.parse::<i64>().ok()
  } else {
    i64::from_str_radix(s, 16).ok()
  }
}

/// True when a data-directive value carries a CE type prefix (e.g. `(int)120`).
/// These start with `(` but are values, not function calls.
fn is_ce_type_prefixed(s: &str) -> bool {
  let lower = s.trim().to_lowercase();
  lower.starts_with("(int)") || lower.starts_with("(float)") || lower.starts_with("(double)")
}

pub fn parse_hex_bytes(s: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  let s = s.trim();
  if s.is_empty() {
    return Ok(vec![]);
  }
  // Comma-separated or space-separated hex values
  let tokens: Vec<&str> = if s.contains(',') {
    s.split(',').map(|t| t.trim()).filter(|t| !t.is_empty()).collect()
  } else {
    s.split_whitespace().collect()
  };
  let mut bytes = Vec::new();
  for tok in tokens {
    // CE treats bare `db` values as hexadecimal (e.g. `db 90` = 0x90).
    let h = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")).unwrap_or(tok);
    let v = u8::from_str_radix(h, 16);
    bytes.push(v.map_err(|_| format!("Invalid hex byte: {}", tok))?);
  }
  Ok(bytes)
}

/// Extract a section (e.g., `[ENABLE]`, `[DISABLE]`) from a CE script.
pub fn extract_ce_section(script: &str, section: &str) -> String {
  let section_tag = format!("[{}]", section.to_uppercase());
  let in_section = script
    .lines()
    .skip_while(|line| !line.trim().eq_ignore_ascii_case(&section_tag))
    .skip(1) // skip the section header
    .take_while(|line| !line.trim().starts_with('[') || !line.trim().ends_with(']'))
    .collect::<Vec<_>>()
    .join("\n");
  in_section
}

/// Strip CE `{ ... }` multiline comments.  `{$...}` preprocessor directives
/// (e.g. `{$lua}`, `{$strict}`, `{$try}`) are preserved; any other `{` opens
/// a comment that runs through the next `}` (spanning lines).  A stray `}`
/// outside a comment is left alone.
fn strip_ce_block_comments(s: &str) -> String {
  let mut out = String::new();
  let mut in_comment = false;
  let chars: Vec<char> = s.chars().collect();
  let mut i = 0;
  while i < chars.len() {
    if in_comment {
      if chars[i] == '}' {
        in_comment = false;
      }
      i += 1;
    } else if chars[i] == '{' && i + 1 < chars.len() && chars[i + 1] == '$' {
      out.push('{');
      out.push('$');
      i += 2;
    } else if chars[i] == '{' {
      in_comment = true;
      i += 1;
    } else {
      out.push(chars[i]);
      i += 1;
    }
  }
  out
}

/// Parse a full CE Auto Assembler script into [`CeScript`].
pub fn parse_ce_script(script: &str) -> Result<CeScript, Box<dyn std::error::Error>> {
  let mut commands = Vec::new();
  let mut defines = std::collections::HashMap::new();
  let raw_lines: Vec<String> = strip_ce_block_comments(script).lines().map(|l| l.to_string()).collect();
  let mut i = 0;
  while i < raw_lines.len() {
    let raw_trimmed = raw_lines[i].trim().to_string();

    // Strip inline // comments before any parsing (// inside string
    // literals is rare in CE scripts and not worth special-casing).
    let trimmed = raw_trimmed.split("//").next().unwrap_or("").trim().to_string();

    // Skip empty lines and comments
    if trimmed.is_empty() {
      i += 1;
      continue;
    }

    // Preprocessor directives
    if trimmed.starts_with("{$") {
      let inner = trimmed[2..].trim_end_matches('}').trim();
      let lower = inner.to_lowercase();
      match lower.as_str() {
        "strict" => {
          commands.push(CeCommand::Strict);
        }
        "try" => {
          // Find matching {$EXCEPT} or {$EXCEPT n}
          let mut depth = 1;
          let mut body = Vec::new();
          i += 1;
          while i < raw_lines.len() && depth > 0 {
            let l = raw_lines[i].trim().to_string();
            if l.eq_ignore_ascii_case("{$try}") {
              depth += 1;
            }
            if let Ok(sub) = parse_line(&l, &defines) {
              body.extend(sub);
            }
            i += 1;
          }
          commands.push(CeCommand::TryExcept {
            body,
            handler: Vec::new(),
          });
        }
        "except" => {
          println!("Warning: stray {{$EXCEPT}} without matching {{$TRY}}");
        }
        _ => {
          println!("Warning: unknown preprocessor directive: {}", trimmed);
        }
      }
      i += 1;
      continue;
    }

    // struct / endStruct — skip
    if trimmed.to_lowercase().starts_with("struct ") {
      let mut depth = 1;
      i += 1;
      while i < raw_lines.len() && depth > 0 {
        let l = raw_lines[i].trim().to_string();
        if l.to_lowercase().starts_with("struct ") {
          depth += 1;
        } else if l.eq_ignore_ascii_case("endstruct") {
          depth -= 1;
        }
        i += 1;
      }
      commands.push(CeCommand::Nop);
      continue;
    }

    // Label definition: identifier+N?:  (may have code after colon)
    if let Some((label_cmd, after)) = try_parse_label(&trimmed) {
      commands.push(label_cmd);
      if let Some(rest) = after {
        if !rest.is_empty() {
          if let Ok(mut parsed) = parse_line(rest, &defines) {
            commands.append(&mut parsed);
          } else {
            commands.push(CeCommand::Assembly(rest.to_string()));
          }
        }
      }
      i += 1;
      continue;
    }

    // Data declarations: db, dw, dd, dq
    if trimmed.len() >= 2 {
      let lower = trimmed.to_lowercase();
      let rest = trimmed[2..].trim();
      if lower.starts_with("db ")
        && (is_ce_type_prefixed(rest) || !rest.starts_with('('))
      {
        if is_ce_type_prefixed(rest) {
          let val = parse_ce_number(rest).ok_or_else(|| format!("Invalid db value: {}", rest))?;
          commands.push(CeCommand::DataBytes(vec![val as u8]));
        } else {
          let bytes = parse_hex_bytes(rest)?;
          commands.push(CeCommand::DataBytes(bytes));
        }
        i += 1;
        continue;
      }
      if lower.starts_with("dw ")
        && (is_ce_type_prefixed(rest) || !rest.starts_with('('))
      {
        if let Some(val) = parse_ce_number(rest) {
          commands.push(CeCommand::DataWord(val as u16));
        } else {
          return Err(format!("Invalid dw value: {}", rest).into());
        }
        i += 1;
        continue;
      }
      if lower.starts_with("dd ")
        && (is_ce_type_prefixed(rest) || !rest.starts_with('('))
      {
        if let Some(val) = parse_ce_number(rest) {
          commands.push(CeCommand::DataDword(val as u32));
        } else {
          return Err(format!("Invalid dd value: {}", rest).into());
        }
        i += 1;
        continue;
      }
      if lower.starts_with("dq ")
        && (is_ce_type_prefixed(rest) || !rest.starts_with('('))
      {
        if let Some(val) = parse_ce_number(rest) {
          commands.push(CeCommand::DataQword(val as u64));
        } else {
          return Err(format!("Invalid dq value: {}", rest).into());
        }
        i += 1;
        continue;
      }
    }

    // Function-call style command.
    if let Ok(mut parsed) = parse_line(&trimmed, &defines) {
      commands.append(&mut parsed);
    }

    i += 1;
  }

  Ok(CeScript { commands, defines })
}

/// Try to parse a label definition (`name+N?:`). Returns the label command
/// and optionally the text after the colon.
fn try_parse_label(line: &str) -> Option<(CeCommand, Option<&str>)> {
  let line = line.trim();
  let colon = line.find(':')?;
  let label_part = &line[..colon].trim();
  if label_part.is_empty() {
    return None;
  }
  // Must start with a letter or underscore
  let first = label_part.chars().next()?;
  if !first.is_ascii_alphabetic() && first != '_' {
    return None;
  }
  // Parse optional offset: name+N
  let mut offset: i64 = 0;
  let name;
  if let Some(plus) = label_part.find('+') {
    name = label_part[..plus].trim().to_string();
    let off_tok = label_part[plus + 1..].trim();
    // Decimal first (existing scripts), then CE-style bare hex (`C` → 12).
    if let Some(n) = off_tok
      .parse::<i64>()
      .ok()
      .or_else(|| i64::from_str_radix(off_tok, 16).ok())
    {
      offset = n;
    } else {
      return None;
    }
  } else {
    name = label_part.to_string();
  }
  let after = line[colon + 1..].trim();
  let rest = if after.is_empty() { None } else { Some(after) };
  Some((CeCommand::LabelDef { name, offset }, rest))
}

fn parse_line(
  line: &str,
  defines: &std::collections::HashMap<String, String>,
) -> Result<Vec<CeCommand>, Box<dyn std::error::Error>> {
  let trimmed = line.trim();
  if trimmed.is_empty() || trimmed.starts_with("//") {
    return Ok(vec![CeCommand::Comment(trimmed.to_string())]);
  }

  // Preprocessor substitution (define)
  let expanded = if defines.is_empty() {
    trimmed.to_string()
  } else {
    let mut s = trimmed.to_string();
    for (key, val) in defines {
      s = s.replace(key, val);
    }
    s
  };

  // Check for function call pattern: name(arg1, arg2, ...)
  // Guard: only treat as function call if the text before '(' is a
  // valid CE command name (bare identifier).  CE type prefixes like
  // (float), (int), (double) in assembly lines contain non-alphanumeric
  // characters before '(' (such as ',' or ']') and should not be parsed
  // as function calls.
  if let Some(paren) = expanded.find('(') {
    let name = expanded[..paren].trim().to_lowercase();
    if name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
      if let Some(closing) = expanded.rfind(')') {
        let args_str = expanded[paren + 1..closing].trim();
        let args = split_ce_args(args_str);
        return parse_function(&name, &args, defines);
      }
    }
  }

  // Assembly line
  Ok(vec![CeCommand::Assembly(trimmed.to_string())])
}

/// Split comma-separated CE function arguments, respecting quotes.
fn split_ce_args(s: &str) -> Vec<String> {
  let mut args = Vec::new();
  let mut current = String::new();
  let mut in_quote = false;
  let mut quote_char = '"';

  for c in s.chars() {
    match c {
      '"' | '\'' => {
        if in_quote && c == quote_char {
          in_quote = false;
          current.push(c);
        } else if !in_quote {
          in_quote = true;
          quote_char = c;
          current.push(c);
        } else {
          current.push(c);
        }
      }
      ',' if !in_quote => {
        args.push(current.trim().to_string());
        current.clear();
      }
      _ => current.push(c),
    }
  }
  if !current.is_empty() {
    args.push(current.trim().to_string());
  }
  args
}

fn parse_function(
  name: &str,
  args: &[String],
  _defines: &std::collections::HashMap<String, String>,
) -> Result<Vec<CeCommand>, Box<dyn std::error::Error>> {
  match name {
    "label" => {
      if args.is_empty() {
        return Err("label requires a name argument".into());
      }
      Ok(vec![CeCommand::Label(parse_string_arg(&args[0]))])
    }
    "alloc" => {
      if args.len() < 2 {
        return Err("alloc(name, size[, preferredRegion]) requires at least 2 arguments".into());
      }
      let name = parse_string_arg(&args[0]);
      let size =
        parse_u64_arg(&args[1]).ok_or_else(|| format!("Invalid size: {}", args[1]))? as usize;
      let preferred = if args.len() > 2 { Some(parse_string_arg(&args[2])) } else { None };
      Ok(vec![CeCommand::Alloc {
        name,
        size,
        preferred_region: preferred,
      }])
    }
    "dealloc" => {
      if args.is_empty() {
        return Err("dealloc requires a name argument".into());
      }
      Ok(vec![CeCommand::Dealloc(parse_string_arg(&args[0]))])
    }
    "globalalloc" => {
      if args.len() < 2 {
        return Err("globalAlloc(name, size) requires 2 arguments".into());
      }
      let name = parse_string_arg(&args[0]);
      let size =
        parse_u64_arg(&args[1]).ok_or_else(|| format!("Invalid size: {}", args[1]))? as usize;
      Ok(vec![CeCommand::GlobalAlloc { name, size }])
    }
    "fullaccess" => {
      if args.len() < 2 {
        return Err("fullAccess(address, size) requires 2 arguments".into());
      }
      let address =
        parse_u64_arg(&args[0]).ok_or_else(|| format!("Invalid address: {}", args[0]))?;
      let size =
        parse_u64_arg(&args[1]).ok_or_else(|| format!("Invalid size: {}", args[1]))? as usize;
      Ok(vec![CeCommand::FullAccess { address, size }])
    }
    "registersymbol" => {
      if args.is_empty() {
        return Err("registerSymbol requires a name argument".into());
      }
      Ok(vec![CeCommand::RegisterSymbol(parse_string_arg(&args[0]))])
    }
    "unregistersymbol" => {
      if args.is_empty() {
        return Err("unregisterSymbol requires a name argument".into());
      }
      Ok(vec![CeCommand::UnregisterSymbol(parse_string_arg(&args[0]))])
    }
    "definebytes" | "definebytes()" => {
      if args.len() < 2 {
        return Err("defineBytes(name, \"hex_bytes\") requires 2 arguments".into());
      }
      let name = parse_string_arg(&args[0]);
      let hex_str = parse_string_arg(&args[1]);
      let bytes = parse_hex_pattern(&hex_str)?;
      Ok(vec![CeCommand::DefineBytes { name, bytes }])
    }
    "align" => {
      if args.is_empty() {
        return Err("align requires a size argument".into());
      }
      let size =
        parse_u64_arg(&args[0]).ok_or_else(|| format!("Invalid size: {}", args[0]))? as usize;
      Ok(vec![CeCommand::Align(size)])
    }
    "createthread" => {
      if args.is_empty() {
        return Err("createThread requires an address argument".into());
      }
      let address =
        parse_u64_arg(&args[0]).ok_or_else(|| format!("Invalid address: {}", args[0]))?;
      Ok(vec![CeCommand::CreateThread(address)])
    }
    "createthreadandwait" => {
      if args.is_empty() {
        return Err("createThreadAndWait requires an address argument".into());
      }
      let address =
        parse_u64_arg(&args[0]).ok_or_else(|| format!("Invalid address: {}", args[0]))?;
      Ok(vec![CeCommand::CreateThreadAndWait(address)])
    }
    "loadlibrary" => {
      if args.is_empty() {
        return Err("loadLibrary requires a filename argument".into());
      }
      Ok(vec![CeCommand::LoadLibrary(parse_string_arg(&args[0]))])
    }
    "loadbinary" => {
      if args.len() < 2 {
        return Err("loadBinary(address, filename) requires 2 arguments".into());
      }
      let address =
        parse_u64_arg(&args[0]).ok_or_else(|| format!("Invalid address: {}", args[0]))?;
      let path = parse_string_arg(&args[1]);
      Ok(vec![CeCommand::LoadBinary { address, path }])
    }
    "readmem" => {
      if args.len() < 2 {
        return Err("readmem(name, size) requires 2 arguments".into());
      }
      let name = parse_string_arg(&args[0]);
      let size =
        parse_u64_arg(&args[1]).ok_or_else(|| format!("Invalid size: {}", args[1]))? as usize;
      Ok(vec![CeCommand::ReadMem { name, size }])
    }
    "reassemble" => {
      if args.is_empty() {
        return Err("reassemble(name) requires 1 argument".into());
      }
      let name = parse_string_arg(&args[0]);
      Ok(vec![CeCommand::Reassemble { name }])
    }
    "aobscan" => {
      if args.len() < 2 {
        return Err("aobScan(name, pattern) requires 2 arguments".into());
      }
      let name = parse_string_arg(&args[0]);
      let pattern = parse_string_arg(&args[1]);
      Ok(vec![CeCommand::AobScan { name, pattern }])
    }
    "aobscanmodule" => {
      if args.len() < 3 {
        return Err("aobScanModule(name, module, pattern) requires 3 arguments".into());
      }
      let name = parse_string_arg(&args[0]);
      let module = parse_string_arg(&args[1]);
      let pattern = parse_string_arg(&args[2]);
      Ok(vec![CeCommand::AobScanModule { name, module, pattern }])
    }
    "aobscanregion" => {
      if args.len() < 4 {
        return Err("aobScanRegion(name, start, stop, pattern) requires 4 arguments".into());
      }
      let name = parse_string_arg(&args[0]);
      let start =
        parse_u64_arg(&args[1]).ok_or_else(|| format!("Invalid start: {}", args[1]))?;
      let stop = parse_u64_arg(&args[2]).ok_or_else(|| format!("Invalid stop: {}", args[2]))?;
      let pattern = parse_string_arg(&args[3]);
      Ok(vec![CeCommand::AobScanRegion {
        name,
        start,
        stop,
        pattern,
      }])
    }
    "aobscanregionmodule" => {
      if args.len() < 5 {
        return Err(
          "aobScanRegionModule(name, start, stop, module, pattern) requires 5 arguments".into(),
        );
      }
      let name = parse_string_arg(&args[0]);
      let start =
        parse_u64_arg(&args[1]).ok_or_else(|| format!("Invalid start: {}", args[1]))?;
      let stop =
        parse_u64_arg(&args[2]).ok_or_else(|| format!("Invalid stop: {}", args[2]))?;
      let module = parse_string_arg(&args[3]);
      let pattern = parse_string_arg(&args[4]);
      Ok(vec![CeCommand::AobScanRegionModule {
        name,
        start,
        stop,
        module,
        pattern,
      }])
    }
    "assert" => {
      if args.len() < 2 {
        return Err("assert(address, bytes) requires 2 arguments".into());
      }
      let address =
        parse_u64_arg(&args[0]).ok_or_else(|| format!("Invalid address: {}", args[0]))?;
      let bytes_str = parse_string_arg(&args[1]);
      let bytes = parse_hex_pattern(&bytes_str)?;
      Ok(vec![CeCommand::Assert { address, bytes }])
    }
    "include" => {
      if args.is_empty() {
        return Err("include requires a filename argument".into());
      }
      Ok(vec![CeCommand::Include(parse_string_arg(&args[0]))])
    }
    "write" => {
      if args.len() < 3 {
        return Err("write(address, value, type) requires 3 arguments".into());
      }
      let address =
        parse_u64_arg(&args[0]).ok_or_else(|| format!("Invalid address: {}", args[0]))?;
      let value =
        parse_u64_arg(&args[1]).ok_or_else(|| format!("Invalid value: {}", args[1]))?;
      let vt = parse_vt(&args[2]).ok_or_else(|| format!("Invalid type: {}", args[2]))?;
      Ok(vec![CeCommand::Write { address, value, vt }])
    }
    "freeze" => {
      if args.len() < 3 {
        return Err("freeze(address, value, type) requires 3 arguments".into());
      }
      let address =
        parse_u64_arg(&args[0]).ok_or_else(|| format!("Invalid address: {}", args[0]))?;
      let value =
        parse_u64_arg(&args[1]).ok_or_else(|| format!("Invalid value: {}", args[1]))?;
      let vt = parse_vt(&args[2]).ok_or_else(|| format!("Invalid type: {}", args[2]))?;
      Ok(vec![CeCommand::Freeze { address, value, vt }])
    }
    _ => {
      // Unknown function — treat as assembly.
      Ok(vec![CeCommand::Assembly(line_with_args(name, args))])
    }
  }
}

fn line_with_args(name: &str, args: &[String]) -> String {
  if args.is_empty() {
    name.to_string()
  } else {
    format!("{}({})", name, args.join(", "))
  }
}

/// All valid CE command names (lowercase for case-insensitive matching).
pub static CE_COMMANDS: &[&str] = &[
  "label", "alloc", "dealloc", "globalalloc", "fullaccess", "registersymbol", "unregistersymbol",
  "define", "definebytes", "align", "createthread", "createthreadandwait", "loadlibrary",
  "loadbinary", "readmem", "reassemble", "aobscan", "aobscanmodule", "aobscanregion", "aobscanregionmodule", "assert",
  "include", "write", "freeze",
];

/// Return completion suggestions for a given prefix (case-insensitive).
pub fn ce_completions(prefix: &str) -> Vec<String> {
  let lower = prefix.to_lowercase();
  CE_COMMANDS
    .iter()
    .filter(|cmd| cmd.starts_with(&lower))
    .map(|s| s.to_string())
    .collect()
}

/// Format a single CeCommand as a human-readable string.
pub fn format_command(cmd: &CeCommand, indent: usize) -> String {
  let pad = "  ".repeat(indent);
  match cmd {
    CeCommand::Label(name) => format!("{}label '{}'", pad, name),
    CeCommand::Alloc { name, size, preferred_region } => {
      if let Some(pref) = preferred_region {
        format!("{}alloc('{}', {}, {})", pad, name, size, pref)
      } else {
        format!("{}alloc('{}', {})", pad, name, size)
      }
    }
    CeCommand::Dealloc(name) => format!("{}dealloc('{}')", pad, name),
    CeCommand::GlobalAlloc { name, size } => {
      format!("{}globalAlloc('{}', {})", pad, name, size)
    }
    CeCommand::FullAccess { address, size } => {
      format!("{}fullAccess(0x{:x}, {})", pad, address, size)
    }
    CeCommand::RegisterSymbol(name) => format!("{}registerSymbol('{}')", pad, name),
    CeCommand::UnregisterSymbol(name) => format!("{}unregisterSymbol('{}')", pad, name),
    CeCommand::Define(name, text) => format!("{}define('{}', '{}')", pad, name, text),
    CeCommand::DefineBytes { name, bytes } => {
      format!("{}defineBytes('{}', [{} bytes])", pad, name, bytes.len())
    }
    CeCommand::Align(size) => format!("{}align({})", pad, size),
    CeCommand::CreateThread(address) => format!("{}createThread(0x{:x})", pad, address),
    CeCommand::CreateThreadAndWait(address) => {
      format!("{}createThreadAndWait(0x{:x})", pad, address)
    }
    CeCommand::LoadLibrary(path) => format!("{}loadLibrary('{}')", pad, path),
    CeCommand::LoadBinary { address, path } => {
      format!("{}loadBinary(0x{:x}, '{}')", pad, address, path)
    }
    CeCommand::ReadMem { name, size } => format!("{}readMem('{}', {})", pad, name, size),
    CeCommand::Reassemble { name } => format!("{}reassemble '{}'", pad, name),
    CeCommand::AobScan { name, pattern } => {
      format!("{}aobScan('{}', \"{}\")", pad, name, pattern)
    }
    CeCommand::AobScanModule { name, module, pattern } => {
      format!("{}aobScanModule('{}', '{}', \"{}\")", pad, name, module, pattern)
    }
    CeCommand::AobScanRegion { name, start, stop, pattern } => {
      format!(
        "{}aobScanRegion('{}', 0x{:x}, 0x{:x}, \"{}\")",
        pad, name, start, stop, pattern
      )
    }
    CeCommand::AobScanRegionModule {
      name,
      start,
      stop,
      module,
      pattern,
    } => {
      format!(
        "{}aobScanRegionModule('{}', 0x{:x}, 0x{:x}, '{}', \"{}\")",
        pad, name, start, stop, module, pattern
      )
    }
    CeCommand::Assert { address, bytes } => {
      let hex: Vec<String> = bytes.iter().map(|b| format!("{:02X}", b)).collect();
      format!("{}assert(0x{:x}, \"{}\")", pad, address, hex.join(" "))
    }
    CeCommand::Include(path) => format!("{}include('{}')", pad, path),
    CeCommand::Strict => format!("{}{{$STRICT}}", pad),
    CeCommand::TryExcept { body, handler } => {
      let mut s = format!("{}{{$TRY}}", pad);
      for c in body {
        s.push_str(&format!("\n{}", format_command(c, indent + 1)));
      }
      if !handler.is_empty() {
        s.push_str(&format!("\n{}{{$EXCEPT}}", pad));
        for c in handler {
          s.push_str(&format!("\n{}", format_command(c, indent + 1)));
        }
      }
      s
    }
    CeCommand::Write { address, value, vt } => {
      format!("{}write(0x{:x}, {}, {:?})", pad, address, value, vt)
    }
    CeCommand::Freeze { address, value, vt } => {
      format!("{}freeze(0x{:x}, {}, {:?})", pad, address, value, vt)
    }
    CeCommand::LabelDef { name, offset } => {
      if *offset == 0 {
        format!("{}  label \"{}\"", pad, name)
      } else {
        format!("{}  label \"{}\" +{}", pad, name, offset)
      }
    }
    CeCommand::DataBytes(bytes) => {
      let hex: Vec<String> = bytes.iter().map(|b| format!("{:02X}", b)).collect();
      format!("{}  db {}", pad, hex.join(" "))
    }
    CeCommand::DataWord(val) => format!("{}  dw {}", pad, val),
    CeCommand::DataDword(val) => format!("{}  dd {}", pad, val),
    CeCommand::DataQword(val) => format!("{}  dq {}", pad, val),
    CeCommand::Assembly(line) => format!("{}  {}", pad, line),
    CeCommand::Section(name) => format!("{}[{}]", pad, name),
    CeCommand::Comment(text) => {
      if text.is_empty() {
        String::new()
      } else {
        format!("{}//{}", pad, text)
      }
    }
    CeCommand::Nop => String::new(),
  }
}

/// Describe a CeScript for display (alias for format_script).
pub fn describe_ce_script(script: &CeScript) -> String {
  format_script(script)
}

/// Format an entire CeScript for display.
pub fn format_script(script: &CeScript) -> String {
  let mut out = String::new();
  for cmd in &script.commands {
    let line = format_command(cmd, 0);
    if !line.is_empty() {
      out.push_str(&line);
      out.push('\n');
    }
  }
  out
}

/// The address an `aobScan*` matched, or the reason there is none.
///
/// Free of the host so the decision can be checked on its own: which address a
/// pattern binds to, and what a script is told when it binds to nothing, is the
/// whole of what the four handlers share, and it is worth stating once.
fn aob_result(
  name: &str,
  addrs: &[usize],
  pattern: &str,
  searched: &str,
) -> Result<u64, String> {
  match addrs.first() {
    Some(&first) => Ok(first as u64),
    None => Err(format!(
      "aobScan '{}' found no match for '{}' in {}",
      name, pattern, searched
    )),
  }
}
#[cfg(test)]
mod tests {
  use super::*;

  /// A pattern that matches nothing must not come back as an address, and the
  /// message has to carry the two things a person needs to fix it: the pattern,
  /// and how much of the target was actually searched.  "no matches" alone left
  /// the script carrying on with a name bound to 0.
  #[test]
  fn an_aob_that_matches_nothing_is_an_error_naming_what_was_searched() {
    let e = aob_result("hit", &[], "DE AD BE EF", "sekiro.exe").unwrap_err();
    assert!(e.contains("hit"), "{}", e);
    assert!(e.contains("DE AD BE EF"), "{}", e);
    assert!(e.contains("sekiro.exe"), "{}", e);
  }

  /// Matches bind the first one found, as CE does, and the address is the real
  /// one rather than an index or a default.
  #[test]
  fn an_aob_binds_the_first_match_it_found() {
    assert_eq!(aob_result("hit", &[0x7ff6_4de1_42af], "90 90", "all memory"), Ok(0x7ff6_4de1_42af));
    assert_eq!(aob_result("hit", &[0x10, 0x20, 0x30], "90 90", "all memory"), Ok(0x10));
  }

  /// Address 0 is a legal address, and `bind_aob` must not confuse "matched at
  /// 0" with "matched nothing" -- the two used to be indistinguishable once the
  /// result was folded into an `unwrap_or(0)`.
  #[test]
  fn a_match_at_address_zero_is_still_a_match() {
    assert_eq!(aob_result("hit", &[0], "00 00", "all memory"), Ok(0));
  }

  /// Every `aobScan*` form has to go through the shared decision.  A handler that
  /// kept its own `if let Some(...) { } else { println!("no matches") }` would
  /// still parse, still compile, and still leave the name at 0.
  #[test]
  fn every_aob_handler_binds_through_the_shared_decision() {
    let src = include_str!("ce.rs");
    for handler in [
      "CeCommand::AobScan {",
      "CeCommand::AobScanModule {",
      "CeCommand::AobScanRegion {",
      "CeCommand::AobScanRegionModule {",
    ] {
      let arm = src.find(handler).unwrap_or_else(|| panic!("{} is gone", handler));
      // Up to the next arm at the same depth.
      let rest = &src[arm..];
      let end = rest[1..]
        .find("\n      CeCommand::")
        .map(|i| i + 1)
        .unwrap_or(rest.len());
      let body = &rest[..end];
      assert!(
        body.contains("self.bind_aob("),
        "{} must go through bind_aob, not decide for itself:\n{}",
        handler,
        body
      );
      assert!(
        !body.contains("no matches"),
        "{} still prints \"no matches\" instead of failing:\n{}",
        handler,
        body
      );
    }
  }

  /// `registerSymbol` on a name nothing has bound an address to has to be an
  /// error.  Registering it at 0 made every later use of the name read the null
  /// page, and the script failed somewhere far from the mistake.
  #[test]
  fn register_symbol_does_not_invent_an_address_for_an_unknown_name() {
    let src = include_str!("ce.rs");
    let arm = src
      .find("CeCommand::RegisterSymbol(name) => {")
      .expect("the registerSymbol arm is gone");
    let body = &src[arm..];
    let end = body[1..]
      .find("\n      CeCommand::")
      .map(|i| i + 1)
      .unwrap_or(body.len());
    let body = &body[..end];
    assert!(!body.contains("unwrap_or(0)"), "{}", body);
    assert!(
      body.contains("match self.symbols.get(name) {"),
      "{}",
      body
    );
    // `Label` seeds every name it sees with a placeholder 0, so treating only an
    // absent name as an error would still publish that 0 -- which is the case that
    // actually happens.
    assert!(body.contains("Some(&addr) if addr != 0"), "{}", body);
    assert!(
      body.contains("nothing has given it an address"),
      "{}",
      body
    );
  }
  #[test]
  fn parse_ce_number_hex_by_default() {
    assert_eq!(parse_ce_number("A2"), Some(0xA2));
    assert_eq!(parse_ce_number("a2"), Some(0xA2));
    assert_eq!(parse_ce_number("10"), Some(0x10));
    assert_eq!(parse_ce_number("0x1F"), Some(0x1F));
    assert_eq!(parse_ce_number("0X1f"), Some(0x1F));
    assert_eq!(parse_ce_number("0"), Some(0));
    assert_eq!(parse_ce_number("-5"), Some(-5));
    assert_eq!(parse_ce_number("zz"), None);
    assert_eq!(parse_ce_number(""), None);
  }

  #[test]
  fn parse_hex_bytes_hex_by_default() {
    assert_eq!(parse_hex_bytes("90").unwrap(), vec![0x90]);
    assert_eq!(parse_hex_bytes("0x0F 10").unwrap(), vec![0x0F, 0x10]);
    assert_eq!(parse_hex_bytes("90, 90, 90").unwrap(), vec![0x90, 0x90, 0x90]);
    assert!(parse_hex_bytes("1FF").is_err());
    assert!(parse_hex_bytes("zz").is_err());
  }

  #[test]
  fn parse_ce_number_type_prefixes() {
    // CE ConvertHexStrToRealStr: `(int)N`/`#N` are decimal, `(float)`/`(double)`
    // yield the raw bit pattern.
    assert_eq!(parse_ce_number("(int)120"), Some(120));
    assert_eq!(parse_ce_number("(Int)120"), Some(120));
    assert_eq!(parse_ce_number("#120"), Some(120));
    assert_eq!(parse_ce_number("#-5"), Some(-5));
    assert_eq!(parse_ce_number("(int)-5"), Some(-5));
    assert_eq!(parse_ce_number("(float)1.0"), Some(0x3F80_0000));
    assert_eq!(parse_ce_number("(double)1.0"), Some(0x3FF0_0000_0000_0000));
    // bare numbers stay hex
    assert_eq!(parse_ce_number("(int)"), None);
    assert_eq!(parse_ce_number("(int)zz"), None);
    assert_eq!(parse_ce_number("(float)zz"), None);
  }

  #[test]
  fn parse_data_directives_with_type_prefix() {
    let script = r#"
[ENABLE]
v_high_jump:
  dd (int)120
v_flag:
  dq (double)1.5
v_char:
  db (int)65
[Disable]
"#;
    let parsed = parse_ce_script(script).expect("script should parse");
    let dbg = format!("{:?}", parsed.commands);
    assert!(dbg.contains("DataDword(120)"), "dd (int)120 should be dword 120");
    assert!(
      dbg.contains(&format!("DataQword({})", 1.5f64.to_bits())),
      "dq (double)1.5 should be raw f64 bits"
    );
    assert!(dbg.contains("DataBytes([65])"), "db (int)65 should be byte 65");
    assert!(
      !dbg.contains("dd(int)"),
      "type-prefixed dd must not be mangled into an assembly line"
    );
  }

  #[test]
  fn strip_block_comments_multiline() {
    let s = "{\n  Game : target.exe\n}\nalloc(functions,4096,target.dll)";
    assert_eq!(strip_ce_block_comments(s), "\nalloc(functions,4096,target.dll)");
  }

  #[test]
  fn strip_block_comments_preserves_directives() {
    let s = "{$strict}\n{$lua} if syntaxcheck then return end {$asm}\nmov eax,1";
    assert_eq!(strip_ce_block_comments(s), s);
  }

  #[test]
  fn strip_block_comments_single_line() {
    let s = "mov ecx,1 { give weapon } mov edx,2";
    assert_eq!(strip_ce_block_comments(s), "mov ecx,1  mov edx,2");
  }

  #[test]
  fn parse_script_with_ce_block_comments() {
    let script = r#"
[ENABLE]
{
  Game Executable : target.exe
  Author          : Ken
}
alloc(functions, 4096, target.dll)
registersymbol(functions)
{
aobscanmodule(aob_fn_function_#1, target.dll, 48xxxxxxxx)
alloc(flg_function_#1, 8, target.dll)
registersymbol(flg_function_#1)
}
aobscanmodule(aob_fn_give_weapon, target.dll, 48xxxxxxxx)
alloc(flg_give_weapon, 8, target.dll)
registersymbol(flg_give_weapon)
alloc(arg_give_weapon, 8, target.dll)
registersymbol(arg_give_weapon)
flg_give_weapon:
  dq 0
arg_give_weapon:
  dq A2
functions:
lbl_begin_give_weapon:
  cmp qword ptr [flg_give_weapon],1
  jne lbl_off_give_weapon
lbl_off_give_weapon:
  mov qword ptr [flg_give_weapon],0
lbl_ret_functions:
ret
[Disable]
unregistersymbol(*)
dealloc(*)
"#;
    let parsed = parse_ce_script(script).expect("script should parse");
    let dbg = format!("{:?}", parsed.commands);
    assert!(dbg.contains("flg_give_weapon"));
    assert!(dbg.contains("arg_give_weapon"));
    assert!(dbg.contains("DataQword(162)"), "dq A2 should parse as hex");
    assert!(
      !dbg.contains("function_#1"),
      "function_#1 region must be stripped as a block comment"
    );
  }

  /// The whole point: what was overwritten comes back, from the address that
  /// was overwritten, with no arithmetic from the caller.
  #[test]
  fn journal_returns_what_a_patch_replaced() {
    let mut j = PatchJournal::default();
    j.record(0x1000, &[0xAA; 5]);
    assert_eq!(j.take_restore(0x1000), Some((0x1000, vec![0xAA; 5])));
    assert_eq!(j.take_restore(0x1000), None, "a restore happens once");
  }

  /// A patch written as several writes -- a jump and the padding after it -- is
  /// one region, restored in one piece. If these came back as two regions the
  /// script's single restore would only undo the first.
  #[test]
  fn journal_merges_writes_that_touch() {
    let mut j = PatchJournal::default();
    j.record(0x1000, &[0xE9, 0x01, 0x02, 0x03, 0x04]);
    j.record(0x1005, &[0x90; 7]);
    assert_eq!(j.regions(), vec![(0x1000, 12)]);
    assert_eq!(j.take_restore(0x1000), Some((0x1000, vec![0xE9, 1, 2, 3, 4, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90])));
  }

  /// The crash this exists to prevent: the enable replaced 28 bytes, the script
  /// saved 12, and the disable asks for 12. The journal has to hand back all 28
  /// -- restoring the script's 12 is what left the other 16 in the target's code.
  #[test]
  fn journal_reports_the_real_extent_not_the_scripts_guess() {
    let original: Vec<u8> = (0..28u8).collect();
    let mut j = PatchJournal::default();
    j.record(0x7FFF_F7C8_4FB0, &original);
    let (start, saved) = j.take_restore(0x7FFF_F7C8_4FB0).expect("the patch site is on file");
    assert_eq!(start, 0x7FFF_F7C8_4FB0);
    assert_eq!(saved.len(), 28, "the enable replaced 28 bytes, not the 12 the script assumed");
    assert_eq!(saved, original);
  }

  /// Bytes already on file win, or a second write over a live patch would file
  /// the patch as the original and the restore would put the patch back.
  #[test]
  fn journal_keeps_the_first_sight_of_a_byte() {
    let mut j = PatchJournal::default();
    j.record(0x1000, &[0x11, 0x22, 0x33, 0x44]);
    j.record(0x1002, &[0xEE, 0xEE]); // overlapping rewrite, as a re-run would
    assert_eq!(j.take_restore(0x1000), Some((0x1000, vec![0x11, 0x22, 0x33, 0x44])));
  }

  /// Two patches that do not touch stay separate, so restoring one leaves the
  /// other on file to be reported if the script never restores it.
  #[test]
  fn journal_keeps_a_gap_between_patches() {
    let mut j = PatchJournal::default();
    j.record(0x1000, &[0xAA; 4]);
    j.record(0x2000, &[0xBB; 4]);
    assert_eq!(j.regions(), vec![(0x1000, 4), (0x2000, 4)]);
    assert_eq!(j.take_restore(0x1800), None, "the gap between them is not ours to restore");
    assert_eq!(j.take_restore(0x2000), Some((0x2000, vec![0xBB; 4])));
    assert_eq!(j.regions(), vec![(0x1000, 4)], "and the other is still waiting to be restored");
  }

  /// A label pointing into the middle of its own patch: the bytes below the
  /// cursor are not written from there, but everything above it is.
  #[test]
  fn journal_hands_back_the_tail_when_the_cursor_is_inside_a_patch() {
    let mut j = PatchJournal::default();
    j.record(0x1000, &[0x10, 0x11, 0x12, 0x13, 0x14, 0x15]);
    let (start, saved) = j.take_restore(0x1003).expect("0x1003 is inside the patch");
    assert_eq!(start, 0x1000, "the region start is reported so the caller can trim");
    assert_eq!(saved[0x1003 - start as usize..], vec![0x13, 0x14, 0x15]);
  }

  #[test]
  fn journal_ignores_an_empty_patch() {
    let mut j = PatchJournal::default();
    j.record(0x1000, &[]);
    assert!(j.regions().is_empty());
    assert_eq!(j.take_restore(0x1000), None);
  }

  #[test]
  fn resolve_asm_symbol_with_hash() {
    use common::Process;
    let mut eng = CeEngine::new(std::sync::Arc::new(Host::new(Process::Unix(0))));
    eng.symbols.insert("flg_function_#1".to_string(), 0x1234);
    let out = eng.resolve_asm_symbols("cmp qword ptr [flg_function_#1],1");
    assert_eq!(out, "cmp qword ptr [0x1234],1");
  }

  // â”€â”€ refit_ip_relative â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  //
  // The bytes here are the ones that killed a real session: `mov rax,
  // [NieRAutomata.exe+0xF56180]` copied verbatim into a code cave, keeping the
  // displacement that was computed for the original site.

  /// The `mov rax, [NieRAutomata.exe+0xF56180]` from the captured crash, with
  /// the addresses it was actually assembled and executed at.
  const CRASH_INSTR: [u8; 7] = [0x48, 0x8b, 0x05, 0x06, 0x5b, 0x75, 0x00];
  const CRASH_SRC: u64 = 0x7ff6_b46d_0673;
  const CRASH_CAVE: u64 = 0x7ff6_b3dd_0007;
  const CRASH_TARGET: u64 = 0x7ff6_b4e2_6180;

  #[test]
  fn ip_rel_disp_is_recomputed_for_the_cave() {
    let out = refit_ip_relative(&CRASH_INSTR, CRASH_SRC, CRASH_TARGET, CRASH_CAVE)
      .expect("a rip-relative load is re-pointable");
    // Length and opcode must survive untouched: the cave has to stay exactly
    // as wide as the oldBytes it replaced.
    assert_eq!(out.len(), CRASH_INSTR.len());
    assert_eq!(&out[..3], &CRASH_INSTR[..3]);
    // 0x7ff6b4e26180 - (0x7ff6b3dd0007 + 7) = 0x1056172, little endian.
    assert_eq!(out[3..], [0x72, 0x61, 0x05, 0x01]);
    // And decoding it at the cave must reach the original target, which the
    // verbatim copy did not.
    let disp = i32::from_le_bytes([out[3], out[4], out[5], out[6]]);
    assert_eq!(CRASH_CAVE as i64 + 7 + disp as i64, CRASH_TARGET as i64);
  }

  #[test]
  fn ip_rel_refit_in_place_is_a_no_op() {
    let out = refit_ip_relative(&CRASH_INSTR, CRASH_SRC, CRASH_TARGET, CRASH_SRC)
      .expect("reassembling at the original address is always representable");
    assert_eq!(out, CRASH_INSTR.to_vec());
  }

  #[test]
  fn ip_rel_refit_refuses_when_the_tail_is_not_a_displacement() {
    // Trailing 0xffffffff would only be a disp32 if the instruction sat at
    // CRASH_SRC; the reported address says otherwise, so the assumption that
    // the field sits in the last four bytes does not hold.
    let bytes = [0x48, 0x8b, 0x05, 0xff, 0xff, 0xff, 0xff];
    assert_eq!(refit_ip_relative(&bytes, CRASH_SRC, 0x9999, CRASH_CAVE), None);
  }

  #[test]
  fn ip_rel_refit_refuses_a_target_out_of_rel32_range() {
    let bytes = [0x48, 0x8b, 0x05, 0x00, 0x10, 0x00, 0x00];
    // Displacement is genuine (0x1000 at 0x1000), but the cave is far too far
    // away for a 32-bit relative to reach.
    assert_eq!(refit_ip_relative(&bytes, 0x1000, 0x2007, 0x10_0000_0000), None);
  }

  #[test]
  fn ip_rel_refit_refuses_instructions_too_short_to_carry_one() {
    assert_eq!(refit_ip_relative(&[0x01, 0x18], 0x1000, 0x1002, 0x2000), None);
  }
}
