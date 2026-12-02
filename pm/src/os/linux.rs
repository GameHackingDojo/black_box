use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::sync::{OnceLock, RwLock};
use std::time::{Duration, Instant};

use common::Process;

use crate::{ModuleInfo, ProcInfo};

pub fn procs() -> Result<Vec<ProcInfo>, Box<dyn std::error::Error>> {
  let mut vec = Vec::new();
  for prc in procfs::process::all_processes()? {
    if let Ok(prc) = prc {
      if let Ok(info) = ProcInfo::from(Process::Unix(prc.pid)) {
        vec.push(info);
      }
    }
  }

  Ok(vec)
}

pub fn can_ptrace(pid: Option<i32>) -> Result<bool, Box<dyn std::error::Error>> {
  let pid = if let Some(id) = pid { rustix::process::Pid::from_raw(id) } else { None };
  let cap = rustix::thread::capabilities(pid)?;
  Ok(cap.effective.contains(rustix::thread::CapabilitySet::SYS_PTRACE))
}

pub fn is_running(pid: i32) -> bool { check_alive(pid) }

pub fn is_running_proc(pid: i32, _is_wine: bool) -> bool { check_alive(pid) }

/// End a process by pid without attaching to it.
///
/// This is post-mortem cleanup for a target that already crashed or detached:
/// there is no debugger handle and no operation mode to route through.  A
/// process that is already gone is reported as success so the caller can clear
/// its stale pid and move on.
pub fn terminate(pid: i32) -> Result<(), Box<dyn std::error::Error>> {
  if pid <= 0 {
    return Err(format!("invalid pid {pid}").into());
  }
  if unsafe { libc::kill(pid, libc::SIGKILL) } != 0 {
    let e = std::io::Error::last_os_error();
    if e.kind() == std::io::ErrorKind::NotFound {
      return Ok(());
    }
    return Err(e.into());
  }
  Ok(())
}

/// Adopt orphaned descendants so a target that a launcher reparents stays in
/// this host's process tree.  Yama's `ptrace_scope=1` only lets a debugger
/// attach to its own descendants, so losing an adopted target here makes every
/// later attach fail with EPERM.
pub(crate) fn become_child_subreaper() -> Result<(), Box<dyn std::error::Error>> {
  if unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) } != 0 {
    return Err(std::io::Error::last_os_error().into());
  }
  Ok(())
}

/// Capture a running process's launch spec (see [`crate::LaunchSpec`]).
///
/// Every field is one `/proc` read of a live process, done by the caller just
/// before it ends the target.  `cmdline` is not the original `execve` argument
/// vector on every target: a Wine process carries a Windows command line and a
/// native one may have rewritten `argv[0]`, so the resolved image and the
/// command line are handed to [`crate::launch_recipe`], which decides what the
/// host actually runs.  A missing `environ`/`cwd` (permissions, races with exit)
/// is tolerated: the rest of the spec is still useful.
pub fn launch_spec(pid: i32) -> Result<crate::LaunchSpec, Box<dyn std::error::Error>> {
  let argv = cmdline(pid)?;

  let image = std::fs::read_link(format!("/proc/{pid}/exe"))?.display().to_string();

  let env: Vec<(String, String)> = std::fs::read(format!("/proc/{pid}/environ"))
    .unwrap_or_default()
    .split(|b| *b == 0)
    .filter(|s| !s.is_empty())
    .filter_map(|kv| {
      let eq = kv.iter().position(|b| *b == b'=')?;
      Some((String::from_utf8_lossy(&kv[..eq]).into_owned(), String::from_utf8_lossy(&kv[eq + 1..]).into_owned()))
    })
    .collect();

  let cwd = std::fs::read_link(format!("/proc/{pid}/cwd")).ok().map(|p| p.display().to_string());

  let wine = is_wine_process(pid).unwrap_or(false) || argv.first().is_some_and(|a| crate::looks_like_windows_path(a));
  let loader = if wine { resolve_wine_loader(&image, &env) } else { None };
  if wine && loader.is_none() {
    return Err(format!("no Wine loader found beside the target image ({})", crate::strip_deleted(&image)).into());
  }

  crate::launch_recipe(&argv, &image, wine, loader, env, cwd)
}

/// The argument vector of a live process, as `/proc` stores it.
pub(crate) fn cmdline(pid: i32) -> Result<Vec<String>, Box<dyn std::error::Error>> {
  let raw = std::fs::read(format!("/proc/{pid}/cmdline"))?;
  Ok(raw.split(|b| *b == 0).filter(|s| !s.is_empty()).map(|s| String::from_utf8_lossy(s).into_owned()).collect())
}

/// The kernel's start tick of a process, used to tell a fresh handoff target
/// from an older process with the same name.
pub(crate) fn start_time(pid: i32) -> Option<u64> {
  parse_start_time(&std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?)
}

fn parse_start_time(stat: &str) -> Option<u64> {
  let after_comm = stat.rfind(')')? + 2;
  stat[after_comm..].split_whitespace().nth(19)?.parse().ok()
}

/// The host program that can replay a Wine target's captured command line.
///
/// `/proc/<pid>/exe` is the preloader, which is not runnable by itself; the
/// loader of the same bitness sits beside it (`wine64` next to a 64-bit
/// preloader, `wine` next to a 32-bit one), and the sibling `*-unix` directory
/// covers builds that keep the two bitnesses apart.  A Proton or distribution
/// prefix may instead publish `WINELOADER`, and a bare `wine` on the captured
/// `PATH` is the last resort.
fn resolve_wine_loader(image: &str, env: &[(String, String)]) -> Option<String> {
  let image = crate::strip_deleted(image);
  let image = image.as_str();
  let path = std::path::Path::new(image);
  let bits = image_bits(image).or_else(|| file_name_bits(path.file_name().and_then(|name| name.to_str())));
  let (preferred, other) = if bits == Some(64) { ("wine64", "wine") } else { ("wine", "wine64") };
  let dir = path.parent();
  let path_env = crate::captured_path(env);
  let mut candidates: Vec<std::path::PathBuf> = Vec::new();
  if let Some(dir) = dir {
    candidates.push(dir.join(preferred));
  }
  if let Some((_, loader)) = env.iter().find(|(k, _)| k == "WINELOADER") {
    candidates.push(std::path::PathBuf::from(loader));
  }
  if let (Some(dir), Some(parent)) = (dir, dir.and_then(|d| d.parent())) {
    if let Some(unix) = unix_dir_for(bits, dir.file_name().and_then(|n| n.to_str())) {
      candidates.push(parent.join(unix).join(preferred));
    }
  }
  candidates.extend(crate::path_candidates(preferred, path_env.as_deref()).into_iter().map(std::path::PathBuf::from));
  if let Some(dir) = dir {
    candidates.push(dir.join(other));
  }
  candidates.extend(crate::path_candidates(other, path_env.as_deref()).into_iter().map(std::path::PathBuf::from));
  let loader = candidates.into_iter().find(|p| crate::is_executable(p)).map(|p| p.display().to_string());
  eprintln!("[pm] Wine loader: image={image} class={} -> {}", bits.map_or_else(|| "unknown".to_string(), |b| b.to_string()), loader.as_deref().unwrap_or("none"));
  loader
}

/// The bitness named by a preloader's file name, for images whose ELF header
/// cannot be read (a deleted or replaced file leaves only `/proc`'s name).
fn file_name_bits(name: Option<&str>) -> Option<u32> {
  let name = name?.to_ascii_lowercase();
  if name.contains("wine64") {
    Some(64)
  } else if name.contains("wine") {
    Some(32)
  } else {
    None
  }
}

/// The Wine build directory holding loaders of `bits`, when the preloader is in
/// one of the split `i386-unix` / `x86_64-unix` directories.
fn unix_dir_for(bits: Option<u32>, name: Option<&str>) -> Option<&'static str> {
  match name? {
    "i386-unix" | "x86_64-unix" => Some(if bits == Some(64) { "x86_64-unix" } else { "i386-unix" }),
    _ => None,
  }
}

/// The bitness of a host ELF binary, read from its `EI_CLASS` byte.
fn image_bits(path: &str) -> Option<u32> {
  let mut file = std::fs::File::open(path).ok()?;
  let mut hdr = [0u8; 5];
  file.read_exact(&mut hdr).ok()?;
  if &hdr[..4] != b"\x7fELF" {
    return None;
  }
  match hdr[4] {
    1 => Some(32),
    2 => Some(64),
    _ => None,
  }
}

fn check_alive(pid: i32) -> bool {
  match std::fs::read_to_string(format!("/proc/{}/stat", pid)) {
    Ok(stat) => {
      if let Some(end) = stat.rfind(')') {
        let tail = stat[end + 1..].trim();
        let state = tail.chars().next().unwrap_or('?');
        if state == 'Z' || state == 'X' {
          // A zombie still carries its wait status: /proc/<pid>/stat field 52
          // (exit_code). Decode it before the parent reaps it.
          let exit_code = tail.split_whitespace().nth(49).and_then(|f| f.parse::<u32>().ok());
          match exit_code {
            Some(st) if (st & 0x7f) == 0 => {
              let code = (st >> 8) & 0xff;
              eprintln!("[check_alive] pid={} state={} (zombie/dead) exit_code={} -> exited with code {}", pid, state, st, code);
            }
            Some(st) => {
              let sig = st & 0x7f;
              let core = (st >> 7) & 1;
              eprintln!("[check_alive] pid={} state={} (zombie/dead) exit_code={} -> terminated by signal {} (core_dumped={})", pid, state, st, sig, core);
            }
            None => {
              eprintln!("[check_alive] pid={} state={} (zombie/dead)", pid, state);
            }
          }
          return false;
        }
        return true;
      }
      eprintln!("[check_alive] pid={} could not parse stat: {:?}", pid, &stat[..80.min(stat.len())]);
      false
    }
    Err(e) => {
      eprintln!("[check_alive] pid={} /proc read failed: {}", pid, e);
      false
    }
  }
}

pub fn proc(pid: i32) -> Result<ProcInfo, Box<dyn std::error::Error>> {
  let proc = procfs::process::Process::new(pid)?;

  // Reject zombies immediately — a zombie isn't truly running
  let stat = proc.stat()?;
  if stat.state == 'Z' || stat.state == 'X' || stat.state == 'x' {
    return Err("process is a zombie".into());
  }

  let path = proc.exe().ok().map(|p| p.display().to_string());
  let wine = is_wine_process(pid).unwrap_or_else(|_| {
    path.as_deref().map_or(false, |p| {
      let lower = p.to_lowercase();
      lower.contains("wine") || lower.ends_with(".exe")
    })
  });
  let root = proc.status().ok().map_or(false, |s| s.ruid == 0 || s.euid == 0);
  let name = if wine && crate::is_wine_loader_name(&stat.comm) {
    cmdline(pid).ok().and_then(|argv| crate::wine_program_name(&argv)).unwrap_or_else(|| stat.comm.to_string())
  } else {
    stat.comm.to_string()
  };
  Ok(ProcInfo { proc: Process::Unix(pid), name, id: pid, path, wine, root })
}

static MODS_CACHE: OnceLock<RwLock<HashMap<i32, (Instant, Vec<ModuleInfo>)>>> = OnceLock::new();

fn module_cache() -> &'static RwLock<HashMap<i32, (Instant, Vec<ModuleInfo>)>> { MODS_CACHE.get_or_init(|| RwLock::new(HashMap::new())) }

/// Cached /proc/<pid>/maps enumeration.  UI refresh threads re-read the module
/// list on every render tick; a target maps thousands of regions, making the raw
/// read both slow and a potential block on the target's mmap lock.  The list
/// rarely changes fast enough to matter for display/symbol resolution, so cache
/// per pid for a second before re-reading.
pub fn modules(pid: i32) -> Result<Vec<ModuleInfo>, Box<dyn std::error::Error>> {
  let now = Instant::now();
  {
    let g = module_cache().read().map_err(|e| e.to_string())?;
    if let Some((at, mods)) = g.get(&pid) {
      if now.duration_since(*at) < Duration::from_millis(1000) && !mods.is_empty() {
        return Ok(mods.clone());
      }
    }
  }
  let mods = modules_fresh(pid)?;
  {
    let mut w = module_cache().write().unwrap_or_else(|e| e.into_inner());
    if w.len() > 64 {
      w.clear();
    }
    w.insert(pid, (now, mods.clone()));
  }
  Ok(mods)
}

/// One `/proc/<pid>/maps` row, split once.
struct MapRow {
  start: usize,
  end: usize,
  file_off: usize,
  shared: bool,
  bracket: bool,
  name: Option<String>,
  path: Option<String>,
}

fn parse_map_row(line: &str) -> Option<MapRow> {
  let parts: Vec<&str> = line.split_whitespace().collect();
  if parts.len() < 5 {
    return None;
  }
  let mut range = parts[0].split('-');
  let start = usize::from_str_radix(range.next()?, 16).ok()?;
  let end = usize::from_str_radix(range.next()?, 16).ok()?;
  let shared = parts[1].as_bytes().get(3) == Some(&b's');
  let file_off = usize::from_str_radix(parts[2], 16).unwrap_or(0);
  let pathname = if parts.len() >= 6 { parts[5..].join(" ") } else { String::new() };
  let bracket = pathname.starts_with('[');
  let path = if pathname.is_empty() { None } else { Some(pathname) };
  let name = match path.as_deref() {
    None => None,
    Some(_) if bracket => None,
    Some(p) => Some(std::path::Path::new(p).file_name().and_then(|n| n.to_str()).unwrap_or(p).to_string()),
  };
  Some(MapRow { start, end, file_off, shared, bracket, name, path })
}

/// One open module run while walking the map sequence.
struct Run {
  name: String,
  path: Option<String>,
  start: usize,
  end: usize,
  /// First address past the image's declared extent.  Anonymous payload pages
  /// are absorbed into the run only while they stay below it; `None` when the
  /// image's own size is unknown (unreadable or non-image backing file).
  limit: Option<usize>,
}

impl From<Run> for ModuleInfo {
  fn from(r: Run) -> Self { ModuleInfo { name: r.name, path: r.path, address: r.start, size: r.end.saturating_sub(r.start) } }
}

fn run_start(row: &MapRow, extent_of: &impl Fn(&str) -> Option<usize>) -> Option<Run> {
  let name = row.name.clone()?;
  // Only a region mapped at file offset 0 sits at the image's base; for any
  // other anchor the declared extent cannot be placed relative to `row.start`.
  let limit = if row.file_off == 0 {
    row.path.as_deref().and_then(|p| extent_of(p)).map(|e| row.start.saturating_add(e))
  } else {
    None
  };
  Some(Run { name, path: row.path.clone(), start: row.start, end: row.end, limit })
}

/// Build module spans over the raw `/proc/<pid>/maps` sequence.
///
/// Two rules keep a span equal to the real image:
///
/// * **A shared mapping is a data buffer, never an image.**  Wine's
///   `memfd:wine-mapping` sections, `/dev/dri` buffers and POSIX shm all carry
///   the `s` permission bit, while PE/ELF images are always mapped private.  A
///   shared region closes the run, and never starts or extends one — otherwise
///   a one-page memfd buffer absorbs the contiguous heap beside it and reports
///   a 427 MB "module" that swallows ordinary heap results.
/// * **Absorption stops at the extent the backing file declares.**  A run
///   starts at a file-backed region and absorbs the contiguous anonymous pages
///   that follow it — under Wine those are the PE section payload pages, and
///   under a native loader they are `.bss`.  [`image_extent`] supplies the
///   image's own size, so the run ends where the image does instead of running
///   into whatever heap happens to abut it.
///
/// A run still ends at a gap, a bracketed region (`[heap]`, `[stack]`, ...), or
/// a differently-backed file, and far-apart mappings of the same file stay
/// separate spans.
fn module_spans(rows: &[MapRow], extent_of: impl Fn(&str) -> Option<usize>) -> Vec<ModuleInfo> {
  let mut modules: Vec<ModuleInfo> = Vec::new();
  let mut cur: Option<Run> = None;

  for row in rows {
    if row.shared {
      if let Some(run) = cur.take() {
        modules.push(run.into());
      }
      continue;
    }
    match cur.take() {
      None => cur = run_start(row, &extent_of),
      Some(mut run) => {
        if row.start == run.end && !row.bracket {
          match &row.name {
            Some(f) if *f == run.name => {
              run.end = row.end; // same file continues
              cur = Some(run);
            }
            Some(_) => {
              // A different image abuts directly: close this run, start that one.
              modules.push(run.into());
              cur = run_start(row, &extent_of);
            }
            None => match run.limit {
              Some(limit) if row.end <= limit => {
                // Anonymous image-payload page, inside the declared extent.
                run.end = row.end;
                cur = Some(run);
              }
              _ => modules.push(run.into()),
            },
          }
        } else {
          modules.push(run.into());
          if !row.bracket {
            cur = run_start(row, &extent_of);
          }
        }
      }
    }
  }
  if let Some(run) = cur {
    modules.push(run.into());
  }

  modules.sort_by_key(|m| m.address);
  modules
}

pub fn module_spans_from_rows(rows: &[crate::MapSpan]) -> Vec<ModuleInfo> {
  let rows: Vec<MapRow> = rows
    .iter()
    .map(|row| {
      let bracket = row.path.as_deref().is_some_and(|p| p.starts_with('['));
      let name = row.path.as_deref().filter(|_| !bracket).map(|p| std::path::Path::new(p).file_name().and_then(|n| n.to_str()).unwrap_or(p).to_string());
      MapRow { start: row.start, end: row.end, file_off: row.file_off, shared: row.shared, bracket, name, path: row.path.clone() }
    })
    .collect();
  module_spans(&rows, |p| image_extent(p))
}

fn modules_fresh(pid: i32) -> Result<Vec<ModuleInfo>, Box<dyn std::error::Error>> {
  use std::io::BufRead;

  let file = std::fs::File::open(format!("/proc/{}/maps", pid))?;
  let rows: Vec<MapRow> = std::io::BufReader::new(file).lines().map_while(Result::ok).filter_map(|l| parse_map_row(&l)).collect();
  Ok(module_spans(&rows, |p| image_extent(p)))
}

static EXTENT_CACHE: OnceLock<RwLock<HashMap<String, Option<usize>>>> = OnceLock::new();

fn extent_cache() -> &'static RwLock<HashMap<String, Option<usize>>> { EXTENT_CACHE.get_or_init(|| RwLock::new(HashMap::new())) }

/// Virtual extent an image declares for itself: PE `SizeOfImage`, or for ELF the
/// far end of its `PT_LOAD` segments measured from the segment that maps file
/// offset 0.
///
/// This is what bounds how far a module run may absorb the anonymous payload
/// pages after its file-backed anchor.  `None` when the path cannot be read (a
/// `memfd:` mapping, a deleted file) or does not hold an image; the run then
/// covers only its file-backed regions rather than guessing.  Cached per path,
/// since an image's declared size never changes.
fn image_extent(path: &str) -> Option<usize> {
  if let Ok(g) = extent_cache().read() {
    if let Some(v) = g.get(path) {
      return *v;
    }
  }
  let v = image_extent_uncached(path);
  if let Ok(mut w) = extent_cache().write() {
    if w.len() > 1024 {
      w.clear();
    }
    w.insert(path.to_string(), v);
  }
  v
}

const PROBE_LEN: usize = 0x400;

fn image_extent_uncached(path: &str) -> Option<usize> {
  let mut file = std::fs::File::open(path).ok()?;
  let mut head = [0u8; PROBE_LEN];
  let n = file.read(&mut head).ok()?;
  let head = &head[..n];
  if head.starts_with(b"MZ") {
    return pe_extent(&mut file, head);
  }
  if head.starts_with(b"\x7fELF") {
    return elf_extent(&mut file, head);
  }
  None
}

fn read_range(file: &mut std::fs::File, head: &[u8], off: usize, len: usize) -> Option<Vec<u8>> {
  if off.checked_add(len)? <= head.len() {
    return Some(head[off..off + len].to_vec());
  }
  file.seek(SeekFrom::Start(off as u64)).ok()?;
  let mut buf = vec![0u8; len];
  file.read_exact(&mut buf).ok()?;
  Some(buf)
}

fn u16_at(b: &[u8], off: usize) -> Option<u16> { Some(u16::from_le_bytes(b.get(off..off + 2)?.try_into().ok()?)) }

fn u32_at(b: &[u8], off: usize) -> Option<u32> { Some(u32::from_le_bytes(b.get(off..off + 4)?.try_into().ok()?)) }

fn u64_at(b: &[u8], off: usize) -> Option<u64> { Some(u64::from_le_bytes(b.get(off..off + 8)?.try_into().ok()?)) }

fn page_up(n: usize) -> usize { (n + 0xfff) & !0xfff }

/// `SizeOfImage` of a PE image, page-rounded up.  PE32 and PE32+ alike.
fn pe_extent(file: &mut std::fs::File, head: &[u8]) -> Option<usize> {
  let pe = read_range(file, head, u32_at(head, 0x3c)? as usize, 0x60)?;
  if !pe.starts_with(b"PE\0\0") {
    return None;
  }
  let magic = u16_at(&pe, 24)?;
  if magic != 0x10b && magic != 0x20b {
    return None;
  }
  let size_of_image = u32_at(&pe, 24 + 56)? as usize;
  (size_of_image > 0).then(|| page_up(size_of_image))
}

/// Far end of an ELF image's `PT_LOAD` segments, measured from the segment that
/// maps file offset 0, page-rounded up.  `.bss` lives inside `p_memsz`, so the
/// span covers it: the anonymous pages a loader maps right after the
/// file-backed segments are image payload, not heap.
fn elf_extent(file: &mut std::fs::File, head: &[u8]) -> Option<usize> {
  let is64 = head.get(4) == Some(&2);
  let (phoff, phentsize, phnum) = if is64 {
    (u64_at(head, 0x20)? as usize, u16_at(head, 0x36)? as usize, u16_at(head, 0x38)? as usize)
  } else {
    (u32_at(head, 0x1c)? as usize, u16_at(head, 0x2a)? as usize, u16_at(head, 0x2c)? as usize)
  };
  if phentsize == 0 || phnum == 0 || phnum > 128 {
    return None;
  }
  let ph = read_range(file, head, phoff, phentsize.checked_mul(phnum)?)?;
  let mut far = 0usize;
  let mut anchor: Option<usize> = None;
  for i in 0..phnum {
    let e = &ph[i * phentsize..(i + 1) * phentsize];
    if u32_at(e, 0)? != 1 {
      continue; // PT_LOAD
    }
    let (vaddr, memsz, offset) = if is64 {
      (u64_at(e, 16)? as usize, u64_at(e, 40)? as usize, u64_at(e, 8)? as usize)
    } else {
      (u32_at(e, 8)? as usize, u32_at(e, 20)? as usize, u32_at(e, 4)? as usize)
    };
    far = far.max(vaddr.saturating_add(memsz));
    if offset == 0 || anchor.is_none() {
      anchor = Some(vaddr);
    }
  }
  let anchor = anchor?;
  (far > anchor).then(|| page_up(far - anchor))
}

static WINE_CACHE: OnceLock<RwLock<HashMap<i32, (Instant, bool)>>> = OnceLock::new();

fn wine_cache() -> &'static RwLock<HashMap<i32, (Instant, bool)>> { WINE_CACHE.get_or_init(|| RwLock::new(HashMap::new())) }

/// Cached wine detection.  The unattached auto-attach scan calls this for every
/// process on every poll; Tier 2 reads the full /proc/<pid>/maps, a slow and
/// potentially blocking read repeated hundreds of times per scan.  Detection is
/// stable for a process lifetime, so cache per pid for a second.
pub fn is_wine_process(pid: i32) -> Result<bool, Box<dyn std::error::Error>> {
  let now = Instant::now();
  {
    let g = wine_cache().read().map_err(|e| e.to_string())?;
    if let Some((at, wine)) = g.get(&pid) {
      if now.duration_since(*at) < Duration::from_millis(1000) {
        return Ok(*wine);
      }
    }
  }
  let wine = is_wine_process_fresh(pid)?;
  {
    let mut w = wine_cache().write().unwrap_or_else(|e| e.into_inner());
    if w.len() > 64 {
      w.clear();
    }
    w.insert(pid, (now, wine));
  }
  Ok(wine)
}

fn is_wine_process_fresh(pid: i32) -> Result<bool, Box<dyn std::error::Error>> {
  // Tier 1: Fast path - check executable name in status file
  if let Ok(status) = std::fs::read_to_string(format!("/proc/{}/status", pid)) {
    if let Some(name_line) = status.lines().find(|l| l.starts_with("Name:")) {
      let name = name_line.trim_start_matches("Name:").trim();
      if name.to_lowercase().contains("wine") || name.ends_with(".exe") {
        return Ok(true);
      }
    }
  }

  // Tier 2: Check maps for Wine-specific libraries
  if let Ok(maps) = std::fs::read_to_string(format!("/proc/{}/maps", pid)) {
    // This regex-like approach is fast and specific
    let wine_signatures = ["/wine", "ntdll.dll", "kernel32.dll", "winex11.drv", "winemac.drv"];

    if wine_signatures.iter().any(|sig| maps.contains(sig)) {
      return Ok(true);
    }
  }

  // Tier 3: DLL heuristic - count .dll file mappings directly from maps.
  // (Not via modules(): modules() consults is_wine_process, which would recurse.)
  if let Ok(maps) = std::fs::read_to_string(format!("/proc/{}/maps", pid)) {
    let dll_count = maps.lines().filter(|l| l.to_lowercase().contains(".dll")).count();

    // If more than 2 DLL mappings, likely Wine (heuristic threshold)
    if dll_count > 2 {
      return Ok(true);
    }
  }

  Ok(false)
}

pub fn main_module(pid: i32) -> Result<ModuleInfo, Box<dyn std::error::Error>> {
  let info = proc(pid)?;
  if info.wine {
    let all = modules(pid)?;
    return all.into_iter().find(|m| m.path.as_deref().map(|p| p.ends_with(".exe")).unwrap_or(false)).ok_or_else(|| "Main module not found".into());
  }

  let exe_path = std::fs::read_link(format!("/proc/{}/exe", pid))?;
  let exe_path_str = exe_path.display().to_string();
  let all = modules(pid)?;
  all.into_iter().find(|m| m.path.as_deref() == Some(&exe_path_str)).ok_or_else(|| "Main module not found".into())
}

pub fn entry_point(pid: i32) -> Result<usize, Box<dyn std::error::Error>> {
  // A Wine target's auxv describes the loader, not the Windows program; its
  // entry point is the PE image's `AddressOfEntryPoint`.
  if is_wine_process(pid).unwrap_or(false) {
    if let Ok(ep) = entry_point_from_pe(pid) {
      return Ok(ep);
    }
  }
  entry_point_from_auxv(pid)
}

fn entry_point_from_auxv(pid: i32) -> Result<usize, Box<dyn std::error::Error>> {
  let data = std::fs::read(format!("/proc/{}/auxv", pid))?;
  let words = data.as_ptr() as *const usize;
  let count = data.len() / (2 * std::mem::size_of::<usize>());
  for i in 0..count {
    let typ = unsafe { words.add(i * 2).read() };
    let val = unsafe { words.add(i * 2 + 1).read() };
    if typ == 9 {
      return Ok(val);
    }
  }
  Err("AT_ENTRY not found in auxv".into())
}

fn entry_point_from_pe(pid: i32) -> Result<usize, Box<dyn std::error::Error>> {
  let main = main_module(pid)?;
  Ok(main.address + pe_entry_offset(main.path.as_deref())?)
}

/// The `AddressOfEntryPoint` of a PE image on disk, as a file-relative offset.
///
/// The image's headers are read from the module's file rather than target
/// memory: the entry point is needed before a target is attached, and only an
/// attach grants access to `/proc/<pid>/mem` (an internal-mode target is never
/// attached through the host at all).
fn pe_entry_offset(path: Option<&str>) -> Result<usize, Box<dyn std::error::Error>> {
  let path = path.ok_or("the main module has no file to parse")?;
  if path.starts_with("/memfd:") || path.contains(" (deleted)") {
    return Err(format!("the main module has no readable file: {path}").into());
  }
  let mut image = Vec::new();
  std::fs::File::open(path)?.read_to_end(&mut image)?;
  let at = |off: usize, len: usize| -> Result<&[u8], Box<dyn std::error::Error>> {
    image
      .get(off..off + len)
      .ok_or_else(|| format!("the image {path} is truncated at {off:#x}").into())
  };

  // Read DOS header (first 0x40 bytes should be enough for e_lfanew at offset 0x3C)
  let dos = at(0, 0x40)?;

  let e_lfanew = u32::from_le_bytes([dos[0x3C], dos[0x3D], dos[0x3E], dos[0x3F]]) as usize;
  if e_lfanew == 0 {
    return Err("Invalid PE: e_lfanew is 0".into());
  }

  // Read PE signature + file header + enough of optional header for AddressOfEntryPoint
  let pe_offset = e_lfanew;
  // PE sig (4) + file header (20) + optional header starts + AddressOfEntryPoint (offset 0x10)
  let need = 4 + 20 + 0x10 + 4;
  let pe = at(pe_offset, need)?;

  // Validate PE signature
  if &pe[0..4] != b"PE\0\0" {
    return Err("Invalid PE signature".into());
  }

  // AddressOfEntryPoint is at offset 0x10 from start of optional header
  let opt_start = 4 + 20;
  let aep = u32::from_le_bytes([pe[opt_start + 0x10], pe[opt_start + 0x11], pe[opt_start + 0x12], pe[opt_start + 0x13]]);
  if aep == 0 {
    return Err("PE AddressOfEntryPoint is 0".into());
  }

  Ok(aep as usize)
}

// fn find_desktop_icon(process_name: &str) -> Option<String> {
//   let desktop_dirs = ["/usr/share/applications", "/usr/local/share/applications", &format!("{}/.local/share/applications", std::env::var("HOME").unwrap())];

//   for dir in desktop_dirs.iter() {
//     if let Ok(entries) = std::fs::read_dir(dir) {
//       for entry in entries.flatten() {
//         if let Ok(content) = std::fs::read_to_string(entry.path()) {
//           // Simple matching: check if the .desktop file Exec line contains our process
//           if content.contains(&format!("Exec={}", process_name)) || content.contains(&format!("Exec=/usr/bin/{}", process_name)) {
//             // Extract Icon= line
//             if let Some(icon_line) = content.lines().find(|l| l.starts_with("Icon=")) {
//               return Some(icon_line.replace("Icon=", "").to_string());
//             }
//           }
//         }
//       }
//     }
//   }
//   None
// }

#[cfg(test)]
mod tests {
  use super::*;

  fn anon(start: usize, end: usize) -> MapRow { MapRow { start, end, file_off: 0, shared: false, bracket: false, name: None, path: None } }

  fn backed(start: usize, end: usize, file_off: usize, path: &str, shared: bool) -> MapRow {
    let name = std::path::Path::new(path).file_name().and_then(|n| n.to_str()).unwrap_or(path).to_string();
    MapRow { start, end, file_off, shared, bracket: false, name: Some(name), path: Some(path.to_string()) }
  }

  fn spans(rows: &[MapRow], extent: Option<usize>) -> Vec<(String, usize, usize)> {
    module_spans(rows, move |_| extent).into_iter().map(|m| (m.name, m.address, m.size)).collect()
  }

  #[test]
  fn start_time_is_read_after_the_process_name() {
    let stat = format!("1234 (start.exe /exec) S {} 998877 1 2", "0 ".repeat(18));
    assert_eq!(parse_start_time(&stat), Some(998877));
    assert_eq!(parse_start_time("1234 (broken"), None);
  }

  #[test]
  fn parse_map_row_splits_perms_offset_and_path() {
    let r = parse_map_row("06470000-06480000 rwxs 001c0000 00:01 28646 /memfd:wine-mapping (deleted)").unwrap();
    assert!(r.shared);
    assert_eq!(r.start, 0x06470000);
    assert_eq!(r.end, 0x06480000);
    assert_eq!(r.file_off, 0x1c0000);
    assert_eq!(r.name.as_deref(), Some("memfd:wine-mapping (deleted)"));

    let r = parse_map_row("00400000-00401000 r-xp 00000000 103:03 101089590 /home/ken/Programs/Generals Zero Hour/Data/generals.exe").unwrap();
    assert!(!r.shared);
    assert_eq!(r.name.as_deref(), Some("generals.exe"));

    let r = parse_map_row("00939000-00a70000 rwxp 00000000 00:00 0 ").unwrap();
    assert!(!r.shared && !r.bracket);
    assert_eq!(r.name, None);
    assert_eq!(r.path, None);

    let r = parse_map_row("02400000-02500000 rw-p 00000000 00:00 0 [heap]").unwrap();
    assert!(r.bracket);
    assert_eq!(r.name, None);
  }

  #[test]
  fn anonymous_payload_is_absorbed_only_inside_the_declared_extent() {
    let rows = vec![
      backed(0x400000, 0x401000, 0, "/g/generals.exe", false),
      anon(0x401000, 0x939000),
      anon(0x939000, 0xa70000),
      backed(0xa70000, 0xa71000, 0x626000, "/g/generals.exe", false),
      anon(0xa71000, 0xa77000),
      anon(0xa77000, 0xa7a000),
      anon(0xa7a000, 0xa80000),
      anon(0xa80000, 0xb80000),
      backed(0xd80000, 0xe43000, 0, "/wine/nls/locale.nls", false),
    ];
    assert_eq!(
      spans(&rows, Some(0x67a000)),
      vec![
        ("generals.exe".to_string(), 0x400000, 0x67a000),
        ("locale.nls".to_string(), 0xd80000, 0xc3000),
      ]
    );
  }

  #[test]
  fn an_unreadable_backing_file_keeps_the_run_to_its_file_backed_regions() {
    let rows = vec![backed(0x1430000, 0x1574000, 0, "/memfd:wine-mapping (deleted)", false), anon(0x1574000, 0x1580000), anon(0x1580000, 0x1700000)];
    assert_eq!(spans(&rows, None), vec![("memfd:wine-mapping (deleted)".to_string(), 0x1430000, 0x144000)]);
  }

  #[test]
  fn a_shared_mapping_never_becomes_a_module() {
    let rows = vec![backed(0x6470000, 0x6480000, 0x1c0000, "/memfd:wine-mapping (deleted)", true), anon(0x6480000, 0x7560000), backed(0x7560000, 0x8560000, 0, "/dev/dri/renderD128", true)];
    assert!(spans(&rows, Some(0x100000)).is_empty());
  }

  #[test]
  fn a_shared_mapping_closes_the_open_run() {
    let rows = vec![backed(0x1000, 0x2000, 0, "/lib/a.so", false), anon(0x2000, 0x3000), backed(0x3000, 0x4000, 0, "/memfd:wine-mapping (deleted)", true), anon(0x4000, 0x5000)];
    assert_eq!(spans(&rows, Some(0x10000)), vec![("a.so".to_string(), 0x1000, 0x2000)]);
  }

  #[test]
  fn the_same_file_mapped_twice_stays_two_spans() {
    let rows = vec![backed(0x1000, 0x2000, 0, "/wine/c_10000.nls", false), anon(0x2000, 0x3000), backed(0x4000, 0x5000, 0, "/wine/c_10000.nls", false)];
    assert_eq!(
      spans(&rows, Some(0x4000)),
      vec![("c_10000.nls".to_string(), 0x1000, 0x2000), ("c_10000.nls".to_string(), 0x4000, 0x1000)]
    );
  }

  #[test]
  fn a_bracketed_region_never_starts_or_extends_a_run() {
    let rows = vec![MapRow { start: 0x2000, end: 0x3000, file_off: 0, shared: false, bracket: true, name: None, path: Some("[heap]".to_string()) }, anon(0x3000, 0x4000)];
    assert!(spans(&rows, Some(0x10000)).is_empty());
  }

  fn write_temp(name: &str, bytes: &[u8]) -> String {
    let path = std::env::temp_dir().join(format!("pm_extent_{}_{}", std::process::id(), name));
    std::fs::write(&path, bytes).unwrap();
    path.to_string_lossy().into_owned()
  }

  #[test]
  fn pe_extent_reads_size_of_image() {
    let mut pe = vec![0u8; 0x100];
    pe[..2].copy_from_slice(b"MZ");
    pe[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    pe[0x80..0x84].copy_from_slice(b"PE\0\0");
    pe[0x98..0x9a].copy_from_slice(&0x10bu16.to_le_bytes());
    pe[0xd0..0xd4].copy_from_slice(&0x67902fu32.to_le_bytes());
    let path = write_temp("image.exe", &pe);
    assert_eq!(image_extent(&path), Some(0x67a000));
    std::fs::remove_file(&path).ok();
  }

  #[test]
  fn pe_entry_offset_reads_address_of_entry_point() {
    let mut pe = vec![0u8; 0x100];
    pe[..2].copy_from_slice(b"MZ");
    pe[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    pe[0x80..0x84].copy_from_slice(b"PE\0\0");
    pe[0x98..0x9a].copy_from_slice(&0x10bu16.to_le_bytes());
    pe[0xa8..0xac].copy_from_slice(&0x1260u32.to_le_bytes());
    let path = write_temp("entry.exe", &pe);
    assert_eq!(pe_entry_offset(Some(&path)).unwrap(), 0x1260);
    std::fs::remove_file(&path).ok();
  }

  #[test]
  fn an_image_without_a_readable_file_has_no_entry() {
    assert!(pe_entry_offset(None).is_err());
    assert!(pe_entry_offset(Some("/memfd:wine-mapping (deleted)")).is_err());
  }

  #[test]
  fn elf_extent_covers_the_bss_inside_p_memsz() {
    let mut elf = vec![0u8; 0x100];
    elf[..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[0x20..0x28].copy_from_slice(&64u64.to_le_bytes());
    elf[0x36..0x38].copy_from_slice(&56u16.to_le_bytes());
    elf[0x38..0x3a].copy_from_slice(&1u16.to_le_bytes());
    elf[64..68].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf[72..80].copy_from_slice(&0u64.to_le_bytes()); // p_offset
    elf[80..88].copy_from_slice(&0u64.to_le_bytes()); // p_vaddr
    elf[104..112].copy_from_slice(&0x2345u64.to_le_bytes()); // p_memsz
    let path = write_temp("image.so", &elf);
    assert_eq!(image_extent(&path), Some(0x3000));
    std::fs::remove_file(&path).ok();
  }

  #[test]
  fn a_non_image_file_declares_no_extent() {
    let path = write_temp("plain.bin", &[0x41u8; 64]);
    assert_eq!(image_extent(&path), None);
    std::fs::remove_file(&path).ok();
  }

  fn fake_loader(dir: &std::path::Path, name: &str, class: u8) -> String {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join(name);
    let mut elf = vec![0u8; 16];
    elf[..4].copy_from_slice(b"\x7fELF");
    elf[4] = class;
    std::fs::write(&path, elf).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path.to_string_lossy().into_owned()
  }

  fn loader_temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("pm_loader_{}_{}", std::process::id(), tag));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
  }

  #[test]
  fn a_64_bit_preloader_replays_through_wine64() {
    let dir = loader_temp_dir("x64");
    let preloader = fake_loader(&dir, "wine64-preloader", 2);
    fake_loader(&dir, "wine", 1);
    fake_loader(&dir, "wine64", 2);
    assert!(resolve_wine_loader(&preloader, &[]).unwrap().ends_with("/wine64"));
    std::fs::remove_dir_all(&dir).ok();
  }

  #[test]
  fn a_preloader_whose_header_cannot_be_read_is_classified_by_its_name() {
    let dir = loader_temp_dir("deleted");
    let preloader = dir.join("wine64-preloader").display().to_string();
    fake_loader(&dir, "wine", 1);
    fake_loader(&dir, "wine64", 2);
    assert_eq!(file_name_bits(Some("wine64-preloader")), Some(64));
    assert_eq!(file_name_bits(Some("wine-preloader")), Some(32));
    assert!(resolve_wine_loader(&format!("{preloader} (deleted)"), &[]).unwrap().ends_with("/wine64"));
    std::fs::remove_dir_all(&dir).ok();
  }

  #[test]
  fn a_32_bit_preloader_replays_through_wine() {
    let dir = loader_temp_dir("x86");
    let preloader = fake_loader(&dir, "wine-preloader", 1);
    fake_loader(&dir, "wine64", 2);
    fake_loader(&dir, "wine", 1);
    assert!(resolve_wine_loader(&preloader, &[]).unwrap().ends_with("/wine"));
    std::fs::remove_dir_all(&dir).ok();
  }

  /// Proton keeps a 64-bit loader inside `i386-unix`; a build that splits the
  /// loaders moves it to `x86_64-unix`, and that directory must be searched by
  /// bitness rather than "the other one".
  #[test]
  fn a_split_build_finds_the_loader_by_bitness() {
    let root = loader_temp_dir("split");
    let dir = root.join("i386-unix");
    let preloader = fake_loader(&dir, "wine64-preloader", 2);
    let loader = fake_loader(&root.join("x86_64-unix"), "wine64", 2);
    assert_eq!(resolve_wine_loader(&preloader, &[]).unwrap(), loader);
    std::fs::remove_dir_all(&root).ok();
  }

  #[test]
  fn a_loader_published_in_the_environment_wins_over_a_wrong_class_neighbour() {
    let dir = loader_temp_dir("env");
    let preloader = fake_loader(&dir, "wine64-preloader", 2);
    fake_loader(&dir, "wine", 1);
    let published = fake_loader(&dir, "custom-wine64", 2);
    let env = vec![("WINELOADER".to_string(), published.clone())];
    assert_eq!(resolve_wine_loader(&preloader, &env).unwrap(), published);
    std::fs::remove_dir_all(&dir).ok();
  }
}
