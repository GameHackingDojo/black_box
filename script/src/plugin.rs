//! Loading plugins: built-in ones ship inside the executable, all of them live
//! as files in one directory, and the host asks them questions through the
//! component model.
//!
//! # The shape of the relationship
//!
//! A plugin is a file. It is instantiated once, asked for its revision, asked
//! for what it offers, and then left alone. Nothing here re-instantiates on a
//! call, nothing here hands a plugin a pointer to host memory, and nothing here
//! runs plugin code on the thread that draws a window. A plugin that traps takes
//! down its own instance, not the application.
//!
//! # Why a plugin carries a revision at all
//!
//! Because the built-in ones are deployed from inside the executable into a
//! directory the user also has write access to, and those two can disagree. The
//! cases that matter are all silent without a version: a user's copy is a
//! revision behind and its templates do not appear because they do not exist in
//! it; a user's copy is newer than the executable that wrote it and gets
//! overwritten on every launch. A byte comparison cannot tell those apart -- it
//! can only say "different" -- so the version is asked for and compared.
//!
//! # Failure is reported, not fatal
//!
//! A plugin directory is somewhere a user can put a file that is not a plugin, or
//! a plugin built against an older interface. Neither is a reason to refuse to
//! start. `load_dir` therefore returns the plugins that loaded alongside the
//! ones that did not and why, and the caller decides what to do about the second
//! list -- which is usually show it, because a plugin that silently did not load
//! looks exactly like a plugin that was never installed.
//!
//! # Plugins that ask the user things
//!
//! A template's text is not in the list of templates. It is produced by a second
//! call, `render`, on an instance kept for the purpose, and that call may open
//! windows: the plugin asks where to inject, what to call it, and builds its
//! output from the answers.
//!
//! Two consequences run through everything below, and both are structural rather
//! than a matter of care at the call site. First, the host has to define the
//! functions a world that imported nothing now imports: two of them ask the user
//! questions, and the rest answer the *machine facts* a render depends on -- what
//! process is attached, what the modules and symbols are, what the bytes at an
//! address decode to. Second, and more awkward, **the call blocks**, so it cannot
//! happen on a thread that is supposed to be drawing the dialog it is waiting
//! for. That is why rendering goes through [`render`], which loads its own
//! instance, rather than through the instance [`load_all`] returns: a `Store` is
//! `Send` but not `Sync`, so a plugin has to be moved to a worker or copied to
//! one, and copying is cheap because the engine caches compiled modules.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use wasmtime::component::{Component, Linker, Val};
use wasmtime::{Engine, Store, StoreContextMut};

use crate::machine::Machine;

/// The interface every plugin exports, at the version the host speaks.
///
/// Spelled out in one place and used everywhere it is named, including the
/// failure messages: a plugin that fails to instantiate reports which interface
/// was missing, and that string has to be the same one the linker was looking
/// for or the message is worse than useless.
pub const PLUGIN_INTERFACE: &str = "black-box:plugins/plugin@1.0.0";

/// The interface a plugin may call back into.
///
/// The host has to *define* this one; it is the mirror image of
/// [`PLUGIN_INTERFACE`]. Both names live here so that the two halves of the
/// contract cannot drift apart in the source without a test noticing.
///
/// The interface grows and the frozen `plugin` interface does not: the set of
/// questions a render may ask (the dialogs and the machine facts) is the host's
/// to widen, and a plugin built against an older host-dialog set keeps loading
/// because the linker only has to satisfy what it actually imports.
pub const HOST_INTERFACE: &str = "black-box:plugins/host@1.0.0";

/// Something a plugin asked the host to show the user.
///
/// A closed set rather than free-form callbacks, because this is a value that
/// gets sent across a thread boundary and has to be nameable there. A host that
/// cannot answer one of these says so rather than inventing an answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dialog {
  /// `default` seeds the box. A cancelled query and an empty answer are
  /// different outcomes, which is why the answer is an `Option` below.
  InputQuery { title: String, prompt: String, default: String },
  /// `offer_cancel` is "is there a No button", not "which buttons".
  MsgBox { title: String, message: String, offer_cancel: bool },
}

/// The host's answer to a [`Dialog`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
  /// `None` when the user cancelled.
  Text(Option<String>),
  /// `true` when the user accepted.
  Acknowledged(bool),
}

/// The host's side of the dialog contract.
///
/// A trait rather than a closure so the store data is `Send + Sync` for a reason
/// a reader can see, and so a host can implement it however it likes -- a test
/// answers from a list, the application answers from a GTK window.
pub trait Prompter: Send + Sync + 'static {
  /// Put `dialog` in front of the user and return what they said.
  ///
  /// Called on whatever thread called into the plugin, and **blocks until the
  /// user answers**. An implementation that returns without asking has to
  /// return a real answer rather than nothing, because the plugin is waiting.
  fn ask(&self, dialog: Dialog) -> Answer;
}

/// A prompter that refuses, for the calls that must never open a window.
///
/// Listing templates and asking for a version both happen at launch, on the
/// application's own startup path, and a plugin that opens a dialog from either
/// of them would put a modal in front of a user who has not asked for one -- on
/// every launch, before the main window has a parent to attach it to. So the
/// host installs this instead of a real one, and a plugin that tries to ask
/// something gets a trap it can see in a test rather than a window in a user's
/// face.
///
/// Returning a trap rather than a default answer is the point. An empty string
/// would let a plugin sail past the call and generate a template full of
/// placeholders, which is the failure this whole mechanism exists to remove.
pub struct NoDialogs;

impl Prompter for NoDialogs {
  fn ask(&self, dialog: Dialog) -> Answer {
    panic!("a plugin asked the user something ({dialog:?}) during a call that is not allowed to open a window");
  }
}

/// What a plugin's store carries.
///
/// Not `()`. A host function needs somewhere to reach the thing that can open a
/// window, and the store is the only per-instance state a component has -- so it
/// goes here rather than in a global, which means two plugins in two instances
/// cannot see each other's prompter. The machine facts a template render can ask
/// about are per-render state of a different kind (what process, what address,
/// what modules) and they travel in the same bag: a render is one synchronous
/// burst, and the machine it sees is the machine it was handed.
pub struct HostState {
  prompter: Arc<dyn Prompter>,
  machine: Machine,
}

impl HostState {
  fn new(prompter: Arc<dyn Prompter>) -> Self { Self { prompter, machine: Machine::default() } }  fn with_machine(prompter: Arc<dyn Prompter>, machine: Machine) -> Self { Self { prompter, machine } }
}

// ── The host functions, as wasmtime sees them ────────────────────────────────────────────────────────────
//
// The signatures below are not chosen; they are read off the WIT. Wasmtime does
// the canonical-ABI lifting -- each `string` arrives as an owned `String`, and a
// `u64` arrives as a real `` arrives as a real `u64` -- so these read like the WIT they implement
// rather than like the core wasm underneath. That is the whole reason to use
// `func_wrap` with typed values here: the alternative is hand-rolling `(ptr,
// len)` pairs and a return area, and getting either wrong is a trap in the
// guest or a wild read in the host, neither of which names the mistake.

/// `host.input-query(title, prompt, default) -> option<string>`
///
/// The `Result` and the one-element tuple are both `func_wrap`'s requirements and
/// neither is the WIT's, which is worth spelling out because getting either wrong
/// produces a compile error that says only `ComponentNamedList is not satisfied`
/// and names neither of them.
///
///   * The `Result` is so a host that genuinely cannot answer can trap the guest
///     with a message. Neither of these ever does: a host that cannot show a
///     window returns a cancellation, which is a real answer the plugin can act
///     on, rather than a trap that loses the plugin's whole render.
///   * The tuple is because the parameters and the results are both a *list of
///     named types*, and the list is spelled as a Rust tuple. A one-result
///     function is `(T,)`, not `T`. Writing `T` looks like the obvious thing and
///     is the shape of a `Func::call`, not of a host function.
fn host_input_query(store: StoreContextMut<HostState>, (title, prompt, default): (String, String, String)) -> Result<(Option<String>,), wasmtime::Error> {
  Ok((match store.data().prompter.ask(Dialog::InputQuery { title, prompt, default }) {
    Answer::Text(t) => t,
    // A host that answered an input query with an acknowledgement has not
    // understood the question. Reporting "cancelled" is the safe reading: the
    // template inserts nothing, which is visible and recoverable, rather than
    // inserting a half-answered script.
    Answer::Acknowledged(_) => None,
  },))
}

/// `host.msg-box(title, message, offer-cancel) -> bool`
///
/// Same shape and the same reasons as [`host_input_query`]. A `bool` result
/// comes back in a register rather than through a return area, and wasmtime
/// lifts it to a real `bool` rather than to an `i32`, so the guest gets the
/// canonical encoding for free -- which is the entire reason the host functions
/// are written this way and not as pointer arithmetic.
fn host_msg_box(store: StoreContextMut<HostState>, (title, message, offer_cancel): (String, String, bool)) -> Result<(bool,), wasmtime::Error> { Ok((matches!(store.data().prompter.ask(Dialog::MsgBox { title, message, offer_cancel }), Answer::Acknowledged(true)),)) }

// ── The machine facts ──────────────────────────────────────────────────────
//
// The sixteen functions below share one shape: each reads [`HostState`]'s
// [`Machine`] and answers from it, and each answer is a pure function of the
// snapshot, so a guest that calls them twice (the templates call most of them
// exactly once per placeholder) gets the same answer both times. A host that
// loaded the plugin for *listing* rather than rendering carries a
// [`Machine::default`], and every one of these then answers empty -- no
// process, no modules, no memory, an address of zero -- which is not a bug but
// the honest answer for a render nothing attached a machine to. The guest turns
// those empties into a template with the blanks left blank, and the caller that
// wanted real text is the same caller that builds the machine.

/// `host.target-address() -> u64` — the address the user has selected in the
/// debugger, the default injection point for a render.
fn host_target_address(store: StoreContextMut<HostState>, _: ()) -> Result<(u64,), wasmtime::Error> {  Ok((store.data().machine.target_address,))  }

/// `host.name-for-address(addr) -> string` — the CE-style display name:
/// `mod+0xOFF` (uppercase offset), an exact symbol, or plain uppercase hex.
fn host_name_for_address(store: StoreContextMut<HostState>, (address,): (u64,)) -> Result<(String,), wasmtime::Error> {  Ok((store.data().machine.name_for(address),))  }

/// `host.inject-address(addr) -> string` — the box-default and `%injectAddress%`
/// form: `"mod"+0xOFF`, or plain uppercase hex when the address is in no module.
fn host_inject_address(store: StoreContextMut<HostState>, (address,): (u64,)) -> Result<(String,), wasmtime::Error> {  Ok((store.data().machine.inject_address(address),))  }

/// `host.module-name(addr) -> option<string>` — the module containing `addr`, if
/// any.
fn host_module_name(store: StoreContextMut<HostState>, (address,): (u64,)) -> Result<(Option<String>,), wasmtime::Error> {  Ok((store.data().machine.module_of(address).map(|(name, _)| name),))  }

/// `host.module-address(addr) -> u64` — the base of the module containing
/// `addr`, or 0 when there is none.
fn host_module_address(store: StoreContextMut<HostState>, (address,): (u64,)) -> Result<(u64,), wasmtime::Error> {  Ok((store.data().machine.module_of(address).map(|(_, base)| base).unwrap_or(0),))  }

/// `host.symbol-name(addr) -> option<string>` — an exact symbol at `addr`, if
/// any; the default the name box offers in a render.
fn host_symbol_name(store: StoreContextMut<HostState>, (address,): (u64,)) -> Result<(Option<String>,), wasmtime::Error> {  Ok((store.data().machine.symbol_at(address),))  }

/// `host.process-name() -> string` — the main executable's own file name.
fn host_process_name(store: StoreContextMut<HostState>, _: ()) -> Result<(String,), wasmtime::Error> {  Ok((store.data().machine.process_name.clone(),))  }

/// `host.script-date() -> string` — the date the render stamps, `YYYY-MM-DD`.
fn host_script_date(store: StoreContextMut<HostState>, _: ()) -> Result<(String,), wasmtime::Error> { Ok((store.data().machine.script_date.clone(),)) }

/// `host.author-name() -> string` — who the generated script credits, as the
/// host's own settings spell it. Serves `%author%`.
fn host_author_name(store: StoreContextMut<HostState>, _: ()) -> Result<(String,), wasmtime::Error> { Ok((store.data().machine.author.clone(),)) }

/// `host.exe-version() -> string` — the main executable's PE version as
/// `major.minor.build.revision`, or `""` when it has none readable.
fn host_exe_version(store: StoreContextMut<HostState>, _: ()) -> Result<(String,), wasmtime::Error> {  Ok((store.data().machine.exe_version(),))  }

/// `host.resolve-address(text) -> u64` — parse what the user typed: `"mod"+OFF`,
/// `mod+0xOFF` or `mod+OFF`, hex, or a symbol name. 0 means it does not resolve.
fn host_resolve_address(store: StoreContextMut<HostState>, (text,): (String,)) -> Result<(u64,), wasmtime::Error> {  Ok((store.data().machine.resolve_address(&text),))  }

/// `host.read-bytes(addr, len) -> list<u8>` — raw target memory; empty when it
/// cannot be read.
fn host_read_bytes(store: StoreContextMut<HostState>, (address, length): (u64, u32)) -> Result<(Vec<u8>,), wasmtime::Error> {  Ok((store.data().machine.read_bytes(address, length as usize),))  }

/// `host.instruction-size(addr) -> u32` — bytes of the instruction at `addr` (0
/// = undecodable). Feeds the walk that computes `%replacedInstructionsSize%`.
fn host_instruction_size(store: StoreContextMut<HostState>, (address,): (u64,)) -> Result<(u32,), wasmtime::Error> {  Ok((store.data().machine.instruction_size(address),))  }

/// `host.instruction-text(addr) -> string` — the disassembled text of the
/// instruction at `addr` with address tokens resolved (`""` = undecodable).
fn host_instruction_text(store: StoreContextMut<HostState>, (address,): (u64,)) -> Result<(String,), wasmtime::Error> {  Ok((store.data().machine.instruction_text(address),))  }

/// `host.signature-at(addr, count) -> string` — the opcode-solid signature over
/// `count` instructions at `addr`, space-less lowercase hex with `xx` wildcards.
/// Feeds `%signature%` (40 instructions).
fn host_signature_at(store: StoreContextMut<HostState>, (address, count): (u64, u32)) -> Result<(String,), wasmtime::Error> {  Ok((store.data().machine.signature(address, count as usize),))  }

/// `host.disassemble-window(addr, radius) -> string` — the CE "ORIGINAL CODE"
/// comment block around `addr` (the `%additionalInfo%` a template leaves in its
/// disable section).
fn host_disassemble_window(store: StoreContextMut<HostState>, (address, radius): (u64, u32)) -> Result<(String,), wasmtime::Error> {  Ok((store.data().machine.window(address, radius),))  }

/// The `wasm32-unknown-unknown` build of the script-template plugin, turned into
/// a component by `build.rs` and embedded here.
const BUILTIN_SCRIPT_TEMPLATES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/script-templates.wasm"));

/// Every built-in plugin, as `(file name, component bytes)`.
///
/// The file name is the one it is deployed under, and is also the name the host
/// knows it by before it has been asked anything. A user who drops a file of
/// their own into the plugins directory gets a slot here next to these.
pub fn builtins() -> Vec<(&'static str, &'static [u8])> {  vec![("script-templates.wasm", BUILTIN_SCRIPT_TEMPLATES)]  }
/// One template, as the host holds it: owned, decoded, and carrying no text.
///
/// There is no `body` field and that is the shape of the whole change. A
/// template that asks the user a question has no text until it has asked, so
/// the text cannot be part of what listing a plugin returns. The host gets a
/// row, and the row's name is what it later hands back to `render`.
///
/// `language` is compared case-insensitively against the host's own language
/// names, and an unrecognised one shows the template nowhere. It is kept as the
/// string the plugin sent rather than being resolved to a number here: this
/// module is the loader, and the set of languages is the *application's* to
/// decide. Resolving it would mean the loader had to know them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Template {
  /// Shown in a picker. Qualified with the plugin's own name by the caller once
  /// more than one plugin is loaded.
  ///
  /// Unique within one plugin, and the host checks that at load rather than
  /// assuming it: `render` is addressed by this name, so two templates sharing
  /// one means the second is unreachable and the first answers for both.
  pub name: String,
  /// A keyboard accelerator for the row, empty when the plugin offers none.
  pub shortcut: String,
  /// The editor language this template is written in, as the plugin spelled it.
  pub language: String,
}

/// The engine every plugin is loaded into.
///
/// One per process, not one per load, and the reason is not tidiness: wasmtime
/// caches compiled modules in the engine, so a second load of the same bytes is
/// close to free while a fresh engine pays compilation again. A user opening the
/// script editor repeatedly pays nothing after the first time.
///
/// The host does not construct an `Engine` to load a plugin. Making the caller
/// pass one would put a wasm implementation detail into every program that loads
/// a plugin, and the engine is a choice this module is entitled to make.
pub fn engine() -> &'static Engine {
  static ENGINE: std::sync::LazyLock<Engine> = std::sync::LazyLock::new(Engine::default);
  &ENGINE
}

/// Deploy every built-in plugin, returning one outcome per plugin.
pub fn deploy_all(dir: &Path) -> Vec<(String, Result<Deployed, String>)> {  builtins().into_iter().map(|(name, bytes)| (name.to_string(), deploy(engine(), dir, name, bytes))).collect()  }

/// Load every plugin in a directory, into the process-wide engine.
///
/// Returns the plugins that loaded and the failures alongside them: a folder of
/// components where one is wrong should give you the other four, not an error.
///
/// Listing a plugin cannot open a window, so these are loaded with [`NoDialogs`]
/// rather than with whatever the application would use. A plugin that tries to
/// ask the user something from `version` or `templates` traps instead, and that
/// is deliberate: the alternative is a modal on the launch path with no parent
/// window to attach it to.
pub fn load_all(dir: &Path) -> (Vec<Plugin>, Vec<(String, PluginError)>) {  Plugin::load_dir(engine(), dir)  }

/// Why a plugin did not load.
///
/// Variants rather than a string because the callers can do something with some
/// of these and nothing with others: a version mismatch is worth saying out loud
/// with both versions in it, and a file that is not a component is worth
/// suggesting a fix for.
#[derive(Debug)]
pub enum PluginError {
  /// The bytes are not a component, or not one this engine can read.
  NotAComponent(String),
  /// The component does not export the interface, or exports a different
  /// version of it.
  NoInterface { component_version: String, detail: String },
  /// The component exports the interface and then failed to be instantiated.
  Instantiate(String),
  /// A call into the plugin trapped, or returned something the host could not
  /// read back.
  Call { func: &'static str, detail: String },
  /// The plugin's own `version` call succeeded but said something unusable.
  BadVersion(String),
  /// The plugin listed two templates under one name.
  ///
  /// Separate from `BadVersion` because it is the plugin author's mistake in
  /// exactly the place they would look for it, and it is the one load failure
  /// that is a *design* error rather than a compatibility one: the component
  /// instantiated, answered everything, and served something the host cannot
  /// address.
  DuplicateTemplate { name: String },
}

impl std::fmt::Display for PluginError {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      PluginError::NotAComponent(m) => write!(f, "not a component: {m}"),
      PluginError::NoInterface { component_version, detail } => {
        write!(f, "does not export {PLUGIN_INTERFACE} (offers {component_version}): {detail}")
      }
      PluginError::Instantiate(m) => write!(f, "would not start: {m}"),
      PluginError::Call { func, detail } => write!(f, "calling `{func}` failed: {detail}"),
      PluginError::BadVersion(m) => write!(f, "reported an unusable version: {m}"),
      PluginError::DuplicateTemplate { name } => write!(f, "lists more than one template called `{name}`, and the host can only ask for one by name"),
    }
  }
}

impl std::error::Error for PluginError {}

/// A loaded plugin: its instance, kept alive, and what it was asked for.
pub struct Plugin {
  /// The file name it was loaded from, without the extension. This is the name
  /// shown to a user and the name a template is qualified with; it is not the
  /// plugin's own idea of what it is called, because a plugin has no way to say.
  pub file_stem: String,
  /// The revision the plugin reported for itself.
  pub version: String,
  /// What it offers, in the order it wants it offered.
  pub templates: Vec<Template>,
  // The instance has to outlive `load`, because `render` is called on it later
  // and a plugin that has to ask a question still has to be there to be asked.
  // `templates` alone would not do: the text does not exist yet.
  //
  // This is what makes `Plugin` neither `Send` nor `Sync`, which is why a
  // worker that wants to render has to load its own instance rather than borrow
  // this one. See [`render`].
  store: Store<HostState>,
  instance: wasmtime::component::Instance,
}

impl std::fmt::Debug for Plugin {
  /// Deliberately not derived. The two fields holding a live engine store would
  /// print enormously, or the `Debug` would be lying about having printed them.
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {  f.debug_struct("Plugin").field("file_stem", &self.file_stem).field("version", &self.version).field("templates", &self.templates.len()).finish()  }
}

impl Plugin {
  /// Ask a component for its revision and its templates, with a default (empty)
  /// machine standing in for the render's facts. Loading happens on the launch
  ///launch
  /// path, where nothing has been attached and no render will ever ask a fact;
  /// [`render`] (the free function) is the caller that has a machinepath, where nothing has been attached and no render will ever ask a fact;
  /// [`render`] (the free function) is the caller that has a machine.
  pub fn load(engine: &Engine, file_stem: String, bytes: &[u8], prompter: Arc<dyn Prompter>) -> Result<Plugin, PluginError> {  Plugin::load_with_machine(engine, file_stem, bytes, prompter, Machine::default())  }

  /// The same as [`Plugin::load`], except `machine` is what a later `render`
  /// asks its machine facts of.
  ///
  /// A render happens on a worker thread that knows the session state -- which
  /// process is attached, which address the user has selected, what the modules
  /// and symbols are -- and none of that travels in the render call itself,
  /// which takes a template name and nothing else. The machine is threaded
  /// through the instance the same way the prompter is.
  pub fn load_with_machine(engine: &Engine, file_stem: String, bytes: &[u8], prompter: Arc<dyn Prompter>, machine: Machine) -> Result<Plugin, PluginError> {
    let component = Component::new(engine, bytes).map_err(|e| PluginError::NotAComponent(e.to_string()))?;
    let cty = component.component_type();
    let what_it_offers = cty.exports(engine).map(|(k, _)| k).collect::<Vec<_>>().join(", ");

    let mut linker = Linker::<HostState>::new(engine);
    // The functions the world imports, and only those. They are registered
    // against the *versioned* interface name, because that is the key the
    // component's own import table is looked up by: wasmtime walks
    // `import_types` and matches each name exactly, version included. Registering
    // under the bare `host` would leave the linker missing an import that is
    // really there, and the failure would surface as "not implemented" from
    // inside instantiation, naming neither the interface nor the function.
    //
    // Registering more than a component imports is fine, and is how an older
    // plugin keeps loading as the host widens: the linker only has to satisfy
    // what the component actually asks for.
    {
      let mut host = linker.instance(HOST_INTERFACE).map_err(|e| PluginError::Instantiate(format!("the host could not offer {HOST_INTERFACE}: {e}")))?;
      host.func_wrap("input-query", host_input_query).map_err(|e| PluginError::Instantiate(format!("{HOST_INTERFACE}#input-query: {e}")))?;
      host.func_wrap("msg-box", host_msg_box).map_err(|e| PluginError::Instantiate(format!("{HOST_INTERFACE}#msg-box: {e}")))?;
      host.func_wrap("target-address", host_target_address).map_err(|e| PluginError::Instantiate(format!("{HOST_INTERFACE}#target-address: {e}")))?;
      host.func_wrap("name-for-address", host_name_for_address).map_err(|e| PluginError::Instantiate(format!("{HOST_INTERFACE}#name-for-address: {e}")))?;
      host.func_wrap("inject-address", host_inject_address).map_err(|e| PluginError::Instantiate(format!("{HOST_INTERFACE}#inject-address: {e}")))?;
      host.func_wrap("module-name", host_module_name).map_err(|e| PluginError::Instantiate(format!("{HOST_INTERFACE}#module-name: {e}")))?;
      host.func_wrap("module-address", host_module_address).map_err(|e| PluginError::Instantiate(format!("{HOST_INTERFACE}#module-address: {e}")))?;
      host.func_wrap("symbol-name", host_symbol_name).map_err(|e| PluginError::Instantiate(format!("{HOST_INTERFACE}#symbol-name: {e}")))?;
      host.func_wrap("process-name", host_process_name).map_err(|e| PluginError::Instantiate(format!("{HOST_INTERFACE}#process-name: {e}")))?;
      host.func_wrap("script-date", host_script_date).map_err(|e| PluginError::Instantiate(format!("{HOST_INTERFACE}#script-date: {e}")))?;
      host.func_wrap("author-name", host_author_name).map_err(|e| PluginError::Instantiate(format!("{HOST_INTERFACE}#author-name: {e}")))?;
      host.func_wrap("exe-version", host_exe_version).map_err(|e| PluginError::Instantiate(format!("{HOST_INTERFACE}#exe-version: {e}")))?;
      host.func_wrap("resolve-address", host_resolve_address).map_err(|e| PluginError::Instantiate(format!("{HOST_INTERFACE}#resolve-address: {e}")))?;
      host.func_wrap("read-bytes", host_read_bytes).map_err(|e| PluginError::Instantiate(format!("{HOST_INTERFACE}#read-bytes: {e}")))?;
      host.func_wrap("instruction-size", host_instruction_size).map_err(|e| PluginError::Instantiate(format!("{HOST_INTERFACE}#instruction-size: {e}")))?;
      host.func_wrap("instruction-text", host_instruction_text).map_err(|e| PluginError::Instantiate(format!("{HOST_INTERFACE}#instruction-text: {e}")))?;
      host.func_wrap("signature-at", host_signature_at).map_err(|e| PluginError::Instantiate(format!("{HOST_INTERFACE}#signature-at: {e}")))?;
      host.func_wrap("disassemble-window", host_disassemble_window).map_err(|e| PluginError::Instantiate(format!("{HOST_INTERFACE}#disassemble-window: {e}")))?;
    }
    let mut store = Store::new(engine, HostState::with_machine(prompter, machine));
    let instance = linker.instantiate(&mut store, &component).map_err(|e| {
      // The most common cause by far is a plugin built against a different
      // version of the interface, and wasmtime reports that as a missing
      // implementation without saying which one. So the host says which one.
      let detail = e.to_string();
      if detail.contains("missing export") || detail.contains("has not been implemented") { PluginError::NoInterface { component_version: what_it_offers, detail } } else { PluginError::Instantiate(detail) }
    })?;

    let version = call_string(&mut store, &instance, "version")?;
    if version.is_empty() {
      return Err(PluginError::BadVersion("it reported an empty version".into()));
    }
    let templates = call_templates(&mut store, &instance)?;

    // Checked here rather than at `render` time. The failure is the plugin's, it
    // is knowable without a user having clicked anything, and reporting it at
    // load means the log names the plugin that is wrong instead of the picker
    // silently losing a row the first time somebody picks a different one.
    let mut seen = std::collections::HashSet::new();
    for t in &templates {
      if !seen.insert(t.name.clone()) {
        return Err(PluginError::DuplicateTemplate { name: t.name.clone() });
      }
    }

    Ok(Plugin { file_stem, version, templates, store, instance })
  }

  /// Produce the text of one of this plugin's own templates.
  ///
  /// Blocking, and may block for as long as the user takes to read the questions
  /// it asks. That is not an implementation detail that leaked out, it is what
  /// the split between `templates` and `render` is for: listing is silent and
  /// happens at launch, rendering talks to a person and happens when they ask.
  ///
  /// On the instance loaded by [`Plugin::load`] or [`Plugin::load_with_machine`],
  /// and therefore with that instance's prompter and machine. An empty result is
  /// a real answer and is returned as one -- a template that wants to produce
  /// nothing is entitled to say so, and the caller is the one that has to decide
  /// whether inserting nothing is worth doing. A *cancelled* question is not
  /// expressed as an empty string; that is the plugin's business, and the honest
  /// thing for it to do is stop rather than produce a half-filled script.
  pub fn render(&mut self, name: &str) -> Result<String, PluginError> {
    if !self.templates.iter().any(|t| t.name == name) {
      return Err(PluginError::Call { func: "render", detail: format!("`{name}` is not one of this plugin's templates") });
    }
    call_string_arg(&mut self.store, &self.instance, "render", name)
  }

  /// Load every `*.wasm` in a directory.
  ///
  /// Returns the plugins that loaded and the failures, both, in the order the
  /// files were found. A directory that does not exist is not a failure: it is
  /// what the directory looks like before anything has been deployed to it, and
  /// the caller has usually just created it.
  pub fn load_dir(engine: &Engine, dir: &Path) -> (Vec<Plugin>, Vec<(String, PluginError)>) {
    let refuse = || Arc::new(NoDialogs) as Arc<dyn Prompter>;
    let mut ok = Vec::new();
    let mut bad = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else { return (ok, bad) };
    // Sorted, so the order templates appear in does not depend on the order the
    // filesystem happens to hand them back. A picker that reorders itself between
    // launches because a directory was rewritten is a picker nobody trusts.
    let mut paths: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "wasm")).collect();
    paths.sort();
    for p in paths {
      let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| p.display().to_string());
      match std::fs::read(&p) {
        Err(e) => bad.push((stem, PluginError::NotAComponent(format!("could not be read: {e}")))),
        Ok(bytes) => match Plugin::load(engine, stem, &bytes, refuse()) {
          Ok(pl) => ok.push(pl),
          Err(e) => bad.push((p.display().to_string(), e)),
        },
      }
    }
    (ok, bad)
  }
}
/// Render a template from a plugin's bytes, loading an instance for the call.
///
/// This is the entry point a host on a worker thread uses, and it exists instead
/// of "keep the loaded plugin around and lock it" for one reason: a `Store` is
/// `Send` but not `Sync`, so a plugin that has to be reachable from a second
/// thread has to be moved there or copied, and a mutex around it would serialise
/// every render against every other render and make the lock the thing a
/// long-lived modal holds.
///
/// Loading again is cheap precisely because of [`engine`]: the bytes have been
/// compiled once per process already, and a second instantiation of a compiled
/// component is a few hundred microseconds. It also buys isolation for free -- a
/// plugin that traps while rendering takes down this instance and nothing else,
/// where a shared instance would leave the memoised list unrenderable for the
/// rest of the session.
///
/// `version` and `templates` are called on the way in and their results are
/// discarded. That is not wasted work: they are how the plugin is proven to
/// implement the interface at all, and a plugin that would fail here would
/// otherwise fail later, in the middle of a call a user is waiting on, with a
/// less specific message.
///
/// `machine` is what the render asks its facts of: which process is attached,
/// what the modules and symbols are, what the selected address is. It is
/// threaded in here rather than through the template name, which is the only
/// thing the render call genuinely takes.
pub fn render(engine: &Engine, file_stem: &str, bytes: &[u8], template: &str, prompter: Arc<dyn Prompter>, machine: Machine) -> Result<String, PluginError> {
  let mut plugin = Plugin::load_with_machine(engine, file_stem.to_string(), bytes, prompter, machine)?;
  plugin.render(template)
}

/// What deploying a built-in plugin did, and why.
#[derive(Debug, PartialEq, Eq)]
pub enum Deployed {
  /// Nothing was there, or what was there was not readable. The shipped copy was
  /// written.
  Installed,
  /// What was already there was byte-identical. Nothing was written, which is the
  /// common case and is worth not writing about on every launch.
  AlreadyCurrent,
  /// What was there was a different build. It was replaced.
  Replaced { was: String, now: String },
  /// What was there is newer than the copy inside the executable, and was left
  /// alone.
  ///
  /// A separate outcome from `Replaced` because it is the one that needs a human.
  /// This happens when a user has a build from a later version than the one
  /// running, and quietly overwriting it would delete their newer plugin and put
  /// an older one back -- on every launch, forever.
  KeptNewer { was: String, now: String },
}

/// Put a built-in plugin into the plugins directory if it is not already current.
///
/// The comparison is a byte comparison, which on its own cannot tell a stale
/// plugin from a newer one -- it can only say "different". So when the bytes
/// differ, the *deployed* copy is loaded and asked for its revision, and that is
/// what decides. Asking the deployed copy is the only way to know: the file name
/// says nothing, the modification time says when it was written and not what it
/// is, and a component that will not load has no version to report at all.
///
/// A deployed copy that fails to load is treated as older, not as an error. A
/// half-written file from a launch that was killed, or a plugin from a version of
/// this program that has since changed shape, should be replaced by the known-good
/// copy rather than left in place failing forever.
pub fn deploy(engine: &Engine, dir: &Path, file_name: &str, shipped: &[u8]) -> Result<Deployed, String> {
  let path = dir.join(file_name);
  let now = version_of(engine, shipped).unwrap_or_else(|| "<unknown>".to_string());
  let write = || -> Result<(), String> { std::fs::write(&path, shipped).map_err(|e| format!("could not write {}: {e}", path.display())) };

  // Nothing there -- or nothing readable as a file, which for this purpose is the
  // same thing. The directory is created only on this path, because on every
  // other path it demonstrably already exists.
  let Ok(existing) = std::fs::read(&path) else {
    std::fs::create_dir_all(dir).map_err(|e| format!("could not create {}: {e}", dir.display()))?;
    write()?;
    return Ok(Deployed::Installed);
  };

  // Byte-identical. Left alone, and this is the common case: writing an unchanged
  // plugin on every launch would update its modification time forever, which
  // defeats anything watching that directory and makes "when did I last install
  // this" unanswerable.
  if existing == shipped {
    return Ok(Deployed::AlreadyCurrent);
  }

  // The bytes differ, and that is the only thing a byte comparison can say. The
  // decision is the deployed copy's own answer about what it is.
  match version_of(engine, &existing) {
    // Reports itself later than what this host ships. Left in place, because
    // overwriting it would delete a plugin built for a newer program and put an
    // older one back -- on every launch, with nothing on screen to say so.
    Some(was) if is_newer(&was, &now) => Ok(Deployed::KeptNewer { was, now }),
    // Reports itself earlier, or at the same version from a different build. Both
    // are replaced: the copy that ships is known to work with this host, which is
    // the only property being preserved.
    Some(was) => {
      write()?;
      Ok(Deployed::Replaced { was, now })
    }
    // Cannot be asked at all -- not a component, a truncated write, a plugin
    // from a version of this program whose interface has since changed. Treated
    // as installed rather than replaced, because there is no prior version to
    // claim to have superseded, and left in place it would fail on every launch
    // forever.
    None => {
      write()?;
      Ok(Deployed::Installed)
    }
  }
}

/// A component's self-reported revision, or `None` if it cannot be asked.
///
/// Loads with [`NoDialogs`], which is not incidental. `deploy` calls this on a
/// copy that is about to be either kept or overwritten, on the launch path, and
/// it is called on a *file the program did not put there* -- a user's plugin.
/// Giving that code a way to open a window during deployment would let any
/// component in the directory put a modal in front of a user who is only
/// starting the program.
fn version_of(engine: &Engine, bytes: &[u8]) -> Option<String> {  Plugin::load(engine, "probe".into(), bytes, Arc::new(NoDialogs)).ok().map(|p| p.version)  }

/// Is `a` a later revision than `b`?
///
/// Numeric parts compare as numbers so `1.10.0` is later than `1.9.0`, and any
/// part that is not a number compares as text. That is not a semver
/// implementation and does not pretend to be: it is a comparison good enough to
/// stop a host overwriting a plugin that reports itself newer, which is the only
/// question being asked of it. A version this cannot order -- `nightly`,
/// `2024-06-01` -- falls through to a text comparison rather than being treated
/// as equal, because treating unorderable versions as equal would let a host
/// overwrite one of them on every launch.
///
/// Public so the decision table can be tested directly. It used to be private and
/// reached only through deploying a real component per row, which meant the whole
/// table cost a wasm build per pair -- the correct test in the worst possible way
/// to run it.
pub fn is_newer(a: &str, b: &str) -> bool {
  let parts = |s: &str| s.split(['.', '-', '+']).map(str::to_string).collect::<Vec<_>>();
  for (x, y) in parts(a).iter().zip(parts(b).iter()) {
    if x == y {
      continue;
    }
    return match (x.parse::<u64>(), y.parse::<u64>()) {
      (Ok(nx), Ok(ny)) => nx > ny,
      _ => x.as_str() > y.as_str(),
    };
  }
  // Equal so far: the longer one has more components, so it is the later one.
  parts(a).len() > parts(b).len()
}

/// Find one of the interface's functions.
///
/// Two lookups rather than one, because a string lookup is an *exact* export
/// name and the function lives one level down, inside the exported interface.
/// Doing it as two steps also means the two failure modes are distinguishable,
/// which matters: "this component does not export our interface at all" and
/// "it exports the interface but not this function" are different problems with
/// different fixes, and reporting them as the same thing sends a plugin author
/// looking in the wrong place.
fn find_func(store: &mut Store<HostState>, instance: &wasmtime::component::Instance, func: &'static str) -> Result<wasmtime::component::Func, PluginError> {
  let iface = instance.get_export_index(&mut *store, None, PLUGIN_INTERFACE).ok_or_else(|| PluginError::NoInterface {
    component_version: "<nothing>".into(),
    detail: format!("`{PLUGIN_INTERFACE}` is not exported"),
  })?;
  let index = instance.get_export_index(&mut *store, Some(&iface), func);
  let index = index.ok_or_else(|| PluginError::NoInterface {
    component_version: format!("`{PLUGIN_INTERFACE}` without `{func}`"),
    detail: "the interface is exported, but that function is not in it".into(),
  })?;
  instance.get_func(&mut *store, &index).ok_or_else(|| PluginError::NoInterface {
    component_version: format!("`{PLUGIN_INTERFACE}`#{func}"),
    detail: "it is exported but not as a callable function".into(),
  })
}

/// Call a no-argument export that returns a `string`.
fn call_string(store: &mut Store<HostState>, instance: &wasmtime::component::Instance, func: &'static str) -> Result<String, PluginError> {  call_string_arg(store, instance, func, "")  }

/// Call an export that takes one `string` and returns a `string`.
///
/// An empty `arg` means "takes nothing", which is how the zero-argument case is
/// spelled. That is a real ambiguity and it is resolved in the direction that
/// cannot misfire: a template is addressed by a name and no name in this
/// interface is the empty string, so a caller who did mean to pass one is
/// describing a plugin this interface cannot address anyway.
///
/// One function rather than two because the part that is easy to get wrong --
/// pre-filling the result slot, and telling a malformed return apart from a call
/// that trapped -- is identical in both, and two copies of it would eventually
/// disagree.
fn call_string_arg(store: &mut Store<HostState>, instance: &wasmtime::component::Instance, func: &'static str, arg: &str) -> Result<String, PluginError> {
  let f = find_func(store, instance, func)?;
  // The result slot has to be pre-filled with a value of the right shape, and
  // the right shape for a `string` is an empty one. It is overwritten by the
  // call; the empty value is never read.
  let mut out = [Val::String(String::new())];
  let args: &[Val] = if arg.is_empty() { &[] } else { &[Val::String(arg.to_string())] };
  f.call(&mut *store, args, &mut out).map_err(|e| PluginError::Call { func, detail: format!("{e:?}") })?;
  // No post-return call. Wasmtime deprecated `Func::post_return` as having no
  // effect, so calling it would be a warning and a comment defending a no-op.
  // It was here on the theory that a plugin allocating its return value would
  // eventually need it; if that day comes the answer is in the ABI, not here.
  match out.into_iter().next() {
    Some(Val::String(s)) => Ok(s),
    other => Err(PluginError::Call { func, detail: format!("returned {other:?}, not a string") }),
  }
}

/// Call the no-argument export that returns `list<template>` and decode it.
fn call_templates(store: &mut Store<HostState>, instance: &wasmtime::component::Instance) -> Result<Vec<Template>, PluginError> {
  const FUNC: &str = "templates";
  let f = find_func(store, instance, FUNC)?;
  let mut out = [Val::List(Vec::new())];
  f.call(&mut *store, &[], &mut out).map_err(|e| PluginError::Call { func: FUNC, detail: format!("{e:?}") })?;

  let items = match out.into_iter().next() {
    Some(Val::List(v)) => v,
    other => return Err(PluginError::Call { func: FUNC, detail: format!("returned {other:?}, not a list") }),
  };
  items.into_iter().map(decode_template).collect()
}

/// Turn one `record template` into a `Template`.
///
/// Every failure here is a plugin that does not match the interface it claims to
/// implement, and each arm names the field that was wrong. Decoding a record by
/// position without checking would produce a `Template` with a name in its
/// language and no complaint at all, which is the sort of thing that is only
/// noticed months later in a screenshot.
fn decode_template(v: Val) -> Result<Template, PluginError> {
  let bad = |want: &str, got: &Val| PluginError::Call { func: "templates", detail: format!("a template is not a {want}, its `{want}` is {got:?}") };
  let Val::Record(fields) = v else { return Err(PluginError::Call { func: "templates", detail: format!("a list element is {v:?}, not a record") }) };

  // Looked up by name rather than taken in order, so that a field reordering in
  // the WIT is a no-op here and a *renaming* is a loud failure. A positional
  // read would silently accept a rename and quietly swap two strings.
  let get = |name: &str| fields.iter().find(|(k, _)| k == name).map(|(_, v)| v);
  let text = |name: &str| match get(name) {
    Some(Val::String(s)) => Ok(s.clone()),
    other => Err(bad(name, other.unwrap_or(&Val::Bool(false)))),
  };
  Ok(Template { name: text("name")?, shortcut: text("shortcut")?, language: text("language")? })
}
