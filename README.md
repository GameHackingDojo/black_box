# black_box

> **Status: In development — pre-release.**
>
> black_box is not yet released. The API is unstable and there are no public
> releases yet.

black_box is a cross-platform reverse-engineering library for Rust. It provides
the low-level building blocks for inspecting and manipulating other processes:
process and module discovery, memory reads and writes, pattern scanning, a
native debugger, disassembly, code injection and a scripting host.

It is a library, not an application. It has no GUI and is designed to be
embedded in frontends, terminal tools or headless automation. **Muramasa** is
the flagship GTK4 frontend built on top of it.

## What it does

- Enumerate processes and modules, and detect the target's bitness and byte
  order.
- Read and write another process's memory, and enumerate mapped regions with
  their permissions.
- Scan for byte patterns with wildcards and narrow results incrementally.
- Debug with software breakpoints, hardware breakpoints and watchpoints,
  single-stepping, registers, disassembly and instruction tracing.
- Inject code into a running process, including manual mapping of ELF and PE
  images.
- Run automation through a purpose-built script DSL, CE-style scripts, Rhai and
  WASM plugins.

Memory access can run in different modes: direct external access, or an
internal mode that injects a small probe into the target and services reads
through shared memory while the target keeps running. A kernel-assisted mode is
planned.

## Project status

black_box is early-stage, pre-release software. The source is published, but
there are no packaged releases yet. Public packages will appear once the first
release is ready.

Linux is the primary development target. Windows and macOS backends are present,
with platform coverage still being filled in.

## Building

```bash
cargo build --release
cargo build -p probe   # the injectable guest payload
```

The facade crate re-exports the workspace's sub-crates behind feature flags, so
a frontend can enable only what it needs.

## License

GPL-3.0
