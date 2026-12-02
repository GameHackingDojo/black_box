#!/usr/bin/env python3
"""Pull the templates out of the source Lua table into one file per template.

The bodies are left byte-for-byte as they are. They are payload: text a user
runs in an auto-assembler, not code this project owns, and reformatting it
would make it impossible to tell later whether a difference came from us or
from them. So nothing here trims, re-indents, or normalises line endings.

Each template also gets a LANGUAGE, read out of its own body rather than off its
name. That direction matters: the names are not a reliable signal, and one of
them is wrong. "GHD Flag" reads like a plain auto-assembler template and is in
fact a Lua one, because its body carries the `{$Lua}` marker that tells the tool
to hand the enclosing block to the Lua engine. A name is written for a human
choosing from a list; the marker is written for the program, and the program is
what has to be right.

Usage: extract_templates.py <source.lua> <out-dir>
"""
import re
import sys
from pathlib import Path


def parse(src: str) -> list[tuple[str, str, str]]:
    """Each entry is `displayName`, `tempShortcut`, then a `[==[ ... ]==]` body."""
    out = []
    # A body may legitimately contain anything except its own terminator, so the
    # split is done on the terminator rather than on a line pattern.
    for m in re.finditer(
        r'^displayName\s*=\s*"(?P<name>[^"]*)",\s*\n'
        r'^tempShortcut\s*=\s*"(?P<shortcut>[^"]*)",\s*\n'
        r'^templateSections\s*=\s*\n'
        r'^\[==\[\n(?P<body>.*?)\n\]==\]',
        src,
        re.MULTILINE | re.DOTALL,
    ):
        out.append((m.group("name"), m.group("shortcut"), m.group("body")))
    return out


def language_of(body: str) -> str:
    """The language a template is written in, decided by what its body says.

    The `{$Lua}` marker is the tool's own "the lines between me and my end
    marker are Lua" annotation, and a template carrying it is a Lua template
    whatever its display name suggests. Its absence means the body is
    auto-assembler, which is the tool's native script language.

    Kept as a function rather than inlined into the loop because it is the one
    piece of judgement in this file, and because the test that checks it is
    easier to write against a named function than against a loop body.
    """
    return "lua" if "{$Lua}" in body else "ce"


#: The one edit this project makes to a body it extracts.
#:
#: The source tool writes its own authors into every header it produces, because
#: a header it produces is a header *it* wrote. A header this project produces is
#: stamped with whoever is running it, so the line is left as a placeholder the
#: host fills from the user's settings -- see `%author%` in the guest. Applied
#: here rather than by hand so that re-running the extractor is idempotent
#: rather than quietly reverting the placeholder back to a name.
AUTHOR_FILL = "%author%"


def apply_host_fills(body: str) -> str:
    """The one substitution this project makes to an extracted body.

    The label and its padding are captured and written back untouched, so the
    only thing that changes on the line is the value after the colon.
    """
    return re.sub(r"(?m)^(  Author[ ]+:[ ]*).*$", r"\g<1>" + AUTHOR_FILL, body)


# The source tool prefixes all seven templates with "GHD ". That is a fact about
# the tool they came from, not about what they do, and being on every one of
# them means it tells you nothing at the moment you are choosing between them.
# It also made the two function templates read as two spellings of one idea,
# which they are not: one calls a function you found by signature exactly once
# when you ask it to, the other gates a code path so only one of the threads
# hitting it at a time gets in.
#
# Renamed here rather than in the generated file, so regenerating from the same
# source gives the same names instead of quietly putting "GHD" back.
_RENAMED = {
    # Finds the callee by signature and calls it once, on demand, from the
    # target's own thread.
    "GHD AOB Function Calling": "Functions Call",
    "GHD AOB Function Calling Lua": "Functions Call Lua",
    # The injection site that gates on a lock so one thread at a time runs it.
    # Pairs with "GHD Functions", which builds the `functions` region it calls.
    "GHD Function Caller": "Functions Lock",
}


def display_name(name: str) -> str:
    """The name to show, which is not always the name the source tool uses."""
    renamed = _RENAMED.get(name)
    if renamed is not None:
        return renamed
    if name.startswith("GHD "):
        return name[len("GHD "):]
    return name


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s or "template"


def rust_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def main() -> int:
    src_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    text = src_path.read_text(encoding="utf-8")
    items = parse(text)

    if not items:
        print("no templates found; the source shape has changed", file=sys.stderr)
        return 2

    bodies = out_dir / "bodies"
    bodies.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, (name, shortcut, body) in enumerate(items):
        # Renamed before the slug, so the filename follows the name the picker
        # shows. A `bodies/02-functions-call.txt` is findable by the name you
        # can see; `02-ghd-aob-function-calling.txt` is not.
        name = display_name(name)
        # One body per file, and `include_str!` on it, rather than one generated
        # Rust file holding the text. The bodies are the one thing here that must
        # not be escaped, re-quoted, or reflowed, and a text file has no way to
        # be any of those things by accident.
        fname = f"{i:02}-{slug(name)}.txt"
        body = apply_host_fills(body)
        (bodies / fname).write_text(body + "\n", encoding="utf-8")
        lang = language_of(body)
        rows.append((name, shortcut, lang, f"bodies/{fname}", len(body)))
        print(f"{fname:34} {shortcut:16} {lang:4} {len(body):6} bytes  {name}")

    index = [
        "// GENERATED by the template extractor. Do not edit.",
        "//",
        "// One row per template. `body` is an `include_str!` of a file next to this",
        "// one rather than an inline literal, because the body is payload that has to",
        "// survive byte for byte and an inline literal is a place for a stray escape to",
        "// hide.",
        "//",
        "// `language` is decided by the extractor from the body, not from the name. See",
        "// `language_of` in extract_templates.py for why the name is not to be trusted.",
        "//",
        "// Bodies are the source tool's text with one substitution applied, the",
        "// `Author` line becoming `%author%` -- see `apply_host_fills`. Everything",
        "// else is byte for byte what the tool writes.",
        "",
        "/// One entry of the assembly-script template list.",
        "pub struct Template {",
        "  /// Shown in the picker.",
        "  pub name: &'static str,",
        "  /// Keyboard accelerator for the picker, empty when the template has none.",
        "  pub shortcut: &'static str,",
        "  /// The editor language this template is written in, as the host spells it.",
        "  ///",
        "  /// Lower-case here and matched case-insensitively there, because the host's",
        "  /// names are the host's to choose and this plugin does not get a vote.",
        "  pub language: &'static str,",
        "  /// The template text, verbatim.",
        "  pub body: &'static str,",
        "}",
        "",
        "/// Every template this plugin serves, in the order the picker shows them.",
        "pub const TEMPLATES: &[Template] = &[",
    ]
    for name, shortcut, lang, rel, n in rows:
        index.append("  Template {")
        index.append(f"    name: {rust_str(name)},")
        index.append(f"    shortcut: {rust_str(shortcut)},")
        index.append(f"    language: {rust_str(lang)},")
        index.append(f"    body: include_str!({rust_str(rel)}), // {n} bytes")
        index.append("  },")
    index.append("];")
    index.append("")
    (out_dir / "templates.rs").write_text("\n".join(index), encoding="utf-8")

    print(f"\n{len(items)} templates -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
