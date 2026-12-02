//! Turning a match into the text that should take its place.

use super::query::Query;
use regex::Captures;

/// What to put where a match was found.
///
/// A template rather than a function, because that is what the user types: a
/// plain string with `$1`-style references in it. A template that refers to a
/// group the pattern does not have is not rejected, it expands to nothing --
/// see [`Repl::expand`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Repl {
  template: String,
}

impl Repl {
  /// A replacement template, exactly as typed.
  pub fn new(template: &str) -> Self { Self { template: template.to_string() } }

  /// The template as the user typed it, references and all.
  pub fn template(&self) -> &str { &self.template }

  /// The text this template expands to for one match.
  ///
  /// Only a regex search has groups to point at, so a literal search inserts the
  /// template character for character. That is deliberate: someone replacing
  /// `mov` with `$eax` wants the three characters `$eax`, and a literal search
  /// that read `$eax` as a reference would have no group to read and would
  /// insert nothing at all.
  pub(crate) fn expand(&self, query: &Query, caps: &Captures<'_>) -> String {
    if !query.options().regex {
      return self.template.clone();
    }
    expand_captures(&self.template, caps)
  }
}

impl From<&str> for Repl {
  fn from(template: &str) -> Self { Self::new(template) }
}

/// Expand `$1`, `${name}` and `$$` against one match.
///
/// Scans the template once, left to right, copying everything that is not a
/// reference and expanding everything that is. A `$` that starts nothing
/// recognisable is a dollar sign, because the alternative -- dropping it -- is
/// the kind of silent data loss that turns a search into a corruption.
fn expand_captures(template: &str, caps: &Captures<'_>) -> String {
  let mut out = String::with_capacity(template.len());
  let mut rest = template;
  while let Some(dollar) = rest.find('$') {
    out.push_str(&rest[..dollar]);
    let tail = &rest[dollar + 1..];
    let Some((key, used)) = group_ref(tail) else {
      // A trailing `$`, a `$$` we already handled, or something like `$ x`. All
      // of them mean the character itself.
      out.push('$');
      rest = tail;
      continue;
    };
    // `$$` is how a literal dollar is written, and it has to be checked before
    // `group_ref` because `$` followed by `$` looks like the start of a group
    // reference whose name is empty.
    if key == "$" {
      out.push('$');
      rest = &tail[used..];
      continue;
    }
    out.push_str(captured(caps, &key));
    rest = &tail[used..];
  }
  out.push_str(rest);
  out
}

/// The text a group reference stands for, which is nothing when the group is
/// absent.
///
/// Three different things all expand to nothing: a group the pattern never
/// declared, a group declared but not matched on this occurrence, and a name
/// spelled wrong. Rejecting the template for any of them would mean a
/// replacement had to be valid for every match before it could be used at all,
/// which is not how anybody writes a search against `a(b)?c`.
fn captured<'h>(caps: &Captures<'h>, key: &str) -> &'h str {
  match key.parse::<usize>() {
    // `$0` is the whole match, which `get` already answers for.
    Ok(n) => caps.get(n).map(|m| m.as_str()).unwrap_or_default(),
    Err(_) => caps.name(key).map(|m| m.as_str()).unwrap_or_default(),
  }
}

/// Split a `$`-reference off the front of `tail`.
///
/// Returns the group key -- digits, or a name, with any braces stripped -- and
/// how many bytes of `tail` it used, `tail` itself included. `None` means there
/// is no reference here at all.
fn group_ref(tail: &str) -> Option<(&str, usize)> {
  if tail.starts_with('$') {
    // `$$`, a literal dollar. Reported as its own key so the caller can push a
    // dollar without having to know that rule exists.
    //
    // Every count below is in bytes of `tail`, which starts *after* the dollar
    // sign, so the dollar sign itself is never counted.
    return Some(("$", 1));
  }
  let braced = tail.starts_with('{');
  let body = if braced { &tail[1..] } else { tail };
  let name_len = body.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(body.len());
  if name_len == 0 {
    return None;
  }
  if braced {
    // `${foo` with no closing brace is not a reference. Treating the brace as
    // literal would be more forgiving; treating it as an error is more honest,
    // and `${` has no other meaning.
    if !body[name_len..].starts_with('}') {
      return None;
    }
    // The name, plus the brace on each side of it.
    return Some((&body[..name_len], name_len + 2));
  }
  Some((&body[..name_len], name_len))
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::find::{MatchSet, Options, Query};

  fn replaced(pattern: &str, template: &str, text: &str) -> String {
    let q = Query::new(pattern, Options::none().regex()).expect("pattern compiles");
    let repl = Repl::new(template);
    let hits = MatchSet::find_with(&q, text, &repl);
    let mut out = String::new();
    // Forwards, because this is building a new string: each step consumes the
    // text up to the match and carries on after it. Walking backwards is right
    // for editing a buffer in place and wrong here -- see find/mod.rs.
    let mut at = 0;
    for m in hits.iter() {
      out.push_str(&text[at..m.start]);
      out.push_str(m.repl.as_deref().unwrap_or_default());
      at = m.end;
    }
    out.push_str(&text[at..]);
    out
  }

  /// The whole reason a replacement template exists: putting a captured group
  /// back. A replacement that cannot do this is a renaming tool pretending to be
  /// a substitution engine.
  #[test]
  fn a_numbered_group_is_put_back_where_it_was() {
    assert_eq!(replaced(r"(\w+) = (\w+)", "$2 = $1", "hp = 100"), "100 = hp");
    assert_eq!(replaced(r"a(\d)b", "[$1]", "a1b a2b"), "[1] [2]", "the whole match goes, not just the group");
  }

  #[test]
  fn group_zero_is_the_whole_match() {
    assert_eq!(replaced("o+", "<$0>", "foo boo"), "f<oo> b<oo>");
  }

  /// Named groups are the readable form and have to work without braces too,
  /// because both spellings are what people type.
  ///
  /// The surrounding word is `hp` and not `at` for a reason worth writing down:
  /// `at` contains an `a`, which is a hex digit, so a `[0-9a-f]+` pattern finds
  /// the word as well as the address and this test quietly becomes a test about
  /// two hits instead of one.
  #[test]
  fn a_named_group_is_put_back_with_or_without_braces() {
    assert_eq!(replaced(r"(?<addr>[0-9a-f]+)", "0x${addr}", "hp 7ffd"), "hp 0x7ffd");
    assert_eq!(replaced(r"(?<addr>[0-9a-f]+)", "0x$addr", "hp 7ffd"), "hp 0x7ffd");
  }

  /// A dollar is the one character that has to be escapable, because it is the
  /// only character that means something here.
  #[test]
  fn a_double_dollar_is_one_dollar() {
    assert_eq!(replaced("mov", "$$eax", "mov eax"), "$eax eax");
    assert_eq!(replaced(r"(\w+)", "$$$1", "mov"), "$mov");
  }

  /// The failure this rule prevents: a template that quietly deletes text because
  /// it referred to a group that was not there.
  #[test]
  fn a_reference_to_a_group_that_did_not_take_part_expands_to_nothing() {
    // `a(b)?c` matches "ac" with group 1 absent. Substituting `$1` must leave
    // the "c" alone, not eat it.
    assert_eq!(replaced(r"a(b)?c", "[$1]", "ac abc"), "[] [b]");
  }

  #[test]
  fn a_reference_to_a_group_that_does_not_exist_expands_to_nothing() {
    assert_eq!(replaced("mov", "<$7>", "mov"), "<>");
    assert_eq!(replaced("mov", "<$nope>", "mov"), "<>");
  }

  /// A `$` that starts nothing is a dollar sign. Dropping it would turn a
  /// template holding a currency amount into a different one without asking.
  #[test]
  fn a_dollar_that_starts_nothing_is_a_dollar() {
    assert_eq!(replaced("mov", "100%", "mov"), "100%");
    assert_eq!(replaced("mov", "${}", "mov"), "${}");
    assert_eq!(replaced("mov", "${unclosed", "mov"), "${unclosed");
    assert_eq!(replaced("mov", "$ x", "mov"), "$ x");
    assert_eq!(replaced("mov", "trailing$", "mov"), "trailing$");
  }

  /// A `$` followed by digits *is* a group reference, even where the author did
  /// not mean it as one, and a reference to a group that is not there is nothing.
  /// So `$5` disappears rather than surviving as `$5`. This is what every other
  /// editor does and the alternative -- guessing that a digit after a `$` is a
  /// literal -- would make `$1` unusable for a literal replacement.
  #[test]
  fn a_dollar_before_digits_is_a_group_reference_not_text() {
    assert_eq!(replaced("mov", "costs $5", "mov"), "costs ");
    assert_eq!(replaced(r"(a)", "$5$1", "a"), "a");
  }

  /// A literal search has no groups, so it must not pretend otherwise. This is
  /// the difference that keeps a plain rename from deleting the replacement.
  #[test]
  fn a_literal_search_inserts_the_template_verbatim() {
    let q = Query::new("mov", Options::none()).expect("compiles");
    let hits = MatchSet::find_with(&q, "mov mov", &Repl::new("$1 eax"));
    assert_eq!(hits.len(), 2);
    for m in hits.iter() {
      assert_eq!(m.repl.as_deref(), Some("$1 eax"), "a literal search expanded a group reference");
    }
  }

  /// Text with no reference in it at all must come through untouched, including
  /// the empty template.
  #[test]
  fn a_template_with_no_references_is_copied_as_is() {
    assert_eq!(replaced("mov", "", "mov eax"), " eax");
    assert_eq!(replaced("mov", "nop", "mov"), "nop");
    // An empty pattern finds nothing, so nothing is replaced and the text comes
    // back whole. A query that matched everywhere would eat the buffer.
    assert_eq!(replaced("", "unused", "mov"), "mov");
  }
}
