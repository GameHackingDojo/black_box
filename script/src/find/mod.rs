//! Finding text and replacing it, with no idea what a text buffer is.
//!
//! This is the engine behind the script editor's find bar: it answers "where
//! are the hits" and "what should replace each one", and nothing else. It knows
//! about bytes, regexes and templates. It does not know about GTK, cursors,
//! selections or undo, because every one of those is a decision about how to
//! show the answer, and a decision that lives next to the code that computes it
//! tends to end up inside it.
//!
//! The shape of a search is two types and two calls:
//!
//! ```
//! use script::find::{MatchSet, Options, Query, Repl};
//!
//! let query = Query::new(r"\bmov\s+(\w+)", Options::none().regex()).unwrap();
//! let hits = MatchSet::find_with(&query, "mov eax\nmov ebx", &Repl::new("push $1"));
//!
//! assert_eq!(hits.len(), 2);
//! assert_eq!(hits[0].repl.as_deref(), Some("push eax"));
//! ```
//!
//! # Offsets are bytes
//!
//! Every [`Match`] is a byte range, because that is what the regex engine
//! produces and what slicing a `&str` takes. The editor, which counts in
//! characters, has to convert; [`OffsetMap`] is the converter, and it is the
//! only piece here that can be quietly wrong without looking wrong, because for
//! ASCII -- which most of a script body is -- bytes and characters are the same
//! number.
//!
//! # Applying a replacement
//!
//! Two orders, for two different jobs, and using the wrong one is a bug that
//! only shows up on some inputs:
//!
//! * To build a **new string**, walk the matches **forwards**. Each step
//!   consumes `text[at..m.start]`, appends `m.repl`, and sets `at = m.end`.
//!
//! * To edit a **buffer in place**, walk the matches **backwards**. Every `Match`
//!   is a byte range into the original text, so replacing the last one first
//!   leaves the ranges of the ones before it still pointing at the right bytes.
//!   Going forwards would shift every remaining match one replacement to the
//!   left, and the second replacement would land on the wrong text.

mod offset;
mod query;
mod replace;
mod scan;

pub use offset::OffsetMap;
pub use query::{Options, Query, QueryError};
pub use replace::Repl;
pub use scan::{Match, MatchSet};

#[cfg(test)]
mod tests {
  use super::*;

  /// The editor edits its buffer in place rather than rebuilding the text, so
  /// that tags, the cursor and the undo history survive. That means applying
  /// matches backwards, and it means every range has to stay valid for as long
  /// as it has not been used yet. This is the in-place walk, written out, on
  /// the case that breaks it: replacements of different lengths, back to back.
  #[test]
  fn applying_matches_backwards_leaves_every_range_valid() {
    let text = "mov eax\nmov ebx\nmov ecx\n";
    let query = Query::new(r"mov (\w+)", Options::none().regex()).expect("compiles");
    let hits = MatchSet::find_with(&query, text, &Repl::new("push $1; pop $1"));
    assert_eq!(hits.len(), 3);

    // The same walk the buffer edit does: a string standing in for the buffer,
    // each step overwriting the bytes the range named.
    let mut buf = text.as_bytes().to_vec();
    for m in hits.iter().rev() {
      buf.splice(m.start..m.end, m.repl.as_deref().unwrap_or_default().as_bytes().iter().copied());
    }
    let out = String::from_utf8(buf).expect("replacements are text");

    assert_eq!(out.matches("push").count(), 3, "a replacement was missed:\n{out}");
    for reg in ["eax", "ebx", "ecx"] {
      assert!(out.contains(&format!("push {reg}; pop {reg}")), "{reg} lost:\n{out}");
    }
    assert!(!out.contains("mov"), "an original 'mov' survived:\n{out}");
  }

  /// The two orders have to agree, because the pure form is what a reader
  /// believes and the in-place form is what the editor does. If they ever
  /// disagree, one of them is lying about what a search does.
  #[test]
  fn the_two_orders_produce_the_same_text() {
    for text in ["mov eax", "mov eax\nmov ebx", "nothing to replace here", "aaaa", "", "é mov é"] {
      for pattern in ["mov", "a", ""] {
        let query = Query::new(pattern, Options::none()).expect("compiles");
        // No hits is a perfectly good outcome here -- "nothing to replace" has
        // none for any of these patterns -- so there is nothing to assert about
        // the count. What matters is that both orders agree, and that neither
        // touches the text when there was nothing to replace.
        let hits = MatchSet::find_with(&query, text, &Repl::new("<$&>"));

        // Forwards, building a new string.
        let mut forward = String::new();
        let mut at = 0;
        for m in hits.iter() {
          forward.push_str(&text[at..m.start]);
          forward.push_str(m.repl.as_deref().unwrap_or_default());
          at = m.end;
        }
        forward.push_str(&text[at..]);

        // Backwards, overwriting in place.
        let mut buf = text.as_bytes().to_vec();
        for m in hits.iter().rev() {
          buf.splice(m.start..m.end, m.repl.as_deref().unwrap_or_default().as_bytes().iter().copied());
        }
        let in_place = String::from_utf8(buf).expect("text");

        assert_eq!(forward, in_place, "orders disagree on {pattern:?} in {text:?}");
        if hits.is_empty() {
          assert_eq!(forward, text, "no hits and yet the text changed, for {pattern:?} in {text:?}");
          assert_eq!(in_place, text, "no hits and yet the text changed, for {pattern:?} in {text:?}");
        }
      }
    }
  }

  /// The whole point of the module: a search that can be driven from the
  /// pattern, the switches and the text alone.
  #[test]
  fn a_regex_search_with_groups_drives_the_whole_thing() {
    let query = Query::new(r"(?<op>mov|push)\s+(?<reg>\w+)", Options::none().regex()).expect("compiles");
    let text = "mov eax\npush ebx\nnop";
    let hits = MatchSet::find_with(&query, text, &Repl::new("$op $reg ; was here"));
    assert_eq!(hits.len(), 2);
    assert_eq!(&text[hits[0].start..hits[0].end], "mov eax");
    assert_eq!(hits[1].repl.as_deref(), Some("push ebx ; was here"));
  }
}
