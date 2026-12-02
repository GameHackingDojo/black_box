//! Walking a text and reporting what the pattern found.

use super::query::{Options, Query};
use super::replace::Repl;
use std::ops::Deref;

/// One hit: where it is, and what should replace it.
///
/// Offsets are bytes, because that is what the regex engine produces and what
/// slicing a `&str` takes. Anything that needs characters has to say so, which
/// is what [`OffsetMap`](super::OffsetMap) is for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Match {
  /// Byte offset of the first byte of the match.
  pub start: usize,
  /// Byte offset one past the last byte of the match.
  ///
  /// Equal to `start` when the match is a position rather than a piece of text,
  /// such as `^` or an `x*` that matched nothing.
  pub end: usize,
  /// What to put here, when the caller asked for it.
  ///
  /// `None` from [`MatchSet::find`], which only wants to know where the hits
  /// are. Some from [`MatchSet::find_with`].
  pub repl: Option<String>,
}

impl Match {
  /// How many bytes this match covers. Zero for a match that is a position.
  pub fn len(&self) -> usize { self.end - self.start }

  /// Whether this match covers no bytes at all.
  pub fn is_empty(&self) -> bool { self.start == self.end }
}

/// Every hit in a text, in the order they appear.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MatchSet {
  items: Vec<Match>,
}

impl Deref for MatchSet {
  type Target = [Match];

  fn deref(&self) -> &[Match] { &self.items }
}

impl MatchSet {
  /// Every hit in `text`, without working out replacements.
  pub fn find(query: &Query, text: &str) -> Self { Self::scan(query, text, None) }

  /// Every hit in `text`, each carrying the text that should replace it.
  ///
  /// The replacement is worked out during the scan rather than afterwards, so a
  /// caller doing a find and replace does not walk the matches twice and does
  /// not need the compiled pattern to expand anything itself.
  pub fn find_with(query: &Query, text: &str, repl: &Repl) -> Self { Self::scan(query, text, Some(repl)) }

  fn scan(query: &Query, text: &str, repl: Option<&Repl>) -> Self {
    if !query.is_matchable() {
      return Self::default();
    }
    let mut items = Vec::new();
    let mut at = 0;
    // `<=` rather than `<`: a match may start at the very end of the text, and
    // the loop is what stops, not the bound.
    while at <= text.len() {
      let Some(found) = query.matcher().find_at(text, at) else { break };
      let start = found.start();
      let end = found.end();
      let positional = start == end;
      let keep = !query.options().whole_word || whole_word_at(text, start, end);
      // A positional match is worth reporting -- searching for `^` is a real
      // thing to want -- but only if there is somewhere to put the cursor. One
      // sitting at the very end of the text is where a search arrives and stops,
      // so reporting it would count one more match than the user can reach.
      if keep && (!positional || end < text.len()) {
        // The groups a replacement template refers to come from `captures_at`,
        // not from the match above: a `regex::Match` says only where the match
        // is and carries no groups at all. Paying for a second call over a
        // match already known to be there is the price, and a plain find -- the
        // case that runs on every keystroke -- never pays it.
        let expansion = match repl {
          None => None,
          Some(r) => query.matcher().captures_at(text, start).map(|caps| r.expand(query, &caps)),
        };
        items.push(Match { start, end, repl: expansion });
      }
      // Stepping matters for a positional match: the next search starts where
      // this one stopped, and stopping without moving would find the same
      // position forever. `x*` on any text is enough to hang a loop like this.
      at = if positional { step_char(text, end) } else { end };
    }
    Self { items }
  }

  /// The index of the match to go to when the user asks for the next one.
  ///
  /// `byte` is where to resume: the end of the selection when there is one, and
  /// the cursor when there is not. The answer is the first match starting
  /// *after* it, which is what makes asking for the next match while sitting on
  /// one move off it instead of landing back on the match the user is already
  /// reading. Past the last match it wraps to the first.
  pub fn next_from(&self, byte: usize) -> Option<usize> { self.position_from(byte, false) }

  /// The index of the match to go to when the user asks for the previous one.
  ///
  /// The mirror of [`MatchSet::next_from`]: the last match starting *before*
  /// `byte`, where `byte` is the start of the selection when there is one. Going
  /// back past the first match wraps to the last.
  pub fn prev_from(&self, byte: usize) -> Option<usize> { self.position_from(byte, true) }

  fn position_from(&self, byte: usize, backwards: bool) -> Option<usize> {
    if self.items.is_empty() {
      return None;
    }
    // Indexed rather than iterated, because the two directions are different
    // iterator types and a branch cannot hand back either one of them.
    let last = self.items.len() - 1;
    for step in 0..self.items.len() {
      let i = if backwards { last - step } else { step };
      // Both directions compare `start`, and both strictly. The thing being
      // decided is whether the cursor has already consumed the match it is
      // sitting on, and a cursor resting on a match's first character has not
      // consumed any of it. Going forwards by `end` instead would leave "next"
      // parked on the current match for as long as the cursor stayed inside it,
      // so pressing it would look like it did nothing.
      let ahead = if backwards { self.items[i].start < byte } else { self.items[i].start > byte };
      if ahead {
        return Some(i);
      }
    }
    Some(if backwards { self.items.len() - 1 } else { 0 })
  }
}

/// Whether a hit at these offsets is a whole word.
///
/// Done here on the surrounding characters rather than by wrapping the pattern
/// in `\b`, for two reasons. `\b` only means what it should when the pattern
/// itself starts and ends with a word character, and these patterns are the
/// user's, not ours: `(` is a legitimate thing to search for. And a `\b` baked
/// into the compiled pattern would have to be rebuilt every time the switch was
/// flipped, when the switch is the cheapest part of the query to honour.
///
/// The character class is ASCII, matching `engine.rs`'s lexers, because that is
/// what every identifier in the four script languages is made of. A word in
/// Greek text has no ASCII letters, so whole word would reject it entirely.
fn whole_word_at(text: &str, start: usize, end: usize) -> bool {
  let before = text[..start].chars().next_back();
  let after = text[end..].chars().next();
  !before.is_some_and(is_word_char) && !after.is_some_and(is_word_char)
}

fn is_word_char(c: char) -> bool { c.is_ascii_alphanumeric() || c == '_' }

/// The byte after the character starting at `at`, or one past the end of the
/// text when `at` is already the end, which is what ends the scan loop.
fn step_char(text: &str, at: usize) -> usize {
  match text[at..].chars().next() {
    Some(c) => at + c.len_utf8(),
    None => at + 1,
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::find::OffsetMap;

  fn q(pattern: &str, options: Options) -> Query { Query::new(pattern, options).expect("pattern compiles") }

  fn texts(matches: &MatchSet, text: &str) -> Vec<String> { matches.iter().map(|m| text[m.start..m.end].to_string()).collect() }

  #[test]
  fn hits_come_back_in_the_order_they_appear() {
    let m = MatchSet::find(&q("mov", Options::none()), "nop\nmov eax\nmov ebx\n");
    assert_eq!(m.len(), 2);
    assert_eq!(texts(&m, "nop\nmov eax\nmov ebx\n"), vec!["mov", "mov"]);
    assert!(m[0].start < m[1].start, "matches are not ordered");
  }

  #[test]
  fn the_range_covers_exactly_the_matched_bytes() {
    let text = "nop\nmov eax\n";
    let m = MatchSet::find(&q("mov eax", Options::none()), text);
    assert_eq!(&text[m[0].start..m[0].end], "mov eax");
    assert_eq!(m[0].len(), 7);
    assert!(!m[0].is_empty());
  }

  /// The failure this is here for: byte offsets that are right for ASCII and
  /// wrong for everything else. The hits are on either side of a multi-byte
  /// character, so a caller that passed these to a character-offset API without
  /// converting would land inside the character rather than after it.
  #[test]
  fn hits_around_a_multi_byte_character_carry_byte_offsets() {
    let text = "é mov"; // 'e' is 2 bytes, so 'mov' starts at byte 3
    let m = MatchSet::find(&q("mov", Options::none()), text);
    assert_eq!(m.len(), 1);
    assert_eq!((m[0].start, m[0].end), (3, 6));

    // And the conversion the editor needs is the one that fixes it. Round-tripped
    // deliberately: handing a byte offset straight to `byte_offset` is the
    // mistake this module exists to make impossible, so the test walks the right
    // way round rather than pretending the two are interchangeable.
    let map = OffsetMap::new(text);
    let first_char = map.char_offset(m[0].start);
    let last_char = map.char_offset(m[0].end);
    assert_eq!((first_char, last_char), (2, 5), "'mov' is characters 2 through 5 of {text:?}");
    assert_eq!(&text[map.byte_offset(first_char)..map.byte_offset(last_char)], "mov");
  }

  /// Whole word has to reject on both sides, and has to work in regex mode too
  /// or the switch would mean something different depending on the other one.
  #[test]
  fn whole_word_rejects_a_partial_word_at_either_end() {
    let text = "mov movzx xmov x mov_ mov";
    let plain = MatchSet::find(&q("mov", Options::none()), text);
    assert_eq!(plain.len(), 5, "every 'mov' somewhere in the text");

    let whole = MatchSet::find(&q("mov", Options::none().whole_word()), text);
    assert_eq!(texts(&whole, text), vec!["mov", "mov"], "only the two standalone ones");
    assert_eq!((whole[0].start, whole[0].end), (0, 3), "the first word");
    assert_eq!((whole[1].start, whole[1].end), (22, 25), "the last word");

    let regex = MatchSet::find(&q(r"m[ou]v", Options::none().regex().whole_word()), text);
    assert_eq!(regex.len(), 2, "whole word must not change meaning in regex mode");
  }

  /// A pattern that is not made of word characters has no inside, so the rule
  /// becomes "not glued to a word on either side" rather than being skipped.
  #[test]
  fn whole_word_applies_to_a_pattern_of_punctuation_too() {
    let text = "a+b a +b a+ b";
    let whole = MatchSet::find(&q("a+b", Options::none().whole_word()), text);
    assert_eq!(texts(&whole, text), vec!["a+b"], "only the one standing on its own");
  }

  /// The classic infinite loop. A pattern that can match nothing at all still
  /// matches everywhere, and a scan that does not step forward after a zero-width
  /// match never returns.
  #[test]
  fn a_pattern_that_matches_nothing_still_terminates() {
    let text = "abcabc";
    let m = MatchSet::find(&q(r"x*", Options::none().regex()), text);
    assert!(m.len() <= text.len(), "more hits than there are characters to put them at");
    for w in m.iter() {
      assert!(w.is_empty(), "an 'x*' hit should cover no bytes");
      assert!(w.end < text.len(), "a hit at the very end is not reachable");
    }
  }

  /// And it must actually report the positions, or the switch would be a search
  /// that finds nothing at all.
  #[test]
  fn a_zero_width_pattern_reports_the_positions_it_can_reach() {
    let text = "a\nb\n";
    let m = MatchSet::find(&q(r"^", Options::none().regex()), text);
    assert_eq!(m.iter().map(|w| w.start).collect::<Vec<_>>(), vec![0, 2], "start of each line");
    assert!(m.iter().all(|w| w.is_empty()));
  }

  #[test]
  fn a_zero_width_match_still_carries_a_replacement() {
    // Substituting `^` is how somebody comments a whole block out, so a
    // positional match has to be replaceable rather than merely visible.
    let q = q(r"^", Options::none().regex());
    let m = MatchSet::find_with(&q, "a\nb\n", &Repl::new("// "));
    assert_eq!(m.len(), 2);
    assert!(m.iter().all(|w| w.repl.as_deref() == Some("// ")));
  }

  #[test]
  fn overlapping_matches_are_not_reported() {
    // "aaaa" holds three 'aa' pairs, not six: a replacement that counted six
    // would be rewriting text that was only written once.
    let m = MatchSet::find(&q("aa", Options::none()), "aaaa");
    assert_eq!(texts(&m, "aaaa"), vec!["aa", "aa"]);
    assert_eq!(m[0].start, 0);
    assert_eq!(m[1].start, 2);
  }

  #[test]
  fn next_from_moves_off_the_match_the_cursor_is_on() {
    let text = "mov mov mov";
    let m = MatchSet::find(&q("mov", Options::none()), text);
    assert_eq!(m.next_from(0), Some(1), "from the start of the first match, the second");
    assert_eq!(m.next_from(2), Some(1), "from inside the first match, still the second");
    assert_eq!(m.next_from(3), Some(1), "from the end of the first match, still the second");
    assert_eq!(m.next_from(4), Some(2), "from the start of the second match, the third");
    assert_eq!(m.next_from(7), Some(2), "from the end of the second match, still the third");
  }

  #[test]
  fn next_from_wraps_and_prev_from_wraps_the_other_way() {
    let text = "mov mov mov";
    let m = MatchSet::find(&q("mov", Options::none()), text);
    assert_eq!(m.next_from(8), Some(0), "past the last match wraps to the first");
    assert_eq!(m.prev_from(0), Some(2), "before the first match wraps to the last");
    assert_eq!(m.prev_from(4), Some(0), "backwards from the second match");
    assert_eq!(m.prev_from(8), Some(1), "from the end, the last match starts before it");
  }

  /// A query with no hits has no next match, in either direction. Returning the
  /// first index of an empty set would put the cursor somewhere arbitrary and
  /// report a match that is not there.
  #[test]
  fn navigation_over_nothing_is_nothing() {
    let m = MatchSet::find(&q("zzz", Options::none()), "mov mov");
    assert!(m.is_empty());
    assert_eq!(m.next_from(0), None);
    assert_eq!(m.prev_from(0), None);
    assert_eq!(MatchSet::default().next_from(0), None);
  }

  #[test]
  fn find_leaves_the_replacement_out_and_find_with_computes_it() {
    let q = q("mov", Options::none());
    assert_eq!(MatchSet::find(&q, "mov")[0].repl, None, "a plain find wants no replacement");
    let with = MatchSet::find_with(&q, "mov", &Repl::from("nop"));
    assert_eq!(with[0].repl.as_deref(), Some("nop"));
  }

  #[test]
  fn every_hit_is_a_valid_slice_of_the_text() {
    // The ranges are public and callers slice with them, so a range that was out
    // of bounds or not on a character boundary would be a panic in the editor
    // rather than a wrong answer here.
    let text = "let hp = 0x7ffd_0000;\n// é a comment\nmov hp, 1";
    let q = q(r"[a-z]+", Options::none().regex());
    for m in MatchSet::find(&q, text).iter() {
      assert!(m.start <= m.end, "range runs backwards in {text:?}");
      assert!(m.end <= text.len(), "range runs past the end in {text:?}");
      assert!(text.is_char_boundary(m.start), "start splits a character in {text:?}");
      assert!(text.is_char_boundary(m.end), "end splits a character in {text:?}");
    }
  }
}
