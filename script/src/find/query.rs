//! The switches a find bar offers, and the pattern they are applied to.

use regex::{Regex, RegexBuilder};
use std::error::Error;
use std::fmt;

/// What the user turned on, independent of what they typed.
///
/// Every field is a plain flag rather than a mode enum because the three are
/// genuinely independent: a regex search can be case sensitive, a literal one
/// can be case insensitive, and whole word applies to both. A mode enum would
/// have had to enumerate eight combinations of which two thirds are
/// uninteresting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
  /// Treat the pattern as a regular expression rather than as literal text.
  pub regex: bool,
  /// Match upper and lower case alike. Off means case sensitive.
  pub ignore_case: bool,
  /// Only match where the hit is not part of a longer word.
  pub whole_word: bool,
}

impl Options {
  /// A literal, case sensitive, whole-text search: what a find bar starts on.
  pub fn none() -> Self { Self::default() }

  /// The same search with the regex switch flipped, for the common case of
  /// turning one option on without restating the other two.
  pub fn regex(mut self) -> Self {
    self.regex = true;
    self
  }

  /// The same search ignoring case.
  pub fn case_insensitive(mut self) -> Self {
    self.ignore_case = true;
    self
  }

  /// The same search restricted to whole words.
  pub fn whole_word(mut self) -> Self {
    self.whole_word = true;
    self
  }
}

/// A pattern that failed to compile.
///
/// Carries the reason rather than the message alone so that a caller can show
/// the pattern next to the complaint; the regex crate's own error already
/// includes the offending text and a caret pointing into it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryError {
  reason: String,
}

impl QueryError {
  /// The compiler's complaint, verbatim.
  ///
  /// Multi-line and full of a caret diagram, which is exactly what makes it
  /// useful: it points at the character that broke the pattern. It is meant for
  /// somewhere that can show several lines, not a one-line status strip.
  pub fn reason(&self) -> &str { &self.reason }
}

impl fmt::Display for QueryError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(&self.reason) }
}

impl Error for QueryError {}

/// A pattern plus its switches, compiled and ready to run.
///
/// Compiling once and scanning many times is the whole point: a find bar
/// re-scans on every keystroke, and the user can leave a pattern sitting in the
/// field while typing in the document behind it.
#[derive(Clone, Debug)]
pub struct Query {
  pattern: String,
  options: Options,
  matcher: Regex,
}

impl Query {
  /// Compile a pattern under some options.
  ///
  /// A literal pattern is escaped and then compiled like any other, so that
  /// both modes go through one code path and behave identically everywhere else
  /// -- in particular, a literal `.` cannot quietly become "any character"
  /// because the switch was off.
  pub fn new(pattern: &str, options: Options) -> Result<Self, QueryError> {
    let source = if options.regex { pattern.to_string() } else { regex::escape(pattern) };
    let matcher = RegexBuilder::new(&source)
      .case_insensitive(options.ignore_case)
      // `^` and `$` are about lines, not about the whole buffer: somebody
      // searching a script for `^alloc` wants every alloc, not only the one in
      // the first line. Leaving this off would make those two anchors quietly
      // useless, which reads as "the regex engine is broken" rather than "a
      // flag was off".
      .multi_line(true)
      // The default size limits are already generous for the text this sees, a
      // script body, and are what keeps a pathological pattern from building a
      // table the size of the machine. Left at the defaults deliberately.
      .build()
      .map_err(|e| QueryError { reason: e.to_string() })?;
    Ok(Self { pattern: pattern.to_string(), options, matcher })
  }

  /// Whether this query can match anything at all.
  ///
  /// An empty pattern is a search for nothing, not a broken pattern, so it is
  /// not an error -- but it is also not a query that should report matches. The
  /// regex crate compiles the empty pattern happily and then finds an empty
  /// match at every character boundary, which would greet the user with several
  /// hundred matches in a find bar they have only just focused.
  pub fn is_matchable(&self) -> bool { !self.pattern.is_empty() }

  /// The pattern as the user typed it, before any escaping.
  pub fn pattern(&self) -> &str { &self.pattern }

  pub fn options(&self) -> Options { self.options }

  /// The compiled matcher.
  ///
  /// Crate-private on purpose. `regex::Regex` in a public signature would make
  /// every caller that stores a match depend on the regex crate's API and its
  /// version, for no benefit: a caller needs offsets, and this crate's job is to
  /// hand those over.
  pub(crate) fn matcher(&self) -> &Regex { &self.matcher }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_literal_dot_matches_a_dot_and_not_any_character() {
    // The switch is off, so the pattern must be taken literally. If escaping
    // were ever dropped from the literal path, this silently becomes a search
    // for `abc` when the user asked for `a.c`.
    let q = Query::new("a.c", Options::none()).expect("a literal pattern always compiles");
    assert!(q.is_matchable(), "a non-empty pattern can match something");
    let hits = count(&q, "a.c abc");
    assert_eq!(hits, 1, "the dot matched more than the one literal dot");
  }

  /// Every metacharacter has to survive the literal path, not just the dot,
  /// because a find bar that treats what the user typed as a pattern is
  /// unusable for searching assembly and addresses.
  #[test]
  fn every_metacharacter_is_literal_when_the_regex_switch_is_off() {
    let pattern = r#"a|b(c)*d+e?f{2}g[h]i^j$k\l.m/n#o"p'q"#;
    let mut text = String::from("before\n");
    text.push_str(pattern);
    text.push_str("\nafter\n");
    let q = Query::new(pattern, Options::none()).expect("literal");
    let found = super::super::scan::MatchSet::find(&q, &text);
    assert_eq!(found.len(), 1, "the literal pattern did not match itself:\n{text}");
    assert_eq!(&text[found[0].start..found[0].end], pattern, "the match is not the pattern");
  }

  #[test]
  fn case_sensitivity_is_off_until_it_is_asked_for() {
    let insensitive = Query::new("mov", Options::none().case_insensitive()).expect("compiles");
    assert_eq!(count(&insensitive, "MOV eax\nmov ebx"), 2);

    let sensitive = Query::new("mov", Options::none()).expect("compiles");
    assert_eq!(count(&sensitive, "MOV eax\nmov ebx"), 1, "the upper case hit should be missed");
  }

  /// The whole word switch is stored on the query rather than folded into the
  /// pattern, because `\b` cannot express the rule for a pattern that does not
  /// itself begin and end with a word character. See `scan::whole_word_at`.
  #[test]
  fn the_whole_word_switch_reaches_the_query() {
    let q = Query::new("mov", Options::none().whole_word()).expect("compiles");
    assert!(q.options().whole_word);
    assert_eq!(count(&q, "mov eax\nmovzx eax"), 1, "'mov' inside 'movzx' is not a whole word");
  }

  #[test]
  fn an_empty_pattern_is_not_an_error_and_claims_no_matches() {
    let q = Query::new("", Options::none()).expect("an empty pattern compiles");
    assert!(!q.is_matchable(), "an empty pattern must report itself as unmatchable");
    assert_eq!(super::super::scan::MatchSet::find(&q, "anything at all").len(), 0);
  }

  /// A bad pattern has to come back as a diagnosable error rather than as no
  /// matches, or the user is told the script does not contain what they can
  /// plainly see in it.
  #[test]
  fn a_pattern_that_does_not_compile_says_why() {
    let err = Query::new("(unclosed", Options::none().regex()).expect_err("must not compile");
    assert!(err.reason().contains("unclosed group"), "the reason does not say what is wrong:\n{}", err.reason());
    // Display exists so the error can go straight into a label or a log line.
    assert!(!err.to_string().is_empty(), "Display gave nothing");
  }

  /// Case folding has to reach the regex engine even on the literal path, or
  /// `case_insensitive` would work in regex mode and quietly do nothing when the
  /// regex switch was off.
  #[test]
  fn case_folding_applies_to_a_literal_pattern_too() {
    let q = Query::new("0xab", Options::none().case_insensitive()).expect("compiles");
    assert_eq!(count(&q, "mov eax, 0xAB"), 1, "a hex literal should match either case");
    let exact = Query::new("0xab", Options::none()).expect("compiles");
    assert_eq!(count(&exact, "mov eax, 0xAB"), 0, "and not when folding is off");
  }

  /// `^` and `$` have to mean lines here. Without this the anchors match only
  /// the very start and the very end of the whole buffer, so `^alloc` finds one
  /// line of a forty-line script and reports the regex engine as broken.
  #[test]
  fn the_anchors_are_about_lines_not_about_the_buffer() {
    let q = Query::new("^alloc", Options::none().regex()).expect("compiles");
    let text = "nop\nalloc(a, 4)\ndealloc(a)\nalloc(b, 4)\n";
    let m = super::super::MatchSet::find(&q, text);
    assert_eq!(m.len(), 2, "both alloc lines start a line:\n{text}");

    let dollar = Query::new("^$", Options::none().regex()).expect("compiles");
    let blanks = super::super::MatchSet::find(&dollar, "a\n\nb\n\n");
    assert_eq!(blanks.len(), 2, "both blank lines are a line that is only an anchor:\na\n\nb\n\n");
  }

  fn count(q: &Query, text: &str) -> usize { super::super::scan::MatchSet::find(q, text).len() }
}
