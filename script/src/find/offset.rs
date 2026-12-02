//! Byte offsets and character offsets, which are not the same thing.
//!
//! `regex` reports where a match is as a byte offset. GTK reports where an
//! iterator is as a character offset. For ASCII text the two coincide, and
//! script bodies are nearly always ASCII, which is exactly why getting this
//! wrong goes unnoticed: the highlight lands in the right place right up until
//! somebody writes a comment in Greek and the last two characters of the line
//! stop being highlighted.
//!
//! The conversion belongs here rather than in the widget layer because it is
//! the one part of find and replace that can be wrong without anything looking
//! wrong.

/// A text's byte-to-character correspondence, built once per search.
///
/// Every character offset the editor asks for is answered by a binary search
/// over the byte offset of each character, so a scan of a large buffer costs
/// one pass to build and a handful of comparisons per match after that.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OffsetMap {
  /// The byte offset of each character in order, so its length is the character
  /// count and `byte_of_char[i]` is where character `i` begins.
  byte_of_char: Vec<usize>,
  /// The text's length in bytes, which is not in `byte_of_char`: that holds one
  /// entry per character and so stops one character short of the end.
  byte_len: usize,
}

impl OffsetMap {
  /// Map a text. Cost is one pass over the text and eight bytes per character.
  pub fn new(text: &str) -> Self { Self { byte_of_char: text.char_indices().map(|(at, _)| at).collect(), byte_len: text.len() } }

  /// The number of characters, which is what GTK calls the text's length.
  pub fn chars(&self) -> usize { self.byte_of_char.len() }

  /// The character offset for a byte offset.
  ///
  /// An offset past the end of the text clamps to the end, which is the answer
  /// for a match that finishes on the last character. An offset that lands
  /// *inside* a character has no exact answer; this returns the offset of the
  /// character containing it rather than refusing, because a highlight in
  /// slightly the wrong place is a smaller failure than a search that stops
  /// working the moment the buffer has a non-ASCII character in it.
  pub fn char_offset(&self, byte: usize) -> usize {
    if byte >= self.byte_len {
      return self.chars();
    }
    match self.byte_of_char.binary_search(&byte) {
      Ok(at) => at,
      Err(0) => 0,
      Err(would_be) => would_be - 1,
    }
  }

  /// The byte offset for a character offset, clamped to the end of the text.
  pub fn byte_offset(&self, char_offset: usize) -> usize { self.byte_of_char.get(char_offset).copied().unwrap_or(self.byte_len) }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// The failure this module exists to prevent: a search that is right on ASCII
  /// and quietly wrong the moment the text is not. Every offset here is checked
  /// against a hand-counted character position, not against another byte offset.
  #[test]
  fn a_non_ascii_character_moves_both_counters_apart() {
    //  'a' is byte 0/char 0, the two-byte accented 'e' is byte 1/char 1, so
    //  'z' is byte 3/char 2. A byte offset handed straight to GTK would put the
    //  cursor between the two halves of the accented character.
    let text = "aéz";
    let map = OffsetMap::new(text);
    assert_eq!(map.chars(), 3, "three characters, not four bytes:\n{text}");
    assert_eq!(map.byte_len, 4, "four bytes, which is a different number entirely");
    assert_eq!(map.char_offset(0), 0);
    assert_eq!(map.char_offset(1), 1, "start of the accented 'e':\n{text}");
    assert_eq!(map.char_offset(3), 2, "start of 'z', which is byte 3:\n{text}");
    assert_eq!(map.char_offset(4), 3, "one past the end clamps to the end");
  }

  /// A match that finishes on the last character ends at the text's byte length,
  /// which has no entry in `byte_of_char` because there is no character there.
  /// Clamping to the character count is the only answer that means "the end".
  #[test]
  fn the_end_of_the_text_is_an_offset_like_any_other() {
    let map = OffsetMap::new("ab");
    assert_eq!(map.char_offset(2), 2, "the end of the text is not inside any character");
    assert_eq!(map.byte_offset(2), 2);
    assert_eq!(map.byte_offset(99), 2, "past the end clamps back");
  }

  /// A byte offset inside a character cannot be honoured, and guessing the
  /// containing character is better than refusing.
  #[test]
  fn an_offset_inside_a_character_resolves_to_that_character() {
    let map = OffsetMap::new("é");
    // 'e' occupies bytes 0..2; byte 1 is the continuation byte.
    assert_eq!(map.char_offset(1), 0, "byte 1 is inside the accented 'e'");
    assert_eq!(map.byte_offset(0), 0);
  }

  /// Every character must map both ways, or a search would walk off the end of
  /// the buffer on some inputs. This is the property that makes the two counters
  /// interchangeable.
  #[test]
  fn every_character_maps_both_ways() {
    for text in ["", "a", "ascii only", "mixed éè text", "κόσμε", "日本語のテキスト", "emoji 🎉 tail"] {
      let map = OffsetMap::new(text);
      for ch in 0..map.chars() {
        let byte = map.byte_offset(ch);
        assert_eq!(map.char_offset(byte), ch, "round trip broke at char {ch} of {text:?}");
      }
      assert_eq!(map.char_offset(text.len()), map.chars(), "end of {text:?}");
    }
  }
}
