/// The view a navigation history belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NavPane {
  Disasm,
  Hex,
}

/// A browser-style back/forward history of addresses for one view.
///
/// `index` is the position of the current entry. Pushing after going back
/// discards the entries ahead of the cursor, exactly like a browser tab.
#[derive(Debug, Clone, Default)]
pub struct NavHistory {
  entries: Vec<(u64, String)>,
  index: usize,
}

impl NavHistory {
  pub fn new() -> Self { Self::default() }

  /// Record a new current position, dropping any forward entries.
  pub fn push(&mut self, addr: u64, label: String) {
    self.entries.truncate(self.index + 1);
    self.entries.push((addr, label));
    self.index = self.entries.len() - 1;
  }

  /// Step one entry back, returning its address.
  pub fn back(&mut self) -> Option<u64> {
    if self.index > 0 {
      self.index -= 1;
      Some(self.entries[self.index].0)
    } else {
      None
    }
  }

  /// Step one entry forward, returning its address.
  pub fn forward(&mut self) -> Option<u64> {
    if self.index + 1 < self.entries.len() {
      self.index += 1;
      Some(self.entries[self.index].0)
    } else {
      None
    }
  }

  pub fn entries(&self) -> &[(u64, String)] { &self.entries }
  pub fn index(&self) -> usize { self.index }
  pub fn can_back(&self) -> bool { self.index > 0 }
  pub fn can_forward(&self) -> bool { self.index + 1 < self.entries.len() }

  pub fn clear(&mut self) {
    self.entries.clear();
    self.index = 0;
  }
}

/// One [`NavHistory`] per view, keyed by [`NavPane`].
#[derive(Debug, Clone, Default)]
pub struct NavHistories {
  disasm: NavHistory,
  hex: NavHistory,
}

impl NavHistories {
  pub fn new() -> Self { Self::default() }

  pub fn get(&self, pane: NavPane) -> &NavHistory {
    match pane {
      NavPane::Disasm => &self.disasm,
      NavPane::Hex => &self.hex,
    }
  }

  pub fn get_mut(&mut self, pane: NavPane) -> &mut NavHistory {
    match pane {
      NavPane::Disasm => &mut self.disasm,
      NavPane::Hex => &mut self.hex,
    }
  }
}
