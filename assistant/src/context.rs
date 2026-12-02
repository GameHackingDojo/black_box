use crate::mode::Mode;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Rules {
  lines: Vec<String>,
}

impl Rules {
  pub fn parse(text: &str) -> Self {
    let lines = text
      .lines()
      .map(str::trim)
      .filter(|line| !line.is_empty() && !line.starts_with('#'))
      .map(|line| strip_marker(line).trim().to_string())
      .filter(|line| !line.is_empty())
      .collect();
    Self { lines }
  }

  pub fn lines(&self) -> &[String] {
    &self.lines
  }

  pub fn is_empty(&self) -> bool {
    self.lines.is_empty()
  }

  pub fn len(&self) -> usize {
    self.lines.len()
  }

  pub fn as_text(&self) -> String {
    self.lines.join("\n")
  }
}

fn strip_marker(line: &str) -> &str {
  for marker in ["- ", "* ", "• "] {
    if let Some(rest) = line.strip_prefix(marker) {
      return rest;
    }
  }
  let mut chars = line.chars();
  while chars.clone().next().is_some_and(|c| c.is_ascii_digit()) {
    chars.next();
  }
  let rest = chars.as_str();
  if rest.starts_with(". ") || rest.starts_with(") ") {
    &rest[2..]
  } else {
    line
  }
}

pub fn system_prompt(mode: Mode, rules: &Rules) -> String {
  let mut out = mode.system_prompt().to_string();
  if rules.is_empty() {
    return out;
  }
  out.push_str("\n\nThe user set these conversation rules. Follow every rule for the whole conversation. They override default style and behaviour, but they never grant tools or target writes; mode, Allow writes, and tool results still decide what actions are permitted. If a rule conflicts with a restriction, keep the restriction and explain it briefly.\n");
  for (index, rule) in rules.lines().iter().enumerate() {
    out.push_str(&format!("{}. {}\n", index + 1, rule));
  }
  out
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn rules_parse_lines_and_drop_blank_or_commented_lines() {
    let rules = Rules::parse("# notes\n\n- Keep answers short.\n2) Use CE instead of Lua.\n* Never guess an address.\n• Show the command you run.\n");
    assert_eq!(rules.len(), 4);
    assert_eq!(rules.lines()[0], "Keep answers short.");
    assert_eq!(rules.lines()[1], "Use CE instead of Lua.");
    assert_eq!(rules.lines()[2], "Never guess an address.");
    assert_eq!(rules.lines()[3], "Show the command you run.");
    assert_eq!(rules.as_text(), "Keep answers short.\nUse CE instead of Lua.\nNever guess an address.\nShow the command you run.");
  }

  #[test]
  fn empty_rules_leave_the_mode_prompt_alone() {
    assert_eq!(system_prompt(Mode::Chat, &Rules::default()), Mode::Chat.system_prompt());
  }

  #[test]
  fn rules_are_added_as_numbered_system_context() {
    let rules = Rules::parse("Use CE templates.\nNever claim a write succeeded without proof.");
    let prompt = system_prompt(Mode::Agent, &rules);
    assert!(prompt.starts_with(Mode::Agent.system_prompt()));
    assert!(prompt.contains("The user set these conversation rules"));
    assert!(prompt.contains("1. Use CE templates."));
    assert!(prompt.contains("2. Never claim a write succeeded without proof."));
    assert!(prompt.contains("never grant tools or target writes"));
  }
}
