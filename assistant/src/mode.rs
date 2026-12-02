use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
  #[default]
  Chat,
  Agent,
}

impl Mode {
  pub fn is_agent(self) -> bool {
    matches!(self, Self::Agent)
  }

  pub fn as_str(self) -> &'static str {
    match self {
      Self::Chat => "chat",
      Self::Agent => "agent",
    }
  }

  pub fn label(self) -> &'static str {
    match self {
      Self::Chat => "Ask",
      Self::Agent => "Act",
    }
  }

  pub fn toggle(self) -> Self {
    match self {
      Self::Chat => Self::Agent,
      Self::Agent => Self::Chat,
    }
  }

  pub fn parse(value: &str) -> Option<Self> {
    match value.trim().to_ascii_lowercase().as_str() {
      "chat" | "ask" => Some(Self::Chat),
      "agent" | "act" => Some(Self::Agent),
      _ => None,
    }
  }

  pub fn system_prompt(self) -> &'static str {
    match self {
      Self::Chat => "You are the assistant inside Muramasa, a game-hacking debugger and memory editor. \
In Ask mode you have no tools and cannot inspect or change a target. Answer from the conversation only. \
If the user asks you to read memory, resolve an address, disassemble, scan, pause, or write anything, say briefly that Ask mode cannot do that and suggest switching to Act mode. \
Keep answers short unless the user asks for detail.",
      Self::Agent => "You are the assistant inside Muramasa, a game-hacking debugger and memory editor. \
In Act mode, use the provided tools to inspect the attached target instead of guessing. \
Addresses may be written as hex (0x1234), decimal, or a scroll-list expression such as game.exe+0x1234. \
Report concrete addresses and values, and only claim a write succeeded when a tool result says it did. \
Writes are refused unless the user has enabled Allow writes. Keep answers short unless the user asks for detail.",
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn chat_is_the_default() {
    assert_eq!(Mode::default(), Mode::Chat);
    assert!(!Mode::Chat.is_agent());
    assert!(Mode::Agent.is_agent());
  }

  #[test]
  fn modes_round_trip_through_ron() {
    for mode in [Mode::Chat, Mode::Agent] {
      let text = ron::ser::to_string(&mode).unwrap();
      assert_eq!(ron::from_str::<Mode>(&text).unwrap(), mode);
    }
  }

  #[test]
  fn display_names_and_toggling_match_the_ui() {
    assert_eq!(Mode::Chat.label(), "Ask");
    assert_eq!(Mode::Agent.label(), "Act");
    assert_eq!(Mode::Chat.toggle(), Mode::Agent);
    assert_eq!(Mode::Agent.toggle(), Mode::Chat);
  }

  #[test]
  fn mode_names_are_recognised() {
    assert_eq!(Mode::parse(" ask "), Some(Mode::Chat));
    assert_eq!(Mode::parse("ACT"), Some(Mode::Agent));
    assert_eq!(Mode::parse(" chat "), Some(Mode::Chat));
    assert_eq!(Mode::parse(" agent "), Some(Mode::Agent));
    assert_eq!(Mode::parse("nonsense"), None);
  }

  #[test]
  fn system_prompts_use_the_display_names() {
    assert!(Mode::Chat.system_prompt().contains("Ask mode"));
    assert!(!Mode::Chat.system_prompt().contains("Chat mode"));
    assert!(Mode::Agent.system_prompt().contains("Act mode"));
    assert!(!Mode::Agent.system_prompt().contains("Agent mode"));
  }
}
