//! One chat message, one tool declaration, and the tool call a model asks for.
//!
//! The shapes are the chat-completions wire format and nothing more: a host
//! that speaks that format can use this crate as-is, and a test can compare a
//! request body against the protocol without knowing anything about Muramasa.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// One entry in a conversation.
///
/// The tag is the protocol's `role`, so serialising a message produces the
/// object the endpoint expects without a second conversion step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "lowercase")]
pub enum Message {
  System {
    content: String,
  },
  User {
    content: String,
  },
  Assistant {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<ToolCall>,
  },
  Tool {
    tool_call_id: String,
    content: String,
  },
}

impl Message {
  pub fn system(content: impl Into<String>) -> Self {
    Self::System { content: content.into() }
  }

  pub fn user(content: impl Into<String>) -> Self {
    Self::User { content: content.into() }
  }

  pub fn assistant(content: impl Into<String>, tool_calls: Vec<ToolCall>) -> Self {
    let text = content.into();
    Self::Assistant { content: if text.trim().is_empty() { None } else { Some(text) }, tool_calls }
  }

  pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
    Self::Tool { tool_call_id: tool_call_id.into(), content: content.into() }
  }
}

/// The function a model asked to run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunctionCall {
  pub name: String,
  /// The arguments as the model wrote them: a JSON object in a string.  Kept
  /// unparsed because a malformed argument is the model's mistake and the host
  /// should be able to report it verbatim instead of failing the whole turn.
  pub arguments: String,
}

fn function_kind() -> String {
  "function".to_string()
}

/// One tool invocation in an assistant message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
  pub id: String,
  #[serde(rename = "type", default = "function_kind")]
  pub kind: String,
  pub function: FunctionCall,
}

impl ToolCall {
  /// The arguments as JSON, or `Value::Null` when they are not an object.
  pub fn arguments(&self) -> Value {
    serde_json::from_str(&self.function.arguments).unwrap_or(Value::Null)
  }
}

/// A tool the model may call, described as JSON Schema.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolSpec {
  pub name: String,
  pub description: String,
  pub parameters: Value,
}

impl ToolSpec {
  pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
    Self { name: name.into(), description: description.into(), parameters }
  }

  /// The declaration in the form the request's `tools` array expects.
  pub fn wire(&self) -> Value {
    json!({
      "type": "function",
      "function": {
        "name": self.name,
        "description": self.description,
        "parameters": self.parameters,
      }
    })
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn messages_serialise_with_the_protocol_role() {
    let user = serde_json::to_value(Message::user("hello")).unwrap();
    assert_eq!(user, json!({"role": "user", "content": "hello"}));

    let tool = serde_json::to_value(Message::tool("call_1", "42")).unwrap();
    assert_eq!(tool, json!({"role": "tool", "tool_call_id": "call_1", "content": "42"}));
  }

  #[test]
  fn an_assistant_tool_call_omits_empty_content() {
    let call = ToolCall { id: "call_1".into(), kind: "function".into(), function: FunctionCall { name: "read_memory".into(), arguments: "{}".into() } };
    let value = serde_json::to_value(Message::assistant("", vec![call])).unwrap();
    assert!(value.get("content").is_none());
    assert_eq!(value["tool_calls"][0]["function"]["name"], "read_memory");
  }

  #[test]
  fn a_tool_spec_wraps_itself_as_a_function() {
    let spec = ToolSpec::new("ping", "say pong", json!({"type": "object", "properties": {}}));
    let wire = spec.wire();
    assert_eq!(wire["type"], "function");
    assert_eq!(wire["function"]["name"], "ping");
  }
}
