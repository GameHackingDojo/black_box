//! The tool loop: ask, run the tools the model asked for, ask again.
//!
//! The loop is here rather than in the host because "what happens after a tool
//! call" is protocol, not application: append the assistant's call, append one
//! tool result per call, repeat.  The host only supplies the dispatcher, so it
//! never sees the wire format and the loop never sees a Muramasa type.

use serde_json::Value;

use crate::client::{Client, Error};
use crate::dispatch::Dispatcher;
use crate::event::{ToolCategory, ToolOutcome, TurnContext, TurnEvent};
use crate::message::Message;

/// A conversation, including the system prompt that opens it.
#[derive(Debug, Clone)]
pub struct Conversation {
  messages: Vec<Message>,
  keep_system: bool,
  /// How many tool rounds one turn may use before it is cut off.  A model that
  /// keeps calling the same failing tool would otherwise spin forever.
  pub max_tool_rounds: usize,
}

impl Conversation {
  pub fn new(system: impl Into<String>) -> Self {
    Self { messages: vec![Message::system(system)], keep_system: true, max_tool_rounds: 12 }
  }

  pub fn without_system() -> Self {
    Self { messages: Vec::new(), keep_system: false, max_tool_rounds: 12 }
  }

  pub fn messages(&self) -> &[Message] {
    &self.messages
  }

  pub fn push_user(&mut self, text: impl Into<String>) {
    self.messages.push(Message::user(text));
  }

  /// Drop everything the user and the model said, keeping the system prompt.
  pub fn clear(&mut self) {
    if self.keep_system {
      self.messages.truncate(1);
    } else {
      self.messages.clear();
    }
  }

  pub fn is_empty(&self) -> bool {
    self.messages.is_empty() || (self.keep_system && self.messages.len() == 1)
  }
}

/// What a completed turn produced.
#[derive(Debug, Clone, Default)]
pub struct Turn {
  /// The model's final text, which may be empty when it answered with a tool
  /// call that produced nothing to say.
  pub text: String,
  pub tool_rounds: usize,
  pub tool_calls: usize,
}

/// Why a turn ended.
#[derive(Debug, Clone)]
pub enum TurnOutcome {
  Done(Turn),
  /// The caller's cancel flag was set; whatever was said so far stays in the
  /// conversation, so asking again continues from there.
  Cancelled,
}

/// Run one user turn to completion.
///
/// The dispatcher owns the tool catalog, the policy gate, and the host call.
/// The loop here only sequences requests and appends what each call produced.
pub fn run_turn(client: &Client, conversation: &mut Conversation, dispatcher: &Dispatcher, ctx: &TurnContext) -> Result<TurnOutcome, Error> {
  let tools = dispatcher.catalog();
  let mut rounds = 0usize;
  let mut calls = 0usize;
  ctx.emit(TurnEvent::TurnStarted);
  loop {
    if ctx.cancelled() {
      ctx.emit(TurnEvent::Cancelled);
      return Ok(TurnOutcome::Cancelled);
    }
    ctx.emit(TurnEvent::RequestStarted { round: rounds });
    let reply = match client.complete(&conversation.messages, &tools, ctx) {
      Ok(reply) => reply,
      Err(error) => {
        ctx.emit(TurnEvent::Failed { message: error.message().to_string() });
        return Err(error);
      }
    };
    let content = reply.message.content.unwrap_or_default();
    let requested = reply.message.tool_calls;
    let has_calls = !requested.is_empty();
    conversation.messages.push(Message::assistant(content.clone(), requested.clone()));
    if !has_calls {
      ctx.emit(TurnEvent::TurnDone { text: content.clone(), tool_calls: calls });
      return Ok(TurnOutcome::Done(Turn { text: content, tool_rounds: rounds, tool_calls: calls }));
    }
    if rounds >= conversation.max_tool_rounds {
      let error = Error::new(format!("the assistant used more than {} tool rounds without finishing", conversation.max_tool_rounds));
      ctx.emit(TurnEvent::Failed { message: error.message().to_string() });
      return Err(error);
    }
    rounds += 1;
    for call in requested {
      if ctx.cancelled() {
        ctx.emit(TurnEvent::Cancelled);
        return Ok(TurnOutcome::Cancelled);
      }
      calls += 1;
      let name = call.function.name;
      let args: Value = serde_json::from_str(&call.function.arguments).unwrap_or(Value::Null);
      let category = ToolCategory::for_name(&name);
      ctx.emit(TurnEvent::ToolStarted { id: call.id.clone(), name: name.clone(), category, arguments: call.function.arguments.clone() });
      let message = match dispatcher.call(&name, &args, ctx) {
        Ok(value) => {
          let text = match value {
            Value::String(text) => text,
            other => other.to_string(),
          };
          let outcome = if text.trim_start().starts_with("error:") { ToolOutcome::Error } else { ToolOutcome::Ok };
          ctx.emit(TurnEvent::ToolFinished { id: call.id.clone(), outcome });
          Message::tool(call.id, text)
        }
        Err(error) => {
          let outcome = if error.is_denied() { ToolOutcome::Denied } else { ToolOutcome::Error };
          ctx.emit(TurnEvent::ToolFinished { id: call.id.clone(), outcome });
          Message::tool(call.id, format!("error: {}", error.message()))
        }
      };
      conversation.messages.push(message);
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::client::{Config, ReplyMessage, Transport};
  use crate::dispatch::{CallCtx, ToolError, ToolProvider};
  use crate::message::ToolSpec;
  use std::collections::VecDeque;
  use std::sync::Arc;
  use std::sync::Mutex;

  #[derive(Default, Clone)]
  struct Fake {
    replies: Arc<Mutex<VecDeque<String>>>,
    requests: Arc<Mutex<Vec<String>>>,
  }

  impl Fake {
    fn with(replies: &[&str]) -> Self {
      Self { replies: Arc::new(Mutex::new(replies.iter().map(|s| s.to_string()).collect())), requests: Arc::new(Mutex::new(Vec::new())) }
    }
  }

  impl Transport for Fake {
    fn post(&self, _url: &str, _bearer: Option<&str>, body: &str) -> Result<String, Error> {
      self.requests.lock().unwrap().push(body.to_string());
      self.replies.lock().unwrap().pop_front().ok_or_else(|| Error::new("no scripted reply"))
    }
  }

  fn client(fake: Fake) -> Client {
    Client::with_transport(Config::default(), Box::new(fake))
  }

  fn ctx() -> TurnContext {
    TurnContext::new(Arc::new(std::sync::atomic::AtomicBool::new(false)))
  }

  struct Scripted {
    calls: Arc<Mutex<Vec<(String, String)>>>,
    result: String,
  }

  impl ToolProvider for Scripted {
    fn app_catalog(&self) -> Vec<ToolSpec> {
      Vec::new()
    }

    fn call(&self, name: &str, args: &Value, _ctx: &CallCtx) -> Result<Value, ToolError> {
      self.calls.lock().unwrap().push((name.to_string(), args.to_string()));
      Ok(Value::String(self.result.clone()))
    }
  }

  fn dispatcher(result: &str) -> (Dispatcher, Arc<Mutex<Vec<(String, String)>>>) {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let provider = Scripted { calls: calls.clone(), result: result.to_string() };
    (Dispatcher::new(Box::new(provider)), calls)
  }

  #[test]
  fn a_plain_answer_needs_no_tools() {
    let fake = Fake::with(&[r#"{"choices":[{"message":{"content":"hello"}}]}"#]);
    let mut conv = Conversation::new("sys");
    conv.push_user("hi");
    let (dispatcher, calls) = dispatcher("");
    let outcome = run_turn(&client(fake), &mut conv, &dispatcher, &ctx()).unwrap();
    let TurnOutcome::Done(turn) = outcome else { panic!("cancelled") };
    assert_eq!(turn.text, "hello");
    assert!(calls.lock().unwrap().is_empty());
    assert_eq!(conv.messages().len(), 3);
  }

  #[test]
  fn tools_run_and_their_results_are_appended() {
    let fake = Fake::with(&[
      r#"{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"compute","arguments":"{\"a\":2,\"b\":3}"}}]}}]}"#,
      r#"{"choices":[{"message":{"content":"5"}}]}"#,
    ]);
    let mut conv = Conversation::new("sys");
    conv.push_user("2+3?");
    let (dispatcher, calls) = dispatcher("5");
    let outcome = run_turn(&client(fake), &mut conv, &dispatcher, &ctx()).unwrap();
    let TurnOutcome::Done(turn) = outcome else { panic!("cancelled") };
    assert_eq!(turn.text, "5");
    assert_eq!(turn.tool_rounds, 1);
    assert_eq!(turn.tool_calls, 1);
    assert_eq!(*calls.lock().unwrap(), vec![("compute".to_string(), r#"{"a":2,"b":3}"#.to_string())]);
    assert!(conv.messages().iter().any(|m| matches!(m, Message::Tool { tool_call_id, .. } if tool_call_id == "c1")));
  }

  #[test]
  fn a_cancelled_turn_stops_before_the_next_request() {
    let fake = Fake::with(&[r#"{"choices":[{"message":{"content":"unused"}}]}"#]);
    let mut conv = Conversation::new("sys");
    conv.push_user("hi");
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let (dispatcher, _) = dispatcher("");
    let outcome = run_turn(&client(fake), &mut conv, &dispatcher, &TurnContext::new(cancel)).unwrap();
    assert!(matches!(outcome, TurnOutcome::Cancelled));
    assert_eq!(conv.messages().len(), 2);
  }

  #[test]
  fn the_round_budget_is_enforced() {
    let tool = r#"{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"loop","arguments":"{}"}}]}}]}"#;
    let fake = Fake::with(&[tool; 4]);
    let mut conv = Conversation::new("sys");
    conv.max_tool_rounds = 2;
    conv.push_user("go");
    let (dispatcher, _) = dispatcher("ok");
    let err = run_turn(&client(fake), &mut conv, &dispatcher, &ctx()).unwrap_err();
    assert!(err.message().contains("tool rounds"));
  }

  #[test]
  fn clear_keeps_the_system_prompt() {
    let mut conv = Conversation::new("sys");
    conv.push_user("hi");
    conv.clear();
    assert_eq!(conv.messages().len(), 1);
    assert!(matches!(&conv.messages()[0], Message::System { content } if content == "sys"));
    assert!(conv.is_empty());
  }

  #[test]
  fn an_assistant_reply_survives_a_second_request() {
    let fake = Fake::with(&[r#"{"choices":[{"message":{"content":"first"}}]}"#, r#"{"choices":[{"message":{"content":"second"}}]}"#]);
    let client = client(fake.clone());
    let mut conv = Conversation::new("sys");
    let (dispatcher, _) = dispatcher("");
    conv.push_user("one");
    let _ = run_turn(&client, &mut conv, &dispatcher, &ctx()).unwrap();
    conv.push_user("two");
    let _ = run_turn(&client, &mut conv, &dispatcher, &ctx()).unwrap();
    let requests = fake.requests.lock().unwrap();
    let second: serde_json::Value = serde_json::from_str(&requests[1]).unwrap();
    assert_eq!(second["messages"].as_array().unwrap().len(), 4);
    assert_eq!(second["messages"][2]["content"], "first");
  }

  #[test]
  fn a_reply_without_text_or_tools_is_an_empty_turn() {
    let fake = Fake::with(&[r#"{"choices":[{"message":{}}]}"#]);
    let mut conv = Conversation::new("sys");
    let (dispatcher, _) = dispatcher("");
    let outcome = run_turn(&client(fake), &mut conv, &dispatcher, &ctx()).unwrap();
    let TurnOutcome::Done(turn) = outcome else { panic!("cancelled") };
    assert!(turn.text.is_empty());
    assert_eq!(turn.tool_rounds, 0);
  }

  #[test]
  fn reply_message_defaults_are_empty() {
    let m = ReplyMessage::default();
    assert!(m.content.is_none());
    assert!(m.tool_calls.is_empty());
  }
}
