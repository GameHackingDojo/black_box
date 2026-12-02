//! The HTTP half: one blocking POST per model turn.
//!
//! The transport is a trait so the rest of the crate never depends on a live
//! endpoint.  Tests script replies through [`Transport`], and a front end that
//! already owns an HTTP stack can supply its own.

use std::fmt;
use std::time::Duration;

use serde::Deserialize;
use serde_json::{Value, json};

use crate::event::TurnContext;
use crate::message::{Message, ToolCall, ToolSpec};
use crate::mode::Mode;

/// Where to send a turn, and how to shape it.
#[derive(Debug, Clone)]
pub struct Config {
  /// The API root, e.g. `https://api.openai.com/v1` or `http://localhost:11434/v1`.
  pub base_url: String,
  pub api_key: String,
  pub model: String,
  pub mode: Mode,
  /// Sampling temperature; a negative value leaves the endpoint's default alone.
  pub temperature: f32,
  pub timeout: Duration,
}

impl Default for Config {
  fn default() -> Self {
    Self { base_url: "https://api.openai.com/v1".into(), api_key: String::new(), model: "gpt-4o-mini".into(), mode: Mode::Chat, temperature: 0.2, timeout: Duration::from_secs(120) }
  }
}

impl Config {
  pub fn endpoint(&self) -> String {
    format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
  }
}

/// One failed request or an unusable reply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);

impl Error {
  pub fn new(message: impl Into<String>) -> Self {
    Self(message.into())
  }

  pub fn message(&self) -> &str {
    &self.0
  }
}

impl fmt::Display for Error {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(&self.0)
  }
}

impl std::error::Error for Error {}

impl From<reqwest::Error> for Error {
  fn from(e: reqwest::Error) -> Self {
    Self(e.to_string())
  }
}

impl From<std::io::Error> for Error {
  fn from(e: std::io::Error) -> Self {
    Self(e.to_string())
  }
}

impl From<serde_json::Error> for Error {
  fn from(e: serde_json::Error) -> Self {
    Self(format!("the reply was not JSON: {e}"))
  }
}

/// How a request reaches the endpoint.
pub trait Transport: Send + Sync {
  fn post(&self, url: &str, bearer: Option<&str>, body: &str) -> Result<String, Error>;
}

/// The real transport: blocking `reqwest` with a whole-request timeout.
pub struct HttpTransport {
  client: reqwest::blocking::Client,
}

impl HttpTransport {
  pub fn new(timeout: Duration) -> Result<Self, Error> {
    let client = reqwest::blocking::Client::builder().timeout(timeout).build()?;
    Ok(Self { client })
  }
}

impl Transport for HttpTransport {
  fn post(&self, url: &str, bearer: Option<&str>, body: &str) -> Result<String, Error> {
    let mut request = self.client.post(url).header(reqwest::header::CONTENT_TYPE, "application/json").body(body.to_string());
    if let Some(key) = bearer.filter(|k| !k.trim().is_empty()) {
      request = request.bearer_auth(key);
    }
    let response = request.send()?;
    let status = response.status();
    let text = response.text()?;
    if !status.is_success() {
      return Err(Error::new(format!("the endpoint returned {status}: {}", clip(&text, 800))));
    }
    Ok(text)
  }
}

/// What the model said.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReplyMessage {
  pub content: Option<String>,
  pub tool_calls: Vec<ToolCall>,
}

/// One model turn, tool calls included.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Reply {
  pub message: ReplyMessage,
  pub finish_reason: Option<String>,
  pub usage: Option<Value>,
}

/// A configured client.  Holds no conversation state; see `runner`.
pub struct Client {
  config: Config,
  transport: Box<dyn Transport>,
}

impl Client {
  pub fn new(config: Config) -> Result<Self, Error> {
    let timeout = config.timeout;
    Ok(Self { config, transport: Box::new(HttpTransport::new(timeout)?) })
  }

  /// A client over a caller-supplied transport, for tests and for hosts that
  /// route requests themselves.
  pub fn with_transport(config: Config, transport: Box<dyn Transport>) -> Self {
    Self { config, transport }
  }

  pub fn config(&self) -> &Config {
    &self.config
  }

  /// Send one turn and return the model's reply.
  pub fn complete(&self, messages: &[Message], tools: &[ToolSpec], _ctx: &TurnContext) -> Result<Reply, Error> {
    let body = request_body(&self.config, messages, tools);
    let text = self.transport.post(&self.config.endpoint(), Some(&self.config.api_key), &serde_json::to_string(&body)?)?;
    parse_reply(&text)
  }
}

fn request_body(config: &Config, messages: &[Message], tools: &[ToolSpec]) -> Value {
  let mut body = json!({
    "model": config.model,
    "messages": messages,
    "stream": false,
  });
  if config.temperature >= 0.0 {
    body["temperature"] = json!(config.temperature);
  }
  if !tools.is_empty() {
    body["tools"] = Value::Array(tools.iter().map(ToolSpec::wire).collect());
    body["tool_choice"] = json!("auto");
  }
  body
}

#[derive(Deserialize)]
struct WireReply {
  #[serde(default)]
  choices: Vec<WireChoice>,
  #[serde(default)]
  error: Option<WireError>,
  #[serde(default)]
  usage: Option<Value>,
}

#[derive(Deserialize)]
struct WireChoice {
  message: WireMessage,
  #[serde(default)]
  finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct WireMessage {
  #[serde(default)]
  content: Option<String>,
  #[serde(default)]
  tool_calls: Option<Vec<ToolCall>>,
  #[serde(default)]
  refusal: Option<String>,
}

#[derive(Deserialize)]
struct WireError {
  #[serde(default)]
  message: String,
}

fn parse_reply(text: &str) -> Result<Reply, Error> {
  let wire: WireReply = serde_json::from_str(text).map_err(|e| Error::new(format!("the reply was not JSON ({e}): {}", clip(text, 400))))?;
  if let Some(err) = wire.error {
    return Err(Error::new(if err.message.is_empty() { format!("the endpoint reported an error: {}", clip(text, 400)) } else { err.message }));
  }
  let Some(choice) = wire.choices.into_iter().next() else {
    return Err(Error::new(format!("the endpoint returned no choices: {}", clip(text, 400))));
  };
  let content = choice.message.content.filter(|c| !c.trim().is_empty()).or(choice.message.refusal.filter(|c| !c.trim().is_empty()));
  Ok(Reply { message: ReplyMessage { content, tool_calls: choice.message.tool_calls.unwrap_or_default() }, finish_reason: choice.finish_reason, usage: wire.usage })
}

fn clip(text: &str, limit: usize) -> String {
  if text.chars().count() <= limit {
    return text.to_string();
  }
  let mut out: String = text.chars().take(limit).collect();
  out.push('…');
  out
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn the_endpoint_joins_without_double_slashes() {
    let mut c = Config::default();
    c.base_url = "http://localhost:11434/v1/".into();
    assert_eq!(c.endpoint(), "http://localhost:11434/v1/chat/completions");
  }

  #[test]
  fn a_request_carries_the_model_messages_and_tools() {
    let config = Config { model: "test-model".into(), ..Config::default() };
    let tools = vec![ToolSpec::new("ping", "say pong", json!({"type": "object"}))];
    let body = request_body(&config, &[Message::system("sys"), Message::user("hi")], &tools);
    assert_eq!(body["model"], "test-model");
    assert_eq!(body["messages"][0]["role"], "system");
    assert_eq!(body["messages"][0]["content"], "sys");
    assert_eq!(body["tools"][0]["function"]["name"], "ping");
    assert_eq!(body["tool_choice"], "auto");
    assert_eq!(body["stream"], false);
  }

  #[test]
  fn no_tools_means_no_tools_key() {
    let body = request_body(&Config::default(), &[Message::user("hi")], &[]);
    assert!(body.get("tools").is_none());
  }

  #[test]
  fn a_tool_call_reply_parses() {
    let text = r#"{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"read_memory","arguments":"{\"address\":\"0x10\"}"}}]},"finish_reason":"tool_calls"}]}"#;
    let reply = parse_reply(text).unwrap();
    assert_eq!(reply.message.tool_calls.len(), 1);
    assert_eq!(reply.message.tool_calls[0].function.name, "read_memory");
    assert_eq!(reply.finish_reason.as_deref(), Some("tool_calls"));
  }

  #[test]
  fn an_error_body_is_reported_verbatim() {
    let text = r#"{"error":{"message":"invalid key"}}"#;
    assert_eq!(parse_reply(text).unwrap_err().message(), "invalid key");
  }

  #[test]
  fn an_empty_choice_list_is_an_error() {
    let err = parse_reply(r#"{"choices":[]}"#).unwrap_err();
    assert!(err.message().contains("no choices"));
  }

  #[test]
  fn the_default_client_builds() {
    assert!(Client::new(Config::default()).is_ok());
  }
}
