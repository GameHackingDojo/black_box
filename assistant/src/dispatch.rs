use serde_json::Value;

use crate::client::Error;
use crate::event::TurnContext;
use crate::message::ToolSpec;

#[derive(Debug, Clone)]
pub struct ToolError {
  code: String,
  message: String,
}

impl ToolError {
  pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
    Self { code: code.into(), message: message.into() }
  }

  pub fn code(&self) -> &str {
    &self.code
  }

  pub fn message(&self) -> &str {
    &self.message
  }

  pub fn is_denied(&self) -> bool {
    self.code == "denied"
  }
}

impl From<Error> for ToolError {
  fn from(error: Error) -> Self {
    Self::new("tool_error", error.message())
  }
}

impl std::fmt::Display for ToolError {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.write_str(&self.message)
  }
}

impl std::error::Error for ToolError {}

#[derive(Clone)]
pub struct CallCtx {
  pub context: TurnContext,
}

pub trait ToolProvider: Send + Sync {
  fn app_catalog(&self) -> Vec<ToolSpec>;
  fn call(&self, name: &str, args: &Value, ctx: &CallCtx) -> Result<Value, ToolError>;
}

pub struct Dispatcher {
  provider: Box<dyn ToolProvider>,
}

impl Dispatcher {
  pub fn new(provider: Box<dyn ToolProvider>) -> Self {
    Self { provider }
  }

  pub fn catalog(&self) -> Vec<ToolSpec> {
    self.provider.app_catalog()
  }

  pub fn call(&self, name: &str, args: &Value, ctx: &TurnContext) -> Result<Value, ToolError> {
    ctx.authorize_tool(name, args).map_err(|error| ToolError::new("denied", error.message()))?;
    self.provider.call(name, args, &CallCtx { context: ctx.clone() })
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::event::ToolPolicy;
  use crate::message::ToolSpec;
  use serde_json::json;
  use std::sync::Arc;
  use std::sync::atomic::AtomicBool;

  struct Echo;

  impl ToolProvider for Echo {
    fn app_catalog(&self) -> Vec<ToolSpec> {
      vec![ToolSpec::new("echo", "echo a value", json!({"type": "object"}))]
    }

    fn call(&self, _name: &str, args: &Value, _ctx: &CallCtx) -> Result<Value, ToolError> {
      Ok(args.clone())
    }
  }

  #[test]
  fn a_dispatcher_calls_its_provider_after_policy() {
    let dispatcher = Dispatcher::new(Box::new(Echo));
    let ctx = TurnContext::new(Arc::new(AtomicBool::new(false))).with_policy(ToolPolicy { allow_writes: false, allow_control: false });
    assert_eq!(dispatcher.call("echo", &json!({"x": 1}), &ctx).unwrap(), json!({"x": 1}));
    assert_eq!(dispatcher.catalog().len(), 1);
  }

  #[test]
  fn a_dispatcher_denies_a_write_before_calling_the_provider() {
    let dispatcher = Dispatcher::new(Box::new(Echo));
    let ctx = TurnContext::new(Arc::new(AtomicBool::new(false)));
    let error = dispatcher.call("write_memory", &json!({"hex": "90"}), &ctx).unwrap_err();
    assert!(error.is_denied());
    assert!(error.message().contains("writes are disabled"));
  }
}
