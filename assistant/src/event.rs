use crossbeam::channel::{Sender, bounded};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::approval::{ApprovalChannel, ApprovalDecision, ApprovalRequest, Approver, NoApprover};
use crate::client::Error;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovalOption {
  pub id: String,
  pub label: String,
  pub kind: String,
}

impl ApprovalOption {
  pub fn new(id: impl Into<String>, label: impl Into<String>, kind: impl Into<String>) -> Self {
    Self { id: id.into(), label: label.into(), kind: kind.into() }
  }

  pub fn is_reject(&self) -> bool {
    let text = format!("{} {}", self.kind, self.label).to_lowercase();
    text.contains("reject") || text.contains("deny") || text.contains("cancel")
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolCategory {
  Read,
  Write,
  Control,
  Other,
}

impl ToolCategory {
  pub fn for_name(name: &str) -> Self {
    let lower = name.to_lowercase();
    if ["write", "set", "add", "create", "delete", "remove", "inject", "deinject", "deploy", "edit", "patch"].iter().any(|needle| lower.contains(needle)) {
      Self::Write
    } else if ["pause", "resume", "step", "attach", "detach", "terminate", "restart", "breakpoint", "watchpoint", "trace", "run", "enable", "disable", "activate"].iter().any(|needle| lower.contains(needle)) {
      Self::Control
    } else if ["read", "list", "get", "scan", "resolve", "disassemble", "dump", "query", "recent"].iter().any(|needle| lower.contains(needle)) {
      Self::Read
    } else {
      Self::Other
    }
  }

  pub fn as_str(&self) -> &'static str {
    match self {
      Self::Read => "read",
      Self::Write => "write",
      Self::Control => "control",
      Self::Other => "other",
    }
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ToolPolicy {
  pub allow_writes: bool,
  pub allow_control: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolOutcome {
  Ok,
  Denied,
  Error,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TurnEvent {
  TurnStarted,
  RequestStarted { round: usize },
  TextDelta { text: String },
  ThoughtDelta { text: String },
  ToolStarted { id: String, name: String, category: ToolCategory, arguments: String },
  ToolFinished { id: String, outcome: ToolOutcome },
  Progress { label: String, done: Option<usize>, total: Option<usize> },
  PermissionRequested { id: String, action: String, description: String, options: Vec<ApprovalOption> },
  TurnDone { text: String, tool_calls: usize },
  Cancelled,
  Failed { message: String },
}

#[derive(Clone)]
pub struct TurnContext {
  cancel: Arc<AtomicBool>,
  events: Option<Sender<TurnEvent>>,
  approver: Arc<dyn Approver>,
  policy: ToolPolicy,
}

impl Default for TurnContext {
  fn default() -> Self {
    Self::new(Arc::new(AtomicBool::new(false)))
  }
}

impl std::fmt::Debug for TurnContext {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("TurnContext").field("cancelled", &self.cancelled()).field("policy", &self.policy).finish()
  }
}

impl TurnContext {
  pub fn new(cancel: Arc<AtomicBool>) -> Self {
    Self { cancel, events: None, approver: Arc::new(NoApprover), policy: ToolPolicy::default() }
  }

  pub fn with_events(cancel: Arc<AtomicBool>, events: Sender<TurnEvent>) -> Self {
    Self { cancel, events: Some(events), approver: Arc::new(NoApprover), policy: ToolPolicy::default() }
  }

  pub fn with_approver(mut self, approver: Arc<dyn Approver>) -> Self {
    self.approver = approver;
    self
  }

  pub fn with_policy(mut self, policy: ToolPolicy) -> Self {
    self.policy = policy;
    self
  }

  pub fn with_approval_channel(self, tx: Sender<ApprovalRequest>) -> Self {
    self.with_approver(Arc::new(ApprovalChannel::new(tx)))
  }

  pub fn emit(&self, event: TurnEvent) {
    if let Some(events) = &self.events {
      let _ = events.send(event);
    }
  }

  pub fn cancelled(&self) -> bool {
    self.cancel.load(Ordering::Relaxed)
  }

  pub fn cancel_flag(&self) -> Arc<AtomicBool> {
    self.cancel.clone()
  }

  pub fn policy(&self) -> ToolPolicy {
    self.policy
  }

  pub fn request_approval(&self, id: impl Into<String>, action: impl Into<String>, description: impl Into<String>, options: Vec<ApprovalOption>) -> ApprovalDecision {
    if self.cancelled() {
      return ApprovalDecision::Cancel;
    }
    let id = id.into();
    let action = action.into();
    let description = description.into();
    self.emit(TurnEvent::PermissionRequested { id: id.clone(), action: action.clone(), description: description.clone(), options: options.clone() });
    let (tx, _rx) = bounded(1);
    let request = ApprovalRequest::new(id, action, description, options, tx);
    self.approver.approve(request)
  }

  pub fn authorize_tool(&self, name: &str, args: &Value) -> Result<(), Error> {
    match ToolCategory::for_name(name) {
      ToolCategory::Read | ToolCategory::Other => Ok(()),
      ToolCategory::Write if !self.policy.allow_writes => Err(Error::new("writes are disabled; enable Allow writes")),
      ToolCategory::Control if !self.policy.allow_control => Err(Error::new("target control is disabled by policy")),
      ToolCategory::Write | ToolCategory::Control => {
        let options = vec![ApprovalOption::new("allow", "Allow once", "allow_once"), ApprovalOption::new("reject", "Deny", "reject_once")];
        let description = format!("{} will run with {}", name, compact_args(args));
        let decision = self.request_approval(name, name, description, options);
        if decision == ApprovalDecision::Allow {
          return Ok(());
        }
        if let ApprovalDecision::Option(id) = &decision {
          if id == "allow" {
            return Ok(());
          }
        }
        Err(Error::new("the user denied this action"))
      }
    }
  }
}

fn compact_args(args: &Value) -> String {
  let text = args.to_string();
  if text.chars().count() <= 160 {
    return text;
  }
  let mut out: String = text.chars().take(160).collect();
  out.push('…');
  out
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn tool_categories_cover_the_existing_tool_names() {
    assert_eq!(ToolCategory::for_name("read_memory"), ToolCategory::Read);
    assert_eq!(ToolCategory::for_name("scan_aob"), ToolCategory::Read);
    assert_eq!(ToolCategory::for_name("write_memory"), ToolCategory::Write);
    assert_eq!(ToolCategory::for_name("scroll_set_value"), ToolCategory::Write);
    assert_eq!(ToolCategory::for_name("pause"), ToolCategory::Control);
  }

  #[test]
  fn events_are_round_trippable() {
    let event = TurnEvent::ToolStarted { id: "1".into(), name: "read_memory".into(), category: ToolCategory::Read, arguments: "{}".into() };
    let text = serde_json::to_string(&event).unwrap();
    assert_eq!(serde_json::from_str::<TurnEvent>(&text).unwrap(), event);
  }

  #[test]
  fn reads_need_no_approval_but_writes_need_policy() {
    let ctx = TurnContext::default();
    assert!(ctx.authorize_tool("read_memory", &serde_json::json!({})).is_ok());
    assert!(ctx.authorize_tool("write_memory", &serde_json::json!({})).is_err());
  }

  #[test]
  fn a_write_with_policy_still_asks_for_approval() {
    struct AllowAll;
    impl Approver for AllowAll {
      fn approve(&self, request: ApprovalRequest) -> ApprovalDecision {
        assert_eq!(request.action, "write_memory");
        ApprovalDecision::Option("allow".into())
      }
    }
    let ctx = TurnContext::default()
      .with_policy(ToolPolicy { allow_writes: true, allow_control: false })
      .with_approver(Arc::new(AllowAll));
    assert!(ctx.authorize_tool("write_memory", &serde_json::json!({"hex": "90"})).is_ok());
  }

  #[test]
  fn a_write_without_an_approver_is_denied() {
    let ctx = TurnContext::default().with_policy(ToolPolicy { allow_writes: true, allow_control: true });
    assert!(ctx.authorize_tool("write_memory", &serde_json::json!({"hex": "90"})).is_err());
    assert!(ctx.authorize_tool("pause", &serde_json::json!({})).is_err());
  }

  #[test]
  fn a_denied_approval_blocks_the_action() {
    struct DenyAll;
    impl Approver for DenyAll {
      fn approve(&self, request: ApprovalRequest) -> ApprovalDecision {
        request.reply.send(ApprovalDecision::Deny).ok();
        ApprovalDecision::Deny
      }
    }
    let ctx = TurnContext::default()
      .with_policy(ToolPolicy { allow_writes: true, allow_control: false })
      .with_approver(Arc::new(DenyAll));
    assert!(ctx.authorize_tool("write_memory", &serde_json::json!({"hex": "90"})).is_err());
  }
}
