use crossbeam::channel::{Sender, bounded};

use crate::event::ApprovalOption;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApprovalDecision {
  Allow,
  Option(String),
  Deny,
  Cancel,
}

#[derive(Debug, Clone)]
pub struct ApprovalRequest {
  pub id: String,
  pub action: String,
  pub description: String,
  pub options: Vec<ApprovalOption>,
  pub reply: Sender<ApprovalDecision>,
}

impl ApprovalRequest {
  pub fn new(id: impl Into<String>, action: impl Into<String>, description: impl Into<String>, options: Vec<ApprovalOption>, reply: Sender<ApprovalDecision>) -> Self {
    Self { id: id.into(), action: action.into(), description: description.into(), options, reply }
  }

  pub fn is_denied(&self, decision: &ApprovalDecision) -> bool {
    match decision {
      ApprovalDecision::Allow => false,
      ApprovalDecision::Deny | ApprovalDecision::Cancel => true,
      ApprovalDecision::Option(id) => {
        let selected = self.options.iter().find(|option| option.id == *id);
        selected.is_none_or(|option| option.is_reject())
      }
    }
  }
}

pub trait Approver: Send + Sync {
  fn approve(&self, request: ApprovalRequest) -> ApprovalDecision;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct NoApprover;

impl Approver for NoApprover {
  fn approve(&self, _request: ApprovalRequest) -> ApprovalDecision {
    ApprovalDecision::Deny
  }
}

#[derive(Debug, Clone)]
pub struct ApprovalChannel {
  tx: Sender<ApprovalRequest>,
}

impl ApprovalChannel {
  pub fn new(tx: Sender<ApprovalRequest>) -> Self {
    Self { tx }
  }
}

impl Approver for ApprovalChannel {
  fn approve(&self, request: ApprovalRequest) -> ApprovalDecision {
    let (tx, rx) = bounded(1);
    let request = ApprovalRequest { reply: tx, ..request };
    if self.tx.send(request).is_err() {
      return ApprovalDecision::Deny;
    }
    rx.recv().unwrap_or(ApprovalDecision::Deny)
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crossbeam::channel::unbounded;

  fn options() -> Vec<ApprovalOption> {
    vec![
      ApprovalOption::new("allow", "Allow", "allow_once"),
      ApprovalOption::new("reject", "Reject", "reject_once"),
    ]
  }

  #[test]
  fn a_reject_option_is_a_denial() {
    let (tx, _) = unbounded();
    let request = ApprovalRequest::new("1", "write_memory", "Write 4 bytes", options(), tx);
    assert!(request.is_denied(&ApprovalDecision::Option("reject".into())));
    assert!(!request.is_denied(&ApprovalDecision::Option("allow".into())));
    assert!(!request.is_denied(&ApprovalDecision::Allow));
  }

  #[test]
  fn an_approval_channel_waits_for_the_reply() {
    let (tx, rx) = unbounded();
    let channel = ApprovalChannel::new(tx);
    let handle = std::thread::spawn(move || {
      let request = rx.recv().unwrap();
      assert_eq!(request.action, "write_memory");
      request.reply.send(ApprovalDecision::Option("allow".into())).unwrap();
    });
    let (reply_tx, _) = unbounded();
    let request = ApprovalRequest::new("1", "write_memory", "Write 4 bytes", options(), reply_tx);
    assert_eq!(channel.approve(request), ApprovalDecision::Option("allow".into()));
    handle.join().unwrap();
  }
}
