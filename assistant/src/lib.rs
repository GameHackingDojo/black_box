//! A small OpenAI-compatible chat client with tool calling.
//!
//! The crate knows nothing about Muramasa: it speaks the chat-completions wire
//! format, keeps a conversation, and runs the tool loop, leaving every tool's
//! meaning to the host through an executor callback.  That split is what lets
//! the same client back the assistant, scripted tests, and any other front end
//! without a second copy of the protocol.

pub mod approval;
pub mod catalog;
pub mod client;
pub mod context;
pub mod dispatch;
pub mod event;
pub mod message;
pub mod mode;
pub mod runner;

pub use approval::{ApprovalChannel, ApprovalDecision, ApprovalRequest, Approver, NoApprover};
pub use catalog::{Catalog, Model, Provider};
pub use client::{Client, Config, Error, HttpTransport, Reply, ReplyMessage, Transport};
pub use context::{Rules, system_prompt};
pub use dispatch::{CallCtx, Dispatcher, ToolError, ToolProvider};
pub use event::{ApprovalOption, ToolCategory, ToolOutcome, ToolPolicy, TurnContext, TurnEvent};
pub use message::{FunctionCall, Message, ToolCall, ToolSpec};
pub use mode::Mode;
pub use runner::{Conversation, Turn, TurnOutcome, run_turn};
