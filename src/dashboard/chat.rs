// src/dashboard/chat.rs
// Chat interface for human-LLM collaboration

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};

/// A message in the chat conversation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub id: String,
    pub role: ChatRole,
    pub content: String,
    pub timestamp: DateTime<Utc>,
    pub iteration: usize,
    /// Tool suggestions extracted from LLM message
    pub suggested_tools: Vec<ToolSuggestion>,
    /// If this message is a tool result
    pub tool_result: Option<ToolResult>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

impl ChatRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            ChatRole::System => "system",
            ChatRole::User => "user",
            ChatRole::Assistant => "assistant",
            ChatRole::Tool => "tool",
        }
    }

    pub fn emoji(&self) -> &'static str {
        match self {
            ChatRole::System => "⚙️",
            ChatRole::User => "👤",
            ChatRole::Assistant => "🤖",
            ChatRole::Tool => "🔧",
        }
    }
}

/// A tool that the LLM suggests to use
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSuggestion {
    pub tool_name: String,
    pub description: String,
    pub confidence: f32,
    /// Smart defaults extracted from context
    pub suggested_parameters: serde_json::Value,
}

/// Result of executing a tool
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolResult {
    pub tool_name: String,
    pub success: bool,
    pub output: String,
    pub formatted_result: String,
    pub duration_ms: u64,
    pub error: Option<String>,
}

/// User action in response to LLM message
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum UserAction {
    /// Send a text message to the LLM
    Message(String),
    /// Approve and execute a suggested tool
    ApproveTool {
        tool_name: String,
        /// User can override parameters
        parameters: Option<serde_json::Value>,
    },
    /// Skip to next phase
    SkipPhase,
    /// Pause the workflow
    Pause,
    /// Resume the workflow
    Resume,
    /// End the conversation
    Complete,
}

/// State of the conversation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationState {
    pub session_id: String,
    pub messages: Vec<ChatMessage>,
    pub current_phase: crate::dashboard::GenerationPhase,
    pub is_paused: bool,
    pub is_complete: bool,
    pub awaiting_user_input: bool,
    /// The last message ID that requires a response
    pub pending_response_to: Option<String>,
}

impl ConversationState {
    pub fn new(session_id: String, phase: crate::dashboard::GenerationPhase) -> Self {
        Self {
            session_id,
            messages: Vec::new(),
            current_phase: phase,
            is_paused: false,
            is_complete: false,
            awaiting_user_input: false,
            pending_response_to: None,
        }
    }

    pub fn add_message(&mut self, message: ChatMessage) {
        self.messages.push(message);
    }

    pub fn get_conversation_history(&self) -> Vec<serde_json::Value> {
        self.messages
            .iter()
            .map(|msg| {
                serde_json::json!({
                    "role": msg.role.as_str(),
                    "content": msg.content,
                })
            })
            .collect()
    }

    pub fn last_assistant_message(&self) -> Option<&ChatMessage> {
        self.messages
            .iter()
            .rev()
            .find(|msg| matches!(msg.role, ChatRole::Assistant))
    }
}

/// Manager for the chat conversation
pub struct ChatManager {
    state: Arc<Mutex<ConversationState>>,
    user_action_receiver: Arc<Mutex<Option<tokio::sync::mpsc::UnboundedReceiver<UserAction>>>>,
    user_action_sender: tokio::sync::mpsc::UnboundedSender<UserAction>,
}

impl ChatManager {
    pub fn new(session_id: String, phase: crate::dashboard::GenerationPhase) -> Self {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        Self {
            state: Arc::new(Mutex::new(ConversationState::new(session_id, phase))),
            user_action_receiver: Arc::new(Mutex::new(Some(rx))),
            user_action_sender: tx,
        }
    }

    pub fn get_state(&self) -> ConversationState {
        self.state.lock().unwrap().clone()
    }

    pub fn add_message(&self, message: ChatMessage) {
        let mut state = self.state.lock().unwrap();
        state.add_message(message);
    }

    pub fn set_awaiting_input(&self, awaiting: bool) {
        let mut state = self.state.lock().unwrap();
        state.awaiting_user_input = awaiting;
    }

    pub fn get_sender(&self) -> tokio::sync::mpsc::UnboundedSender<UserAction> {
        self.user_action_sender.clone()
    }

    /// Wait for user action (blocking)
    pub async fn wait_for_user_action(&self) -> Option<UserAction> {
        // Take receiver once
        let receiver = {
            let mut guard = self.user_action_receiver.lock().unwrap();
            guard.take()
        };

        if let Some(mut rx) = receiver {
            let action = rx.recv().await;
            // Put receiver back
            let mut guard = self.user_action_receiver.lock().unwrap();
            *guard = Some(rx);
            action
        } else {
            None
        }
    }

    pub fn set_phase(&self, phase: crate::dashboard::GenerationPhase) {
        let mut state = self.state.lock().unwrap();
        state.current_phase = phase;
    }

    pub fn set_complete(&self) {
        let mut state = self.state.lock().unwrap();
        state.is_complete = true;
        state.awaiting_user_input = false;
    }

    pub fn set_paused(&self, paused: bool) {
        let mut state = self.state.lock().unwrap();
        state.is_paused = paused;
    }
}
