// src/dashboard/websocket.rs
// WebSocket support for real-time dashboard updates

use crate::dashboard::{GenerationPhase, PhaseOutput};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// WebSocket message types for dashboard communication
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum DashboardMessage {
    /// Session started
    #[serde(rename = "session_started")]
    SessionStarted {
        session_id: String,
        library_name: String,
        library_version: String,
        timestamp: DateTime<Utc>,
    },

    /// Phase started
    #[serde(rename = "phase_started")]
    PhaseStarted {
        session_id: String,
        phase: String,
        timestamp: DateTime<Utc>,
    },

    /// Phase output received
    #[serde(rename = "phase_output")]
    PhaseOutput {
        session_id: String,
        phase: String,
        status: String,
        output: String,
        metrics: serde_json::Value,
        timestamp: DateTime<Utc>,
    },

    /// Phase completed with errors/warnings
    #[serde(rename = "phase_error")]
    PhaseError {
        session_id: String,
        phase: String,
        errors: Vec<String>,
        warnings: Vec<String>,
        timestamp: DateTime<Utc>,
    },

    /// User feedback received
    #[serde(rename = "feedback_received")]
    FeedbackReceived {
        session_id: String,
        phase: String,
        feedback: String,
        timestamp: DateTime<Utc>,
    },

    /// LLM suggestion for prompt refinement
    #[serde(rename = "llm_suggestion")]
    LlmSuggestion {
        session_id: String,
        phase: String,
        suggested_prompt: String,
        explanation: String,
        timestamp: DateTime<Utc>,
    },

    /// Phase approved
    #[serde(rename = "phase_approved")]
    PhaseApproved {
        session_id: String,
        phase: String,
        timestamp: DateTime<Utc>,
    },

    /// Phase rejected - requesting changes
    #[serde(rename = "phase_rejected")]
    PhaseRejected {
        session_id: String,
        phase: String,
        reason: String,
        timestamp: DateTime<Utc>,
    },

    /// Session completed
    #[serde(rename = "session_completed")]
    SessionCompleted {
        session_id: String,
        status: String,
        timestamp: DateTime<Utc>,
    },

    /// Progress update
    #[serde(rename = "progress")]
    Progress {
        session_id: String,
        current_phase: String,
        completed_phases: Vec<String>,
        pending_phases: Vec<String>,
        progress_percent: u32,
        timestamp: DateTime<Utc>,
    },

    /// Health check / ping
    #[serde(rename = "ping")]
    Ping { timestamp: DateTime<Utc> },

    /// Health check response / pong
    #[serde(rename = "pong")]
    Pong { timestamp: DateTime<Utc> },

    /// Validation completed with results
    #[serde(rename = "validation_complete")]
    ValidationComplete {
        session_id: String,
        validation_type: String,
        success: bool,
        findings: Vec<String>,
        suggestions: Vec<String>,
        timestamp: DateTime<Utc>,
    },

    /// Quality score calculated
    #[serde(rename = "score_calculated")]
    ScoreCalculated {
        session_id: String,
        iteration: u32,
        current_score: f32,
        previous_score: Option<f32>,
        delta: f32,
        metrics: serde_json::Value,
        timestamp: DateTime<Utc>,
    },

    /// LLM re-iteration triggered by new information
    #[serde(rename = "llm_re_iteration")]
    LlmReIteration {
        session_id: String,
        iteration: u32,
        trigger_event: String,
        context: String,
        previous_output: Option<String>,
        timestamp: DateTime<Utc>,
    },

    /// LLM refinement completed
    #[serde(rename = "llm_refinement_complete")]
    LlmRefinementComplete {
        session_id: String,
        iteration: u32,
        output: String,
        reasoning: String,
        changes_made: Vec<String>,
        timestamp: DateTime<Utc>,
    },

    /// Approval decision received
    #[serde(rename = "approval_decision")]
    ApprovalDecision {
        session_id: String,
        suggestion_id: String,
        decision: String,
        comment: Option<String>,
        timestamp: DateTime<Utc>,
    },

    /// Phase resumed by user via dashboard
    #[serde(rename = "phase_resumed")]
    PhaseResumed {
        session_id: String,
        phase: String,
        timestamp: DateTime<Utc>,
    },

    /// Chat message in conversational mode
    #[serde(rename = "chat_message")]
    ChatMessage {
        message: crate::dashboard::ChatMessage,
    },

    /// Conversation state update
    #[serde(rename = "conversation_state")]
    ConversationState {
        state: crate::dashboard::ConversationState,
    },

    /// Tool execution result
    #[serde(rename = "tool_execution")]
    ToolExecution {
        execution: crate::dashboard::ToolResult,
    },

    /// User action from chat UI
    #[serde(rename = "user_action")]
    UserAction {
        action: crate::dashboard::UserAction,
    },
}

impl DashboardMessage {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    /// Create phase started message
    pub fn phase_started(session_id: String, phase: GenerationPhase) -> Self {
        DashboardMessage::PhaseStarted {
            session_id,
            phase: phase.as_str().to_string(),
            timestamp: Utc::now(),
        }
    }

    /// Create phase output message
    pub fn phase_output(session_id: String, output: &PhaseOutput) -> Self {
        DashboardMessage::PhaseOutput {
            session_id,
            phase: output.phase.as_str().to_string(),
            status: format!("{:?}", output.status),
            output: output.output.clone(),
            metrics: serde_json::to_value(&output.metrics).unwrap_or_default(),
            timestamp: Utc::now(),
        }
    }

    /// Create phase error message
    pub fn phase_error(
        session_id: String,
        phase: GenerationPhase,
        errors: Vec<String>,
        warnings: Vec<String>,
    ) -> Self {
        DashboardMessage::PhaseError {
            session_id,
            phase: phase.as_str().to_string(),
            errors,
            warnings,
            timestamp: Utc::now(),
        }
    }

    /// Create session completed message
    pub fn session_completed(session_id: String, status: String) -> Self {
        DashboardMessage::SessionCompleted {
            session_id,
            status,
            timestamp: Utc::now(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_message_serialization() {
        let msg = DashboardMessage::Ping {
            timestamp: Utc::now(),
        };
        let json = msg.to_json().unwrap();
        assert!(json.contains("ping"));
    }

    #[test]
    fn test_message_deserialization() {
        let json = r#"{"type":"pong","timestamp":"2025-12-26T00:00:00Z"}"#;
        let msg = DashboardMessage::from_json(json);
        assert!(msg.is_ok());
    }

    #[test]
    fn test_phase_started_message() {
        let msg =
            DashboardMessage::phase_started("session-1".to_string(), GenerationPhase::Discovery);
        let json = msg.to_json().unwrap();
        assert!(json.contains("Discovery"));
        assert!(json.contains("session-1"));
    }

    #[test]
    fn test_phase_error_message() {
        let msg = DashboardMessage::phase_error(
            "session-1".to_string(),
            GenerationPhase::GenerationSys,
            vec!["Error 1".to_string()],
            vec!["Warning 1".to_string()],
        );
        let json = msg.to_json().unwrap();
        assert!(json.contains("Error 1"));
        assert!(json.contains("Warning 1"));
    }

    #[test]
    fn test_session_completed_message() {
        let msg =
            DashboardMessage::session_completed("session-1".to_string(), "success".to_string());
        let json = msg.to_json().unwrap();
        assert!(json.contains("success"));
    }
}
