// src/dashboard/mod.rs
// Dashboard module - Phase 7: Interactive generation and refinement interface

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub mod api;
pub mod chat;
pub mod configuration_persistence;
pub mod event_manager;
pub mod integration_tests;
pub mod orchestrator_integration;
pub mod phase_goals;
pub mod phase_output_converters;
pub mod phase_verification;
pub mod phase_verification_flow;
pub mod prompt_refinement;
pub mod routes;
pub mod server;
pub mod state;
pub mod types;
pub mod ui;
pub mod websocket;

pub use api::DashboardServer;
pub use chat::{
    ChatManager, ChatMessage, ChatRole, ConversationState, ToolResult, ToolSuggestion, UserAction,
};
pub use configuration_persistence::{ConfigurationManager, LibraryConfigFile, PromptHistoryEntry};
pub use event_manager::{DashboardEventManager, PhaseEventBroadcaster, SessionSubscriber};
pub use orchestrator_integration::{
    DashboardBroadcaster, DashboardCallback, DashboardOrchestrator,
};
pub use phase_goals::{
    can_complete_phase, get_pending_goals, get_phase_completion_summary, get_phase_goals,
};
pub use phase_output_converters::{
    ExportFormatter, PhaseOutputConverter, PhaseOutputCsvConverter, PhaseOutputJsonConverter,
    PhaseOutputYamlConverter, PromptHistoryConverter, SessionSummaryConverter,
};
pub use phase_verification::verify_phase_goals;
pub use phase_verification_flow::{
    PhaseVerificationResult, can_mark_phase_complete, get_verification_summary,
    verify_and_refine_phase,
};
pub use prompt_refinement::{
    ApprovalDecision, ApprovalRecord, PromptComparator, PromptComparison, PromptRefiner,
    PromptSuggestion, RegenerationManager, RegenerationRecord,
};
pub use routes::RouteHandlers;
pub use server::{HttpServer, ServerConfig};
pub use state::DashboardState;
pub use types::*;
pub use ui::UiConfig;
pub use websocket::DashboardMessage;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GenerationPhase {
    Discovery,
    GenerationSys,
    ValidationSys,
    GenerationSafe,
    ValidationSafe,
}

impl GenerationPhase {
    pub fn as_str(&self) -> &'static str {
        match self {
            GenerationPhase::Discovery => "Discovery",
            GenerationPhase::GenerationSys => "Generation-Sys",
            GenerationPhase::ValidationSys => "Validation-Sys",
            GenerationPhase::GenerationSafe => "Generation-Safe",
            GenerationPhase::ValidationSafe => "Validation-Safe",
        }
    }

    pub fn all_phases() -> Vec<GenerationPhase> {
        vec![
            GenerationPhase::Discovery,
            GenerationPhase::GenerationSys,
            GenerationPhase::ValidationSys,
            GenerationPhase::GenerationSafe,
            GenerationPhase::ValidationSafe,
        ]
    }

    pub fn order(&self) -> usize {
        match self {
            GenerationPhase::Discovery => 0,
            GenerationPhase::GenerationSys => 1,
            GenerationPhase::ValidationSys => 2,
            GenerationPhase::GenerationSafe => 3,
            GenerationPhase::ValidationSafe => 4,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhaseOutput {
    pub phase: GenerationPhase,
    pub timestamp: DateTime<Utc>,
    pub status: ExecutionStatus,
    pub output: String,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub metrics: HashMap<String, serde_json::Value>,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecutionStatus {
    Pending,
    Running,
    Success,
    Failed,
    Warning,
    Approved,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhasePrompt {
    pub phase: GenerationPhase,
    pub prompt: String,
    pub timestamp: DateTime<Utc>,
    pub version: u32,
    pub approved: bool,
    pub feedback: Vec<PromptFeedback>,
    pub effectiveness_score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptFeedback {
    pub content: String,
    pub timestamp: DateTime<Utc>,
    pub user_name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LibraryConfig {
    pub library_name: String,
    pub library_version: String,
    pub library_path: String,
    pub output_path: String,
    pub prompts: HashMap<String, PhasePrompt>,
    pub approved: bool,
    pub created: DateTime<Utc>,
    pub last_used: DateTime<Utc>,
    pub success_count: u32,
    pub generation_count: u32,
    pub notes: String,
}

impl LibraryConfig {
    pub fn new(
        library_name: String,
        library_version: String,
        library_path: String,
        output_path: String,
    ) -> Self {
        let now = Utc::now();
        LibraryConfig {
            library_name,
            library_version,
            library_path,
            output_path,
            prompts: HashMap::new(),
            approved: false,
            created: now,
            last_used: now,
            success_count: 0,
            generation_count: 0,
            notes: String::new(),
        }
    }

    pub fn config_name(&self) -> String {
        format!("{}-{}.toml", self.library_name, self.library_version)
    }

    pub fn success_rate(&self) -> f32 {
        if self.generation_count == 0 {
            0.0
        } else {
            self.success_count as f32 / self.generation_count as f32
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserFeedback {
    pub phase: GenerationPhase,
    pub feedback: String,
    pub timestamp: DateTime<Utc>,
    pub user_name: String,
    pub suggested_improvements: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationSession {
    pub id: String,
    pub library_config: LibraryConfig,
    pub phases: Vec<PhaseOutput>,
    pub created: DateTime<Utc>,
    pub completed: Option<DateTime<Utc>>,
    pub current_phase: GenerationPhase,
    pub user_feedback: Vec<UserFeedback>,
    pub approval_status: HashMap<String, bool>,
}

impl GenerationSession {
    pub fn new(id: String, library_config: LibraryConfig) -> Self {
        let now = Utc::now();
        GenerationSession {
            id,
            library_config,
            phases: Vec::new(),
            created: now,
            completed: None,
            current_phase: GenerationPhase::Discovery,
            user_feedback: Vec::new(),
            approval_status: HashMap::new(),
        }
    }

    pub fn add_phase_output(&mut self, output: PhaseOutput) {
        self.phases.push(output.clone());
        self.current_phase = output.phase;

        // Auto-approve if no previous feedback for this phase
        if !self.approval_status.contains_key(output.phase.as_str()) {
            self.approval_status
                .insert(output.phase.as_str().to_string(), false);
        }
    }

    pub fn add_feedback(&mut self, feedback: UserFeedback) {
        self.user_feedback.push(feedback);
    }

    pub fn approve_phase(&mut self, phase: GenerationPhase) {
        self.approval_status
            .insert(phase.as_str().to_string(), true);
    }

    pub fn is_phase_approved(&self, phase: GenerationPhase) -> bool {
        self.approval_status
            .get(phase.as_str())
            .copied()
            .unwrap_or(false)
    }

    pub fn mark_complete(&mut self) {
        self.completed = Some(Utc::now());
    }

    pub fn is_complete(&self) -> bool {
        self.completed.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generation_phase_order() {
        assert_eq!(GenerationPhase::Discovery.order(), 0);
        assert_eq!(GenerationPhase::GenerationSys.order(), 1);
        assert_eq!(GenerationPhase::ValidationSys.order(), 2);
        assert_eq!(GenerationPhase::GenerationSafe.order(), 3);
        assert_eq!(GenerationPhase::ValidationSafe.order(), 4);
    }

    #[test]
    fn test_phase_as_str() {
        assert_eq!(GenerationPhase::Discovery.as_str(), "Discovery");
        assert_eq!(GenerationPhase::GenerationSys.as_str(), "Generation-Sys");
    }

    #[test]
    fn test_library_config_creation() {
        let config = LibraryConfig::new(
            "cuda".to_string(),
            "9.16.0".to_string(),
            "/path/to/cuda".to_string(),
            "/output".to_string(),
        );
        assert_eq!(config.library_name, "cuda");
        assert_eq!(config.library_version, "9.16.0");
        assert_eq!(config.success_rate(), 0.0);
        assert_eq!(config.config_name(), "cuda-9.16.0.toml");
    }

    #[test]
    fn test_library_config_success_rate() {
        let mut config = LibraryConfig::new(
            "openssl".to_string(),
            "3.0.0".to_string(),
            "/path".to_string(),
            "/output".to_string(),
        );
        config.generation_count = 10;
        config.success_count = 7;
        assert_eq!(config.success_rate(), 0.7);
    }

    #[test]
    fn test_generation_session_creation() {
        let config = LibraryConfig::new(
            "sqlite".to_string(),
            "3.40.0".to_string(),
            "/path".to_string(),
            "/output".to_string(),
        );
        let session = GenerationSession::new("session-1".to_string(), config);
        assert_eq!(session.id, "session-1");
        assert_eq!(session.current_phase, GenerationPhase::Discovery);
        assert!(!session.is_complete());
    }

    #[test]
    fn test_generation_session_add_phase_output() {
        let config = LibraryConfig::new(
            "test".to_string(),
            "1.0.0".to_string(),
            "/path".to_string(),
            "/output".to_string(),
        );
        let mut session = GenerationSession::new("session-1".to_string(), config);

        let output = PhaseOutput {
            phase: GenerationPhase::Discovery,
            timestamp: Utc::now(),
            status: ExecutionStatus::Success,
            output: "Found 42 symbols".to_string(),
            errors: vec![],
            warnings: vec![],
            metrics: HashMap::new(),
            duration_ms: 500,
        };

        session.add_phase_output(output);
        assert_eq!(session.phases.len(), 1);
        assert_eq!(session.current_phase, GenerationPhase::Discovery);
    }

    #[test]
    fn test_generation_session_phase_approval() {
        let config = LibraryConfig::new(
            "test".to_string(),
            "1.0.0".to_string(),
            "/path".to_string(),
            "/output".to_string(),
        );
        let mut session = GenerationSession::new("session-1".to_string(), config);

        assert!(!session.is_phase_approved(GenerationPhase::Discovery));
        session.approve_phase(GenerationPhase::Discovery);
        assert!(session.is_phase_approved(GenerationPhase::Discovery));
    }
}
