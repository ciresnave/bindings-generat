// src/dashboard/types.rs
// API request/response types for dashboard

use crate::dashboard::{LibraryConfig, PhaseOutput};
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub struct StartGenerationRequest {
    pub library_name: String,
    pub library_version: String,
    pub library_path: String,
    pub output_path: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct StartGenerationResponse {
    pub session_id: String,
    pub message: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct PhaseOutputResponse {
    pub session_id: String,
    pub phase_output: PhaseOutput,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct UserFeedbackRequest {
    pub session_id: String,
    pub phase: String,
    pub feedback: String,
    pub user_name: String,
    pub suggested_improvements: Option<Vec<String>>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct PromptRefinementRequest {
    pub session_id: String,
    pub phase: String,
    pub user_feedback: String,
    pub current_prompt: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct PromptRefinementResponse {
    pub refined_prompt: String,
    pub explanation: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct PromptApprovalRequest {
    pub session_id: String,
    pub phase: String,
    pub approved: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct RegeneratePhaseRequest {
    pub session_id: String,
    pub phase: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ApprovePhaseRequest {
    pub session_id: String,
    pub phase: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SessionStatusResponse {
    pub session_id: String,
    pub library_name: String,
    pub current_phase: String,
    pub completed_phases: Vec<String>,
    pub pending_phases: Vec<String>,
    pub is_complete: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SaveConfigRequest {
    pub session_id: String,
    pub notes: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SaveConfigResponse {
    pub config_file: String,
    pub message: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct LoadConfigRequest {
    pub config_file: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct LoadConfigResponse {
    pub config: LibraryConfig,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ListSessionsResponse {
    pub sessions: Vec<SessionSummary>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SessionSummary {
    pub session_id: String,
    pub library_name: String,
    pub library_version: String,
    pub created: String,
    pub completed: Option<String>,
    pub is_complete: bool,
    pub approval_count: usize,
    pub feedback_count: usize,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ErrorResponse {
    pub error: String,
    pub details: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub version: String,
    pub active_sessions: usize,
}

/// A single goal that must be achieved during a phase
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhaseGoal {
    pub id: String,
    pub description: String,
    pub required: bool,              // Must be completed to mark phase as done
    pub verification_prompt: String, // Prompt to ask LLM to verify goal
}

/// Goals and verification status for a phase
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhaseGoals {
    pub phase: String,
    pub goals: Vec<PhaseGoal>,
    pub verified_goals: Vec<String>, // IDs of goals verified by LLM
    pub failed_goals: Vec<String>,   // IDs of goals that failed verification
}

/// Request to verify phase goals
#[derive(Debug, Serialize, Deserialize)]
pub struct VerifyPhaseGoalsRequest {
    pub session_id: String,
    pub phase: String,
    pub tools_executed: Vec<String>,
    pub tool_results: serde_json::Value,
}

/// Response from LLM verifying goals
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhaseGoalVerification {
    pub phase: String,
    pub verified_goals: Vec<String>,
    pub failed_goals: Vec<String>,
    pub summary: String,
    pub can_proceed: bool, // All required goals met?
    pub recommendations: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_start_generation_request_serialization() {
        let req = StartGenerationRequest {
            library_name: "cuda".to_string(),
            library_version: "9.16.0".to_string(),
            library_path: "/path/to/cuda".to_string(),
            output_path: "/output".to_string(),
        };

        let json = serde_json::to_string(&req).unwrap();
        let deserialized: StartGenerationRequest = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.library_name, "cuda");
        assert_eq!(deserialized.library_version, "9.16.0");
    }

    #[test]
    fn test_error_response() {
        let err = ErrorResponse {
            error: "Generation failed".to_string(),
            details: Some("Compilation error in validation phase".to_string()),
        };

        let json = serde_json::to_string(&err).unwrap();
        assert!(json.contains("Generation failed"));
    }
}
