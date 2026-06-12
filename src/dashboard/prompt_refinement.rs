// src/dashboard/prompt_refinement.rs
// Prompt refinement workflow for iterative improvement
//
// This module enables the user feedback → LLM suggestion → approval → regeneration cycle.
// Users can provide feedback on generation results, the LLM generates improved prompts,
// users approve or reject suggestions, and the generation can be re-run with new prompts.

use crate::dashboard::DashboardMessage;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tracing::info;
use uuid::Uuid;

/// Represents a suggested prompt improvement from the LLM
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptSuggestion {
    pub id: String,
    pub phase: String,
    pub original_prompt: String,
    pub suggested_prompt: String,
    pub explanation: String,
    pub confidence_score: f32, // 0.0 to 1.0
    pub created_at: chrono::DateTime<chrono::Utc>,
}

impl PromptSuggestion {
    /// Create a new prompt suggestion
    pub fn new(
        phase: String,
        original_prompt: String,
        suggested_prompt: String,
        explanation: String,
        confidence_score: f32,
    ) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            phase,
            original_prompt,
            suggested_prompt,
            explanation,
            confidence_score: confidence_score.clamp(0.0, 1.0),
            created_at: Utc::now(),
        }
    }

    /// Get a summary of the suggestion
    pub fn summary(&self) -> String {
        format!(
            "Suggestion for {}: {} (confidence: {:.0}%)",
            self.phase,
            self.explanation,
            self.confidence_score * 100.0
        )
    }
}

/// Approval decision for a prompt suggestion
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ApprovalDecision {
    Approved,
    Rejected,
    ReviewRequested,
}

/// Record of user decision on a prompt suggestion
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApprovalRecord {
    pub suggestion_id: String,
    pub decision: ApprovalDecision,
    pub user_comment: Option<String>,
    pub decided_at: chrono::DateTime<chrono::Utc>,
}

impl ApprovalRecord {
    /// Create an approval record
    pub fn new(
        suggestion_id: String,
        decision: ApprovalDecision,
        user_comment: Option<String>,
    ) -> Self {
        Self {
            suggestion_id,
            decision,
            user_comment,
            decided_at: Utc::now(),
        }
    }
}

/// Manages prompt refinement and suggestion workflow
pub struct PromptRefiner {
    session_id: String,
    suggestions: Vec<PromptSuggestion>,
    approvals: Vec<ApprovalRecord>,
    event_tx: Option<mpsc::UnboundedSender<DashboardMessage>>,
}

impl PromptRefiner {
    /// Create a new prompt refiner for a session
    pub fn new(session_id: String) -> Self {
        Self {
            session_id,
            suggestions: Vec::new(),
            approvals: Vec::new(),
            event_tx: None,
        }
    }

    /// Set the event broadcaster
    pub fn with_event_tx(mut self, tx: mpsc::UnboundedSender<DashboardMessage>) -> Self {
        self.event_tx = Some(tx);
        self
    }

    /// Add a prompt suggestion
    pub fn add_suggestion(&mut self, suggestion: PromptSuggestion) {
        info!(
            "Added suggestion for phase {}: {}",
            suggestion.phase, suggestion.id
        );
        // Broadcast the suggestion to the dashboard immediately
        self.broadcast_suggestion(&suggestion);
        self.suggestions.push(suggestion);
    }

    /// Record a decision on a suggestion
    pub fn approve_suggestion(
        &mut self,
        suggestion_id: &str,
        comment: Option<String>,
    ) -> Option<PromptSuggestion> {
        let record = ApprovalRecord::new(
            suggestion_id.to_string(),
            ApprovalDecision::Approved,
            comment,
        );
        self.approvals.push(record);

        let suggestion = self
            .suggestions
            .iter()
            .find(|s| s.id == suggestion_id)
            .cloned();
        if suggestion.is_some() {
            info!("Suggestion {} approved", suggestion_id);
        }
        suggestion
    }

    /// Reject a suggestion
    pub fn reject_suggestion(&mut self, suggestion_id: &str, comment: Option<String>) {
        let record = ApprovalRecord::new(
            suggestion_id.to_string(),
            ApprovalDecision::Rejected,
            comment,
        );
        self.approvals.push(record);
        info!("Suggestion {} rejected", suggestion_id);
    }

    /// Request review of a suggestion (with feedback)
    pub fn request_review(&mut self, suggestion_id: &str, comment: String) {
        let record = ApprovalRecord::new(
            suggestion_id.to_string(),
            ApprovalDecision::ReviewRequested,
            Some(comment),
        );
        self.approvals.push(record);
        info!("Review requested for suggestion {}", suggestion_id);
    }

    /// Get all suggestions
    pub fn get_suggestions(&self) -> &[PromptSuggestion] {
        &self.suggestions
    }

    /// Get all approvals
    pub fn get_approvals(&self) -> &[ApprovalRecord] {
        &self.approvals
    }

    /// Get approved suggestions
    pub fn get_approved_suggestions(&self) -> Vec<PromptSuggestion> {
        let approved_ids: std::collections::HashSet<_> = self
            .approvals
            .iter()
            .filter(|a| a.decision == ApprovalDecision::Approved)
            .map(|a| &a.suggestion_id)
            .collect();

        self.suggestions
            .iter()
            .filter(|s| approved_ids.contains(&s.id))
            .cloned()
            .collect()
    }

    /// Broadcast a suggestion to dashboard
    pub fn broadcast_suggestion(&self, suggestion: &PromptSuggestion) {
        if let Some(ref tx) = self.event_tx {
            let message = DashboardMessage::LlmSuggestion {
                session_id: self.session_id.clone(),
                phase: suggestion.phase.clone(),
                suggested_prompt: suggestion.suggested_prompt.clone(),
                explanation: suggestion.explanation.clone(),
                timestamp: Utc::now(),
            };
            let _ = tx.send(message);
        }
    }
}

/// Compares original and refined prompts
pub struct PromptComparator;

impl PromptComparator {
    /// Create a summary comparing two prompts
    pub fn compare(original: &str, refined: &str) -> PromptComparison {
        let original_len = original.len();
        let refined_len = refined.len();
        let is_shorter = refined_len < original_len;
        let is_longer = refined_len > original_len;
        let length_change = if original_len > 0 {
            ((refined_len as f32 - original_len as f32) / original_len as f32 * 100.0) as i32
        } else {
            0
        };

        PromptComparison {
            original_length: original_len,
            refined_length: refined_len,
            is_shorter,
            is_longer,
            length_change,
            original_words: original.split_whitespace().count(),
            refined_words: refined.split_whitespace().count(),
        }
    }
}

/// Comparison results between two prompts
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptComparison {
    pub original_length: usize,
    pub refined_length: usize,
    pub is_shorter: bool,
    pub is_longer: bool,
    pub length_change: i32, // percentage
    pub original_words: usize,
    pub refined_words: usize,
}

impl PromptComparison {
    /// Get a human-readable summary
    pub fn summary(&self) -> String {
        let direction = if self.is_shorter {
            "shorter"
        } else if self.is_longer {
            "longer"
        } else {
            "same length"
        };

        format!(
            "Refined prompt is {} ({:+}% chars, {} → {} words)",
            direction, self.length_change, self.original_words, self.refined_words
        )
    }
}

/// Manages the regeneration workflow with refined prompts
pub struct RegenerationManager {
    session_id: String,
    original_prompts: std::collections::HashMap<String, String>,
    refined_prompts: std::collections::HashMap<String, String>,
    regeneration_history: Vec<RegenerationRecord>,
}

/// Records a regeneration attempt
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegenerationRecord {
    pub id: String,
    pub phases_refined: Vec<String>,
    pub status: String,
    pub started_at: chrono::DateTime<chrono::Utc>,
    pub completed_at: Option<chrono::DateTime<chrono::Utc>>,
    pub result_summary: Option<String>,
}

impl RegenerationManager {
    /// Create a new regeneration manager
    pub fn new(session_id: String) -> Self {
        Self {
            session_id,
            original_prompts: std::collections::HashMap::new(),
            refined_prompts: std::collections::HashMap::new(),
            regeneration_history: Vec::new(),
        }
    }

    /// Set the original prompt for a phase
    pub fn set_original_prompt(&mut self, phase: String, prompt: String) {
        self.original_prompts.insert(phase, prompt);
    }

    /// Set a refined prompt for a phase
    pub fn set_refined_prompt(&mut self, phase: String, prompt: String) {
        self.refined_prompts.insert(phase, prompt);
    }

    /// Start a regeneration with refined prompts
    pub fn start_regeneration(&mut self, phases_to_refine: Vec<String>) -> String {
        let record = RegenerationRecord {
            id: Uuid::new_v4().to_string(),
            phases_refined: phases_to_refine.clone(),
            status: "In Progress".to_string(),
            started_at: Utc::now(),
            completed_at: None,
            result_summary: None,
        };

        let record_id = record.id.clone();
        self.regeneration_history.push(record);

        info!(
            "Started regeneration {} for session {} with {} phases",
            record_id,
            self.session_id,
            phases_to_refine.len()
        );

        record_id
    }

    /// Complete a regeneration
    pub fn complete_regeneration(&mut self, record_id: &str, result_summary: String) -> bool {
        if let Some(record) = self
            .regeneration_history
            .iter_mut()
            .find(|r| r.id == record_id)
        {
            record.status = "Completed".to_string();
            record.completed_at = Some(Utc::now());
            record.result_summary = Some(result_summary);
            true
        } else {
            false
        }
    }

    /// Get regeneration history
    pub fn get_history(&self) -> &[RegenerationRecord] {
        &self.regeneration_history
    }

    /// Get the prompts to use for regeneration
    pub fn get_regeneration_prompts(&self) -> std::collections::HashMap<String, String> {
        let mut result = self.original_prompts.clone();
        for (phase, prompt) in &self.refined_prompts {
            result.insert(phase.clone(), prompt.clone());
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prompt_suggestion_creation() {
        let suggestion = PromptSuggestion::new(
            "Discovery".to_string(),
            "Find all functions".to_string(),
            "Discover and catalog all public functions".to_string(),
            "More specific search".to_string(),
            0.85,
        );

        assert_eq!(suggestion.phase, "Discovery");
        assert_eq!(suggestion.confidence_score, 0.85);
        assert!(!suggestion.id.is_empty());
    }

    #[test]
    fn test_prompt_suggestion_confidence_clamping() {
        let suggestion = PromptSuggestion::new(
            "Test".to_string(),
            "original".to_string(),
            "refined".to_string(),
            "explanation".to_string(),
            1.5, // Should be clamped to 1.0
        );

        assert_eq!(suggestion.confidence_score, 1.0);
    }

    #[test]
    fn test_approval_record_creation() {
        let record = ApprovalRecord::new(
            "sugg-123".to_string(),
            ApprovalDecision::Approved,
            Some("Looks good".to_string()),
        );

        assert_eq!(record.decision, ApprovalDecision::Approved);
        assert!(record.user_comment.is_some());
    }

    #[test]
    fn test_prompt_refiner_creation() {
        let refiner = PromptRefiner::new("session-1".to_string());
        assert_eq!(refiner.session_id, "session-1");
        assert_eq!(refiner.suggestions.len(), 0);
    }

    #[test]
    fn test_add_suggestion() {
        let mut refiner = PromptRefiner::new("session-1".to_string());
        let suggestion = PromptSuggestion::new(
            "Discovery".to_string(),
            "original".to_string(),
            "refined".to_string(),
            "Better".to_string(),
            0.9,
        );

        refiner.add_suggestion(suggestion.clone());
        assert_eq!(refiner.suggestions.len(), 1);
        assert_eq!(refiner.suggestions[0].id, suggestion.id);
    }

    #[test]
    fn test_approve_suggestion() {
        let mut refiner = PromptRefiner::new("session-1".to_string());
        let suggestion = PromptSuggestion::new(
            "Test".to_string(),
            "orig".to_string(),
            "refined".to_string(),
            "good".to_string(),
            0.8,
        );
        let suggestion_id = suggestion.id.clone();

        refiner.add_suggestion(suggestion);
        let approved = refiner.approve_suggestion(&suggestion_id, None);

        assert!(approved.is_some());
        assert_eq!(refiner.approvals.len(), 1);
    }

    #[test]
    fn test_reject_suggestion() {
        let mut refiner = PromptRefiner::new("session-1".to_string());
        let suggestion = PromptSuggestion::new(
            "Test".to_string(),
            "orig".to_string(),
            "refined".to_string(),
            "bad".to_string(),
            0.3,
        );
        let suggestion_id = suggestion.id.clone();

        refiner.add_suggestion(suggestion);
        refiner.reject_suggestion(&suggestion_id, Some("Not helpful".to_string()));

        assert_eq!(refiner.approvals.len(), 1);
        assert_eq!(refiner.approvals[0].decision, ApprovalDecision::Rejected);
    }

    #[test]
    fn test_get_approved_suggestions() {
        let mut refiner = PromptRefiner::new("session-1".to_string());

        let sugg1 = PromptSuggestion::new(
            "Phase1".to_string(),
            "o1".to_string(),
            "r1".to_string(),
            "exp1".to_string(),
            0.8,
        );
        let sugg2 = PromptSuggestion::new(
            "Phase2".to_string(),
            "o2".to_string(),
            "r2".to_string(),
            "exp2".to_string(),
            0.7,
        );

        let id1 = sugg1.id.clone();
        let id2 = sugg2.id.clone();

        refiner.add_suggestion(sugg1);
        refiner.add_suggestion(sugg2);

        refiner.approve_suggestion(&id1, None);
        refiner.reject_suggestion(&id2, None);

        let approved = refiner.get_approved_suggestions();
        assert_eq!(approved.len(), 1);
        assert_eq!(approved[0].id, id1);
    }

    #[test]
    fn test_prompt_comparison() {
        let original = "Find all functions in library";
        let refined = "Discover and catalog all public functions in the target library";

        let comparison = PromptComparator::compare(original, refined);

        assert!(comparison.is_longer);
        assert!(!comparison.is_shorter);
        assert!(comparison.length_change > 0);
        assert!(comparison.refined_words > comparison.original_words);
    }

    #[test]
    fn test_prompt_comparison_shorter() {
        let original = "This is a very long prompt with lots of words";
        let refined = "Find functions";

        let comparison = PromptComparator::compare(original, refined);

        assert!(comparison.is_shorter);
        assert!(!comparison.is_longer);
        assert!(comparison.length_change < 0);
    }

    #[test]
    fn test_regeneration_manager_creation() {
        let manager = RegenerationManager::new("session-1".to_string());
        assert_eq!(manager.session_id, "session-1");
        assert_eq!(manager.regeneration_history.len(), 0);
    }

    #[test]
    fn test_set_prompts() {
        let mut manager = RegenerationManager::new("session-1".to_string());

        manager.set_original_prompt("Discovery".to_string(), "original".to_string());
        manager.set_refined_prompt("Discovery".to_string(), "refined".to_string());

        assert!(manager.original_prompts.contains_key("Discovery"));
        assert!(manager.refined_prompts.contains_key("Discovery"));
    }

    #[test]
    fn test_start_regeneration() {
        let mut manager = RegenerationManager::new("session-1".to_string());

        let phases = vec!["Discovery".to_string(), "Generation".to_string()];
        let regen_id = manager.start_regeneration(phases);

        assert!(!regen_id.is_empty());
        assert_eq!(manager.regeneration_history.len(), 1);
    }

    #[test]
    fn test_complete_regeneration() {
        let mut manager = RegenerationManager::new("session-1".to_string());

        let phases = vec!["Discovery".to_string()];
        let regen_id = manager.start_regeneration(phases);

        let completed = manager.complete_regeneration(&regen_id, "Success".to_string());

        assert!(completed);
        assert_eq!(manager.regeneration_history[0].status, "Completed");
        assert!(manager.regeneration_history[0].completed_at.is_some());
    }

    #[test]
    fn test_get_regeneration_prompts() {
        let mut manager = RegenerationManager::new("session-1".to_string());

        manager.set_original_prompt("Phase1".to_string(), "orig1".to_string());
        manager.set_original_prompt("Phase2".to_string(), "orig2".to_string());
        manager.set_refined_prompt("Phase1".to_string(), "refined1".to_string());

        let prompts = manager.get_regeneration_prompts();

        assert_eq!(prompts.get("Phase1").unwrap(), "refined1");
        assert_eq!(prompts.get("Phase2").unwrap(), "orig2");
    }
}
