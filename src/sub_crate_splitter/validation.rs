//! LLM validation of proposed sub-crate organizations
//!
//! Uses the LLM orchestrator to validate and refine sub-crate proposals
//! based on semantic understanding and best practices.

use crate::orchestration::McpOrchestrator;
use tracing::{debug, info};

use super::SubcrateProposal;

pub struct LlmValidator {
    orchestrator: Option<McpOrchestrator>,
}

impl LlmValidator {
    pub fn new() -> Self {
        Self {
            orchestrator: None, // Will be initialized when needed
        }
    }

    pub fn with_orchestrator(orchestrator: McpOrchestrator) -> Self {
        Self {
            orchestrator: Some(orchestrator),
        }
    }

    /// Validate proposed sub-crates with LLM
    pub async fn validate_proposals(
        &self,
        mut proposals: Vec<SubcrateProposal>,
    ) -> Result<Vec<SubcrateProposal>, String> {
        // If no orchestrator, return proposals as-is
        if self.orchestrator.is_none() {
            debug!("No LLM orchestrator available, returning proposals unchanged");
            return Ok(proposals);
        }

        info!("Validating {} sub-crate proposals with LLM", proposals.len());

        // Sort by score descending
        proposals.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));

        // In production, would call LLM to validate and improve proposals
        // For now, just enhance descriptions
        for proposal in &mut proposals {
            proposal.description = format!(
                "{} - Modules: {}. Score: {:.2}",
                proposal.description,
                proposal.modules.join(", "),
                proposal.score
            );
        }

        info!("Validation complete: {} proposals", proposals.len());
        Ok(proposals)
    }

    /// Ask LLM to validate a single proposal
    pub async fn validate_single(&self, proposal: &SubcrateProposal) -> Result<bool, String> {
        // Mock implementation - in production would call LLM
        debug!("Validating proposal: {}", proposal.name);

        // Check basic heuristics
        if proposal.modules.is_empty() {
            return Ok(false);
        }

        if proposal.score < 0.3 {
            return Ok(false);
        }

        Ok(true)
    }

    /// Request LLM to suggest improvements to a proposal
    pub async fn suggest_improvements(&self, proposal: &SubcrateProposal) -> Result<Vec<String>, String> {
        debug!("Requesting improvements for: {}", proposal.name);

        let suggestions = vec![
            format!("Consider adding utility/types module to {}", proposal.name),
            format!("Review external dependencies for {}: {}", proposal.name, proposal.dependencies.len()),
            format!(
                "Evaluate module coupling for {}: {} internal modules",
                proposal.name,
                proposal.modules.len()
            ),
        ];

        Ok(suggestions)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validator_creation() {
        let validator = LlmValidator::new();
        assert!(validator.orchestrator.is_none());
    }

    #[tokio::test]
    async fn test_validate_empty_proposals() {
        let validator = LlmValidator::new();
        let proposals = vec![];
        let result = validator.validate_proposals(proposals).await;
        assert!(result.is_ok());
        assert_eq!(result.unwrap().len(), 0);
    }

    #[tokio::test]
    async fn test_validate_single() {
        let validator = LlmValidator::new();
        let proposal = SubcrateProposal {
            name: "test".to_string(),
            modules: vec!["a".to_string(), "b".to_string()],
            dependencies: Default::default(),
            score: 0.75,
            description: "Test proposal".to_string(),
        };
        let result = validator.validate_single(&proposal).await;
        assert!(result.is_ok());
        assert!(result.unwrap());
    }

    #[tokio::test]
    async fn test_suggest_improvements() {
        let validator = LlmValidator::new();
        let proposal = SubcrateProposal {
            name: "test".to_string(),
            modules: vec!["a".to_string()],
            dependencies: Default::default(),
            score: 0.5,
            description: "Test".to_string(),
        };
        let result = validator.suggest_improvements(&proposal).await;
        assert!(result.is_ok());
        assert!(!result.unwrap().is_empty());
    }
}
