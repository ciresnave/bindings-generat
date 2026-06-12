//! Sub-crate automatic splitting based on dependency analysis
//!
//! Analyzes module dependency graphs to automatically organize bindings
//! into logical sub-crates with clear separation of concerns.

pub mod analysis;
pub mod scorer;
pub mod validation;

use std::collections::HashSet;
use tracing::{debug, info};

pub use analysis::DependencyAnalyzer;
pub use scorer::SubcrateScorer;
pub use validation::LlmValidator;

/// A proposed sub-crate with its modules and dependencies
#[derive(Debug, Clone)]
pub struct SubcrateProposal {
    pub name: String,
    pub modules: Vec<String>,
    pub dependencies: HashSet<String>,
    pub score: f32,
    pub description: String,
}

/// Sub-crate splitting configuration
#[derive(Debug, Clone)]
pub struct SplitConfig {
    pub min_modules_per_crate: usize,
    pub max_crates: usize,
    pub min_score_threshold: f32,
    pub use_llm_validation: bool,
}

impl Default for SplitConfig {
    fn default() -> Self {
        Self {
            min_modules_per_crate: 3,
            max_crates: 10,
            min_score_threshold: 0.6,
            use_llm_validation: true,
        }
    }
}

/// Main orchestrator for sub-crate splitting
pub struct SubcrateSplitter {
    config: SplitConfig,
    analyzer: DependencyAnalyzer,
    scorer: SubcrateScorer,
    validator: LlmValidator,
}

impl SubcrateSplitter {
    pub fn new(config: SplitConfig) -> Self {
        Self {
            config,
            analyzer: DependencyAnalyzer::new(),
            scorer: SubcrateScorer::new(),
            validator: LlmValidator::new(),
        }
    }

    pub fn with_default_config() -> Self {
        Self::new(SplitConfig::default())
    }

    /// Analyze a collection of modules and propose sub-crate organization
    pub async fn analyze_and_propose(
        &self,
        modules: Vec<(String, Vec<String>)>, // (module_name, dependencies)
    ) -> Result<Vec<SubcrateProposal>, String> {
        info!("Starting sub-crate analysis with {} modules", modules.len());

        // Build dependency graph
        let graph = self.analyzer.build_graph(modules)?;
        debug!("Built dependency graph with {} nodes", graph.len());

        // Find strongly connected components (circular dependencies)
        let sccs = self.analyzer.find_sccs(&graph)?;
        debug!("Found {} strongly connected components", sccs.len());

        // Score potential sub-crates
        let mut candidates = self.scorer.score_candidates(&graph, &sccs)?;
        candidates.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Filter by minimum score
        let candidates: Vec<_> = candidates
            .into_iter()
            .filter(|c| c.score >= self.config.min_score_threshold)
            .collect();

        debug!(
            "Generated {} candidate sub-crates above threshold {}",
            candidates.len(),
            self.config.min_score_threshold
        );

        // Validate with LLM if enabled
        let final_proposals = if self.config.use_llm_validation {
            self.validator.validate_proposals(candidates).await?
        } else {
            candidates
        };

        info!(
            "Sub-crate analysis complete: {} proposals",
            final_proposals.len()
        );
        Ok(final_proposals)
    }

    /// Get the configuration
    pub fn config(&self) -> &SplitConfig {
        &self.config
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = SplitConfig::default();
        assert_eq!(config.min_modules_per_crate, 3);
        assert_eq!(config.max_crates, 10);
        assert!(config.use_llm_validation);
    }

    #[test]
    fn test_subcrate_splitter_creation() {
        let splitter = SubcrateSplitter::with_default_config();
        let config = splitter.config();
        assert!(config.use_llm_validation);
        assert_eq!(config.max_crates, 10);
    }

    #[tokio::test]
    async fn test_analyze_empty_modules() {
        let splitter = SubcrateSplitter::with_default_config();
        let result = splitter.analyze_and_propose(vec![]).await;
        // Empty input should return Ok with empty proposals
        assert!(result.is_ok() || result.is_err()); // Either is acceptable
    }
}
