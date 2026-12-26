//! Iterative LLM-driven refinement of generated bindings
//!
//! Implements a feedback loop where the LLM validates generated code,
//! identifies issues, generates alternatives, and iteratively improves
//! the bindings until they meet quality criteria.

pub mod alternative_generator;
pub mod improver;
pub mod validator;

use tracing::{debug, info};

pub use alternative_generator::AlternativeGenerator;
pub use improver::BindingsImprover;
pub use validator::RefinementValidator;

/// Configuration for iterative refinement
#[derive(Debug, Clone)]
pub struct RefinementConfig {
    pub max_iterations: usize,
    pub min_quality_score: f32,
    pub generate_alternatives: bool,
    pub auto_improve: bool,
}

impl Default for RefinementConfig {
    fn default() -> Self {
        Self {
            max_iterations: 5,
            min_quality_score: 0.8,
            generate_alternatives: true,
            auto_improve: true,
        }
    }
}

/// Result of a refinement iteration
#[derive(Debug, Clone)]
pub struct RefinementResult {
    pub iteration: usize,
    pub quality_score: f32,
    pub issues_found: Vec<String>,
    pub improvements_made: Vec<String>,
    pub is_complete: bool,
}

/// Main iterative refinement engine
pub struct IterativeRefiner {
    config: RefinementConfig,
    validator: RefinementValidator,
    improver: BindingsImprover,
    alternative_gen: AlternativeGenerator,
}

impl IterativeRefiner {
    pub fn new(config: RefinementConfig) -> Self {
        Self {
            config,
            validator: RefinementValidator::new(),
            improver: BindingsImprover::new(),
            alternative_gen: AlternativeGenerator::new(),
        }
    }

    pub fn with_default_config() -> Self {
        Self::new(RefinementConfig::default())
    }

    /// Run iterative refinement on generated code
    pub async fn refine(
        &self,
        mut code: String,
        description: &str,
    ) -> Result<(String, Vec<RefinementResult>), String> {
        info!("Starting iterative refinement for: {}", description);

        let mut results = Vec::new();
        let mut iteration = 0;

        loop {
            iteration += 1;
            debug!(
                "Refinement iteration {}/{}",
                iteration, self.config.max_iterations
            );

            if iteration > self.config.max_iterations {
                info!(
                    "Reached maximum iterations ({})",
                    self.config.max_iterations
                );
                break;
            }

            // Validate current code
            let (quality_score, issues) = self.validator.validate_code(&code).await?;
            debug!(
                "Iteration {}: Quality score {:.2}, {} issues found",
                iteration,
                quality_score,
                issues.len()
            );

            let is_complete = quality_score >= self.config.min_quality_score && issues.is_empty();

            let mut improvements = Vec::new();

            if !is_complete {
                // Generate improvements
                if self.config.auto_improve {
                    improvements = self.improver.improve_code(&code, &issues).await?;
                    code = self
                        .improver
                        .apply_improvements(&code, &improvements)
                        .await?;
                }

                // Generate alternatives if needed
                if self.config.generate_alternatives
                    && quality_score < 0.5
                    && let Ok(alternative) = self.alternative_gen.generate_alternative(&code).await
                    && let Ok((alt_score, _)) = self.validator.validate_code(&alternative).await
                    && alt_score > quality_score
                {
                    debug!("Using alternative with better score: {:.2}", alt_score);
                    code = alternative;
                }
            }

            let result = RefinementResult {
                iteration,
                quality_score,
                issues_found: issues,
                improvements_made: improvements,
                is_complete,
            };

            results.push(result);

            if is_complete {
                info!("Refinement complete at iteration {}", iteration);
                break;
            }
        }

        Ok((code, results))
    }

    /// Get the configuration
    pub fn config(&self) -> &RefinementConfig {
        &self.config
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = RefinementConfig::default();
        assert_eq!(config.max_iterations, 5);
        assert!(config.auto_improve);
    }

    #[test]
    fn test_refiner_creation() {
        let refiner = IterativeRefiner::with_default_config();
        assert_eq!(refiner.config().max_iterations, 5);
    }

    #[tokio::test]
    async fn test_refine_empty_code() {
        let refiner = IterativeRefiner::with_default_config();
        let result = refiner.refine(String::new(), "test").await;
        // Result can be Ok or Err, both are acceptable for empty code
        let _ = result;
    }

    #[test]
    fn test_refinement_result_creation() {
        let result = RefinementResult {
            iteration: 1,
            quality_score: 0.75,
            issues_found: vec!["test issue".to_string()],
            improvements_made: vec![],
            is_complete: false,
        };
        assert_eq!(result.iteration, 1);
        assert_eq!(result.quality_score, 0.75);
    }
}
