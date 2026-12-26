//! Learning system for continuous improvement of bindings
//!
//! Extracts patterns from successful bindings, tracks quality metrics,
//! and provides feedback loops for improving future generations.

pub mod feedback_loop;
pub mod metrics;
pub mod pattern_extractor;

use std::collections::HashMap;
use tracing::{debug, info};

pub use feedback_loop::FeedbackLoop;
pub use metrics::{BindingMetrics, MetricsTracker};
pub use pattern_extractor::PatternExtractor;

/// Generation context for tracking scores and enabling feedback loops
#[derive(Debug, Clone)]
pub struct GenerationContext {
    /// Session/generation ID
    pub session_id: String,
    /// Current iteration number
    pub iteration: u32,
    /// Score from current iteration
    pub current_score: f32,
    /// Score from previous iteration (if any)
    pub previous_score: Option<f32>,
    /// Delta (improvement/regression)
    pub score_delta: Option<f32>,
    /// LLM output for this iteration
    pub llm_output: String,
    /// Events that triggered re-iteration
    pub trigger_events: Vec<String>,
    /// Quality metrics
    pub metrics: BindingMetrics,
}

impl GenerationContext {
    /// Create a new generation context
    pub fn new(session_id: String) -> Self {
        Self {
            session_id,
            iteration: 0,
            current_score: 0.0,
            previous_score: None,
            score_delta: None,
            llm_output: String::new(),
            trigger_events: vec![],
            metrics: BindingMetrics::default(),
        }
    }

    /// Update score and calculate delta
    pub fn update_score(&mut self, new_score: f32) {
        self.previous_score = Some(self.current_score);
        self.current_score = new_score;
        self.score_delta = Some(new_score - self.previous_score.unwrap_or(0.0));
    }

    /// Add a trigger event that caused re-iteration
    pub fn add_trigger_event(&mut self, event: String) {
        self.trigger_events.push(event);
    }

    /// Get formatted context for LLM prompt
    pub fn to_llm_context(&self) -> String {
        let mut context = format!("Generation Context - Iteration {}:\n", self.iteration);

        if let Some(prev) = self.previous_score {
            context.push_str(&format!("Previous Score: {:.2}\n", prev));
        }

        context.push_str(&format!("Current Score: {:.2}\n", self.current_score));

        if let Some(delta) = self.score_delta {
            let direction = if delta > 0.0 {
                "↑ improvement"
            } else {
                "↓ regression"
            };
            context.push_str(&format!("Delta: {:.2} {}\n", delta.abs(), direction));
        }

        if !self.trigger_events.is_empty() {
            context.push_str("Recent Events:\n");
            for event in &self.trigger_events {
                context.push_str(&format!("  - {}\n", event));
            }
        }

        context
    }
}

/// A learned pattern from successful bindings
#[derive(Debug, Clone)]
pub struct LearnedPattern {
    pub name: String,
    pub pattern_type: PatternType,
    pub confidence: f32,
    pub frequency: usize,
    pub examples: Vec<String>,
    pub effectiveness_score: f32,
}

/// Types of patterns that can be learned
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PatternType {
    SafeWrapper,
    ErrorHandling,
    RaiiPair,
    ModuleOrganization,
    Documentation,
    Testing,
    NamingConvention,
    DesignPattern,
}

/// Learning configuration
#[derive(Debug, Clone)]
pub struct LearningConfig {
    pub min_pattern_frequency: usize,
    pub min_confidence_threshold: f32,
    pub max_patterns_to_store: usize,
    pub enable_feedback: bool,
    pub feedback_weight: f32,
}

impl Default for LearningConfig {
    fn default() -> Self {
        Self {
            min_pattern_frequency: 3,
            min_confidence_threshold: 0.6,
            max_patterns_to_store: 1000,
            enable_feedback: true,
            feedback_weight: 0.1,
        }
    }
}

/// Main learning system for extracting and applying patterns
pub struct LearningSystem {
    config: LearningConfig,
    patterns: HashMap<String, LearnedPattern>,
    extractor: PatternExtractor,
    feedback: FeedbackLoop,
}

impl LearningSystem {
    pub fn new(config: LearningConfig) -> Self {
        Self {
            config,
            patterns: HashMap::new(),
            extractor: PatternExtractor::new(),
            feedback: FeedbackLoop::new(),
        }
    }

    pub fn with_default_config() -> Self {
        Self::new(LearningConfig::default())
    }

    /// Learn from a successful binding generation
    pub async fn learn_from_success(
        &mut self,
        code: &str,
        quality_score: f32,
        library_name: &str,
    ) -> Result<Vec<LearnedPattern>, String> {
        info!(
            "Learning from successful binding: {} (quality: {:.2})",
            library_name, quality_score
        );

        // Extract patterns
        let patterns = self.extractor.extract_patterns(code).await?;
        debug!(
            "Extracted {} patterns from {}",
            patterns.len(),
            library_name
        );

        // Store patterns with quality feedback
        let mut learned = Vec::new();
        for pattern in patterns {
            if pattern.confidence >= self.config.min_confidence_threshold {
                // Update feedback with quality score
                let updated = self.feedback.apply_feedback(pattern, quality_score).await?;
                self.patterns.insert(updated.name.clone(), updated.clone());
                learned.push(updated);
            }
        }

        // Maintain max pattern limit
        if self.patterns.len() > self.config.max_patterns_to_store {
            self.prune_patterns();
        }

        info!("Stored {} patterns from {}", learned.len(), library_name);
        Ok(learned)
    }

    /// Learn from unsuccessful attempts with error feedback
    pub async fn learn_from_failure(
        &mut self,
        code: &str,
        error: &str,
        library_name: &str,
    ) -> Result<Vec<String>, String> {
        info!("Learning from failed binding attempt: {}", library_name);

        // Analyze what went wrong
        let issues = self.extractor.identify_anti_patterns(code, error).await?;
        debug!("Identified {} issues in {}", issues.len(), library_name);

        // Reduce confidence of problematic patterns
        for issue in &issues {
            if let Some(pattern) = self.patterns.values_mut().find(|p| p.name == *issue) {
                pattern.confidence *= 0.9; // Reduce confidence
                pattern.effectiveness_score *= 0.8;
            }
        }

        Ok(issues)
    }

    /// Get recommended patterns for a new library
    pub async fn get_recommendations(
        &self,
        library_type: &str,
        previous_score: Option<f32>,
    ) -> Result<Vec<LearnedPattern>, String> {
        let mut recommendations: Vec<_> = self
            .patterns
            .values()
            .filter(|p| {
                // Filter by confidence and frequency
                p.confidence >= self.config.min_confidence_threshold
                    && p.frequency >= self.config.min_pattern_frequency
            })
            .cloned()
            .collect();

        // If we have a previous score, boost patterns that improved it
        if let Some(_prev_score) = previous_score {
            // Increase confidence of patterns that led to improvements
            for pattern in &mut recommendations {
                pattern.confidence = (pattern.confidence * 1.1).min(1.0);
            }
        }

        // Sort by effectiveness
        recommendations.sort_by(|a, b| {
            b.effectiveness_score
                .partial_cmp(&a.effectiveness_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        debug!(
            "Generated {} recommendations for library type: {} (previous_score: {:?})",
            recommendations.len(),
            library_type,
            previous_score
        );

        Ok(recommendations)
    }

    /// Get statistics about learned patterns
    pub async fn get_statistics(&self) -> Result<LearningStatistics, String> {
        let total_patterns = self.patterns.len();
        let pattern_types: HashMap<PatternType, usize> =
            self.patterns.values().fold(HashMap::new(), |mut acc, p| {
                *acc.entry(p.pattern_type.clone()).or_insert(0) += 1;
                acc
            });

        let avg_confidence = if total_patterns > 0 {
            self.patterns.values().map(|p| p.confidence).sum::<f32>() / total_patterns as f32
        } else {
            0.0
        };

        let avg_effectiveness = if total_patterns > 0 {
            self.patterns
                .values()
                .map(|p| p.effectiveness_score)
                .sum::<f32>()
                / total_patterns as f32
        } else {
            0.0
        };

        Ok(LearningStatistics {
            total_patterns,
            pattern_types,
            avg_confidence,
            avg_effectiveness,
        })
    }

    /// Prune low-confidence patterns when storage limit is reached
    fn prune_patterns(&mut self) {
        // Remove lowest confidence patterns
        while self.patterns.len() > self.config.max_patterns_to_store {
            let min_key = self
                .patterns
                .iter()
                .min_by(|a, b| {
                    a.1.confidence
                        .partial_cmp(&b.1.confidence)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(k, _)| k.clone());

            if let Some(key) = min_key {
                self.patterns.remove(&key);
            } else {
                break;
            }
        }

        debug!(
            "Pruned patterns, now storing {} patterns",
            self.patterns.len()
        );
    }

    /// Get the configuration
    pub fn config(&self) -> &LearningConfig {
        &self.config
    }

    /// Get total number of stored patterns
    pub fn pattern_count(&self) -> usize {
        self.patterns.len()
    }
}

/// Statistics about the learning system
#[derive(Debug, Clone)]
pub struct LearningStatistics {
    pub total_patterns: usize,
    pub pattern_types: HashMap<PatternType, usize>,
    pub avg_confidence: f32,
    pub avg_effectiveness: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = LearningConfig::default();
        assert_eq!(config.min_pattern_frequency, 3);
        assert!(config.enable_feedback);
    }

    #[test]
    fn test_learning_system_creation() {
        let system = LearningSystem::with_default_config();
        assert_eq!(system.pattern_count(), 0);
    }

    #[tokio::test]
    async fn test_learn_from_success() {
        let mut system = LearningSystem::with_default_config();
        let code = "fn safe_wrapper() -> Result<(), String> { Ok(()) }";
        let result = system.learn_from_success(code, 0.85, "test-lib").await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn test_learn_from_failure() {
        let mut system = LearningSystem::with_default_config();
        let code = "unsafe { panic!(); }";
        let result = system
            .learn_from_failure(code, "compilation error", "test-lib")
            .await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn test_get_statistics() {
        let system = LearningSystem::with_default_config();
        let stats = system.get_statistics().await;
        assert!(stats.is_ok());
        let stats = stats.unwrap();
        assert_eq!(stats.total_patterns, 0);
    }

    #[test]
    fn test_pattern_type_equality() {
        assert_eq!(PatternType::SafeWrapper, PatternType::SafeWrapper);
        assert_ne!(PatternType::SafeWrapper, PatternType::ErrorHandling);
    }
}
