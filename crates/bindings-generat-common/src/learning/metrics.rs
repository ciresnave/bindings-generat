//! Quality metrics tracking and analysis
//!
//! Tracks quality metrics across successful and unsuccessful bindings
//! to understand what works and what doesn't.

use std::collections::HashMap;
use tracing::debug;

/// Metrics for a single binding generation
#[derive(Debug, Clone)]
pub struct BindingMetrics {
    pub library_name: String,
    pub quality_score: f32,
    pub lines_of_code: usize,
    pub test_coverage: f32,
    pub documentation_ratio: f32,
    pub safety_score: f32,
    pub error_handling_score: f32,
    pub compilation_attempts: usize,
    pub refinement_iterations: usize,
    pub success: bool,
}

impl Default for BindingMetrics {
    fn default() -> Self {
        Self {
            library_name: String::new(),
            quality_score: 0.0,
            lines_of_code: 0,
            test_coverage: 0.0,
            documentation_ratio: 0.0,
            safety_score: 0.0,
            error_handling_score: 0.0,
            compilation_attempts: 0,
            refinement_iterations: 0,
            success: false,
        }
    }
}

/// Aggregated quality metrics
#[derive(Debug, Clone)]
pub struct AggregateMetrics {
    pub total_bindings: usize,
    pub success_rate: f32,
    pub avg_quality_score: f32,
    pub avg_compilation_attempts: f32,
    pub avg_refinement_iterations: f32,
    pub avg_test_coverage: f32,
    pub avg_documentation_ratio: f32,
}

pub struct MetricsTracker {
    metrics_history: Vec<BindingMetrics>,
    library_metrics: HashMap<String, Vec<BindingMetrics>>,
}

impl MetricsTracker {
    pub fn new() -> Self {
        Self {
            metrics_history: Vec::new(),
            library_metrics: HashMap::new(),
        }
    }

    /// Record metrics from a binding generation
    pub fn record_metrics(&mut self, metrics: BindingMetrics) -> Result<(), String> {
        debug!(
            "Recording metrics for {}: quality={:.2}, success={}",
            metrics.library_name, metrics.quality_score, metrics.success
        );

        self.library_metrics
            .entry(metrics.library_name.clone())
            .or_default()
            .push(metrics.clone());

        self.metrics_history.push(metrics);
        Ok(())
    }

    /// Get aggregate metrics across all bindings
    pub fn get_aggregate_metrics(&self) -> AggregateMetrics {
        if self.metrics_history.is_empty() {
            return AggregateMetrics {
                total_bindings: 0,
                success_rate: 0.0,
                avg_quality_score: 0.0,
                avg_compilation_attempts: 0.0,
                avg_refinement_iterations: 0.0,
                avg_test_coverage: 0.0,
                avg_documentation_ratio: 0.0,
            };
        }

        let total = self.metrics_history.len();
        let successful = self.metrics_history.iter().filter(|m| m.success).count();
        let success_rate = (successful as f32) / (total as f32);

        let avg_quality = self
            .metrics_history
            .iter()
            .map(|m| m.quality_score)
            .sum::<f32>()
            / total as f32;

        let avg_compilation = self
            .metrics_history
            .iter()
            .map(|m| m.compilation_attempts as f32)
            .sum::<f32>()
            / total as f32;

        let avg_refinement = self
            .metrics_history
            .iter()
            .map(|m| m.refinement_iterations as f32)
            .sum::<f32>()
            / total as f32;

        let avg_coverage = self
            .metrics_history
            .iter()
            .map(|m| m.test_coverage)
            .sum::<f32>()
            / total as f32;

        let avg_docs = self
            .metrics_history
            .iter()
            .map(|m| m.documentation_ratio)
            .sum::<f32>()
            / total as f32;

        AggregateMetrics {
            total_bindings: total,
            success_rate,
            avg_quality_score: avg_quality,
            avg_compilation_attempts: avg_compilation,
            avg_refinement_iterations: avg_refinement,
            avg_test_coverage: avg_coverage,
            avg_documentation_ratio: avg_docs,
        }
    }

    /// Get metrics for a specific library
    pub fn get_library_metrics(&self, library_name: &str) -> Option<Vec<BindingMetrics>> {
        self.library_metrics.get(library_name).cloned()
    }

    /// Get improvement trend for a library
    pub fn get_improvement_trend(&self, library_name: &str) -> Option<f32> {
        let metrics = self.library_metrics.get(library_name)?;
        if metrics.len() < 2 {
            return None;
        }

        let first_score = metrics.first().unwrap().quality_score;
        let last_score = metrics.last().unwrap().quality_score;

        Some(last_score - first_score)
    }

    /// Identify libraries with consistent success
    pub fn get_successful_libraries(&self, min_success_rate: f32) -> Vec<String> {
        let mut results = Vec::new();

        for (library_name, metrics) in &self.library_metrics {
            if !metrics.is_empty() {
                let success_count = metrics.iter().filter(|m| m.success).count();
                let success_rate = (success_count as f32) / (metrics.len() as f32);

                if success_rate >= min_success_rate {
                    results.push(library_name.clone());
                }
            }
        }

        results
    }

    /// Identify patterns in failed libraries
    pub fn analyze_failures(&self) -> HashMap<String, usize> {
        let mut failure_patterns = HashMap::new();

        for metrics in &self.metrics_history {
            if !metrics.success {
                // Categorize failures
                let category = if metrics.quality_score < 0.3 {
                    "very_low_quality"
                } else if metrics.compilation_attempts > 5 {
                    "compilation_issues"
                } else if metrics.safety_score < 0.5 {
                    "safety_issues"
                } else {
                    "other"
                };

                *failure_patterns.entry(category.to_string()).or_insert(0) += 1;
            }
        }

        failure_patterns
    }

    /// Get total number of recorded metrics
    pub fn metric_count(&self) -> usize {
        self.metrics_history.len()
    }
}

impl Default for MetricsTracker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_sample_metric(name: &str, success: bool) -> BindingMetrics {
        BindingMetrics {
            library_name: name.to_string(),
            quality_score: 0.8,
            lines_of_code: 500,
            test_coverage: 0.75,
            documentation_ratio: 0.8,
            safety_score: 0.85,
            error_handling_score: 0.8,
            compilation_attempts: 2,
            refinement_iterations: 1,
            success,
        }
    }

    #[test]
    fn test_metrics_tracker_creation() {
        let tracker = MetricsTracker::new();
        assert_eq!(tracker.metric_count(), 0);
    }

    #[test]
    fn test_record_metrics() {
        let mut tracker = MetricsTracker::new();
        let metric = create_sample_metric("test-lib", true);
        assert!(tracker.record_metrics(metric).is_ok());
        assert_eq!(tracker.metric_count(), 1);
    }

    #[test]
    fn test_get_aggregate_metrics_empty() {
        let tracker = MetricsTracker::new();
        let agg = tracker.get_aggregate_metrics();
        assert_eq!(agg.total_bindings, 0);
    }

    #[test]
    fn test_get_aggregate_metrics_with_data() {
        let mut tracker = MetricsTracker::new();
        tracker
            .record_metrics(create_sample_metric("lib1", true))
            .ok();
        tracker
            .record_metrics(create_sample_metric("lib2", false))
            .ok();

        let agg = tracker.get_aggregate_metrics();
        assert_eq!(agg.total_bindings, 2);
        assert!((agg.success_rate - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_get_library_metrics() {
        let mut tracker = MetricsTracker::new();
        let metric = create_sample_metric("test-lib", true);
        tracker.record_metrics(metric).ok();

        let lib_metrics = tracker.get_library_metrics("test-lib");
        assert!(lib_metrics.is_some());
        assert_eq!(lib_metrics.unwrap().len(), 1);
    }

    #[test]
    fn test_get_successful_libraries() {
        let mut tracker = MetricsTracker::new();
        tracker
            .record_metrics(create_sample_metric("lib1", true))
            .ok();
        tracker
            .record_metrics(create_sample_metric("lib1", true))
            .ok();
        tracker
            .record_metrics(create_sample_metric("lib2", false))
            .ok();

        let successful = tracker.get_successful_libraries(0.5);
        assert!(successful.contains(&"lib1".to_string()));
    }
}
