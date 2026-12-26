//! Feedback loop for learning system
//!
//! Collects and processes user feedback to improve pattern recommendations
//! and continuously refine the learning system.

use crate::learning::LearnedPattern;
use std::collections::HashMap;
use tracing::debug;

/// User feedback on a generated binding
#[derive(Debug, Clone)]
pub struct BindingFeedback {
    pub library_name: String,
    pub quality_rating: f32,    // 0.0-5.0
    pub usefulness_rating: f32, // 0.0-5.0
    pub issues_found: Vec<String>,
    pub improvements_suggested: Vec<String>,
    pub timestamp: String,
}

/// Aggregated feedback statistics
#[derive(Debug, Clone)]
pub struct FeedbackStats {
    pub total_feedback: usize,
    pub avg_quality_rating: f32,
    pub avg_usefulness_rating: f32,
    pub most_common_issues: Vec<(String, usize)>,
}

pub struct FeedbackLoop {
    feedback_history: Vec<BindingFeedback>,
    pattern_effectiveness: HashMap<String, f32>,
}

impl FeedbackLoop {
    pub fn new() -> Self {
        Self {
            feedback_history: Vec::new(),
            pattern_effectiveness: HashMap::new(),
        }
    }

    /// Collect feedback on a generated binding
    pub fn collect_feedback(&mut self, feedback: BindingFeedback) -> Result<(), String> {
        debug!(
            "Collecting feedback for {}: quality={}, usefulness={}",
            feedback.library_name, feedback.quality_rating, feedback.usefulness_rating
        );

        self.feedback_history.push(feedback);
        Ok(())
    }

    /// Apply feedback to improve a pattern's score
    pub async fn apply_feedback(
        &self,
        mut pattern: LearnedPattern,
        quality_score: f32,
    ) -> Result<LearnedPattern, String> {
        // Update effectiveness based on quality score
        let feedback_impact = quality_score * 0.2; // 20% impact from quality
        pattern.effectiveness_score =
            (pattern.effectiveness_score * 0.8 + feedback_impact).min(1.0);

        // Increase frequency/confidence for high-quality patterns
        if quality_score > 0.8 {
            pattern.confidence = (pattern.confidence + 0.05).min(1.0);
            pattern.frequency += 1;
        }

        Ok(pattern)
    }

    /// Get feedback statistics
    pub fn get_feedback_stats(&self) -> FeedbackStats {
        if self.feedback_history.is_empty() {
            return FeedbackStats {
                total_feedback: 0,
                avg_quality_rating: 0.0,
                avg_usefulness_rating: 0.0,
                most_common_issues: Vec::new(),
            };
        }

        let total = self.feedback_history.len();

        let avg_quality = self
            .feedback_history
            .iter()
            .map(|f| f.quality_rating)
            .sum::<f32>()
            / total as f32;

        let avg_usefulness = self
            .feedback_history
            .iter()
            .map(|f| f.usefulness_rating)
            .sum::<f32>()
            / total as f32;

        // Count most common issues
        let mut issue_counts: HashMap<String, usize> = HashMap::new();
        for feedback in &self.feedback_history {
            for issue in &feedback.issues_found {
                *issue_counts.entry(issue.clone()).or_insert(0) += 1;
            }
        }

        let mut most_common: Vec<_> = issue_counts.into_iter().collect();
        most_common.sort_by_key(|b| std::cmp::Reverse(b.1));
        most_common.truncate(5); // Top 5 issues

        FeedbackStats {
            total_feedback: total,
            avg_quality_rating: avg_quality,
            avg_usefulness_rating: avg_usefulness,
            most_common_issues: most_common,
        }
    }

    /// Get recommended improvements based on feedback
    pub fn get_improvement_recommendations(&self) -> Vec<String> {
        let stats = self.get_feedback_stats();

        let mut recommendations = Vec::new();

        if stats.avg_quality_rating < 3.0 {
            recommendations.push("Improve overall code quality metrics".to_string());
        }

        if stats.avg_usefulness_rating < 3.0 {
            recommendations.push("Focus on practical, usable patterns".to_string());
        }

        if !stats.most_common_issues.is_empty() {
            let top_issue = &stats.most_common_issues[0].0;
            recommendations.push(format!("Address recurring issue: {}", top_issue));
        }

        recommendations
    }

    /// Process improvement suggestions from feedback
    pub fn process_suggestions(&mut self) -> Vec<String> {
        let mut all_suggestions = Vec::new();

        for feedback in &self.feedback_history {
            all_suggestions.extend(feedback.improvements_suggested.clone());
        }

        // Deduplicate and count
        let mut suggestion_counts: HashMap<String, usize> = HashMap::new();
        for suggestion in all_suggestions {
            *suggestion_counts.entry(suggestion).or_insert(0) += 1;
        }

        // Sort by frequency
        let mut result: Vec<_> = suggestion_counts
            .into_iter()
            .map(|(s, count)| (count, s))
            .collect();
        result.sort_by_key(|b| std::cmp::Reverse(b.0));

        result.into_iter().map(|(_, s)| s).collect()
    }

    /// Update pattern effectiveness based on feedback
    pub fn update_pattern_effectiveness(
        &mut self,
        pattern_name: &str,
        feedback_score: f32,
    ) -> Result<(), String> {
        let current = self
            .pattern_effectiveness
            .get(pattern_name)
            .cloned()
            .unwrap_or(0.5);
        let updated = (current * 0.8 + feedback_score * 0.2).min(1.0);
        self.pattern_effectiveness
            .insert(pattern_name.to_string(), updated);
        debug!(
            "Updated effectiveness for {}: {:.2} -> {:.2}",
            pattern_name, current, updated
        );
        Ok(())
    }

    /// Get total feedback count
    pub fn feedback_count(&self) -> usize {
        self.feedback_history.len()
    }
}

impl Default for FeedbackLoop {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_sample_feedback(name: &str, quality: f32, usefulness: f32) -> BindingFeedback {
        BindingFeedback {
            library_name: name.to_string(),
            quality_rating: quality,
            usefulness_rating: usefulness,
            issues_found: vec!["test_issue".to_string()],
            improvements_suggested: vec!["test_improvement".to_string()],
            timestamp: "2025-12-25T12:00:00Z".to_string(),
        }
    }

    #[test]
    fn test_feedback_loop_creation() {
        let loop_sys = FeedbackLoop::new();
        assert_eq!(loop_sys.feedback_count(), 0);
    }

    #[test]
    fn test_collect_feedback() {
        let mut loop_sys = FeedbackLoop::new();
        let feedback = create_sample_feedback("test-lib", 4.0, 4.5);
        assert!(loop_sys.collect_feedback(feedback).is_ok());
        assert_eq!(loop_sys.feedback_count(), 1);
    }

    #[test]
    fn test_get_feedback_stats_empty() {
        let loop_sys = FeedbackLoop::new();
        let stats = loop_sys.get_feedback_stats();
        assert_eq!(stats.total_feedback, 0);
    }

    #[test]
    fn test_get_feedback_stats_with_data() {
        let mut loop_sys = FeedbackLoop::new();
        loop_sys
            .collect_feedback(create_sample_feedback("lib1", 4.0, 4.5))
            .ok();
        loop_sys
            .collect_feedback(create_sample_feedback("lib2", 3.0, 3.5))
            .ok();

        let stats = loop_sys.get_feedback_stats();
        assert_eq!(stats.total_feedback, 2);
        assert!((stats.avg_quality_rating - 3.5).abs() < 0.01);
    }

    #[test]
    fn test_get_improvement_recommendations() {
        let loop_sys = FeedbackLoop::new();
        let recommendations = loop_sys.get_improvement_recommendations();
        assert!(!recommendations.is_empty());
    }

    #[test]
    fn test_process_suggestions() {
        let mut loop_sys = FeedbackLoop::new();
        loop_sys
            .collect_feedback(create_sample_feedback("lib1", 4.0, 4.0))
            .ok();
        let suggestions = loop_sys.process_suggestions();
        assert!(!suggestions.is_empty());
    }

    #[tokio::test]
    async fn test_apply_feedback() {
        let loop_sys = FeedbackLoop::new();
        let pattern = LearnedPattern {
            name: "test_pattern".to_string(),
            pattern_type: crate::learning::PatternType::SafeWrapper,
            confidence: 0.8,
            frequency: 5,
            examples: vec![],
            effectiveness_score: 0.8,
        };

        let updated = loop_sys.apply_feedback(pattern, 0.9).await.unwrap();
        assert!(updated.effectiveness_score > 0.8);
    }
}
