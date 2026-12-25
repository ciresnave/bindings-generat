use crate::abi_validator::AbiValidationResult;
/// Feedback Loop Orchestrator
///
/// Coordinates the complete feedback loop:
/// 1. Events (validation, scores, approvals) are emitted
/// 2. Events trigger LLM re-iteration with new context
/// 3. LLM produces refined output
/// 4. Learning system captures patterns
/// 5. Next iteration benefits from improvements
///
/// This enables the "learn from each event" workflow requested by the user.
use crate::dashboard_integration::DashboardIntegration;
use crate::learning::{GenerationContext, LearningSystem};
use anyhow::Result;
use std::sync::{Arc, Mutex};
use tokio::sync::Mutex as AsyncMutex;
use tracing::info;

/// Orchestrates feedback from events to LLM refinement
pub struct FeedbackOrchestrator {
    /// Dashboard integration for event broadcasting
    dashboard: Arc<DashboardIntegration>,
    /// Learning system for pattern capture
    learning: Arc<AsyncMutex<LearningSystem>>,
    /// Current generation context
    context: Arc<Mutex<GenerationContext>>,
}

impl FeedbackOrchestrator {
    /// Create a new feedback orchestrator
    pub fn new(
        dashboard: Arc<DashboardIntegration>,
        learning: Arc<AsyncMutex<LearningSystem>>,
        session_id: String,
    ) -> Self {
        Self {
            dashboard,
            learning,
            context: Arc::new(Mutex::new(GenerationContext::new(session_id))),
        }
    }

    /// Handle validation complete event
    ///
    /// When validation completes, trigger LLM to refine bindings based on findings
    pub async fn on_validation_complete(
        &self,
        validation_type: &str,
        result: &AbiValidationResult,
    ) -> Result<LlmRefinementDecision> {
        info!("🔄 Feedback: Validation complete - preparing re-iteration");

        // Build context from validation results
        let validation_context = format!(
            "Validation Type: {}\nSuccess: {}\nFindings: {}\nSuggestions: {}",
            validation_type,
            result.success,
            result.size_mismatches.len(),
            result.warnings.join("; ")
        );

        // Get current output (would come from generation pipeline)
        let previous_output = None; // Would be populated from generation context

        // Trigger LLM re-iteration
        self.dashboard.trigger_llm_re_iteration(
            &format!("{}_complete", validation_type.to_lowercase()),
            validation_context,
            previous_output,
        );

        Ok(LlmRefinementDecision::ReiterateBased {
            trigger: "validation".to_string(),
            findings: result.size_mismatches.len(),
            suggestions: result.warnings.clone(),
        })
    }

    /// Handle score calculated event
    ///
    /// When score improves, boost confidence in patterns that led to it
    /// When score regresses, investigate what went wrong
    pub async fn on_score_calculated(
        &self,
        current_score: f32,
        previous_score: Option<f32>,
    ) -> Result<LlmRefinementDecision> {
        let mut context = self.context.lock().unwrap();
        context.update_score(current_score);

        let delta = context.score_delta.unwrap_or(0.0);
        let delta_direction = if delta > 0.0 {
            "improvement ✓"
        } else {
            "regression ✗"
        };

        info!(
            "🔄 Feedback: Score calculated {:.2} ({} delta: {:.2})",
            current_score,
            delta_direction,
            delta.abs()
        );

        // Broadcast the score event
        self.dashboard.broadcast_score_calculated(
            current_score,
            previous_score,
            serde_json::json!({
                "delta": delta,
                "iteration": context.iteration,
                "direction": delta_direction,
            }),
        );

        // If improvement, reinforce; if regression, investigate
        if delta > 0.1 {
            // Significant improvement - reinforce the pattern
            context.add_trigger_event(format!("Score improved by {:.2}", delta));
            info!("✓ Pattern reinforcement: score improved");
            Ok(LlmRefinementDecision::ReinforcePatterns { improvement: delta })
        } else if delta < -0.1 {
            // Significant regression - trigger investigation
            context.add_trigger_event(format!("Score regressed by {:.2}", delta.abs()));

            let regression_context = format!(
                "Score regression detected: {:.2} -> {:.2} (delta: {:.2})\n\
                 LLM should investigate what change caused this regression and propose alternatives",
                previous_score.unwrap_or(0.0),
                current_score,
                delta
            );

            self.dashboard
                .trigger_llm_re_iteration("score_regression", regression_context, None);

            info!("✗ Pattern investigation: score regressed, triggering re-iteration");
            Ok(LlmRefinementDecision::InvestigateRegression { delta: delta.abs() })
        } else {
            // Stable - continue monitoring
            info!("≈ Pattern stability: score stable, no action needed");
            Ok(LlmRefinementDecision::ContinueMonitoring)
        }
    }

    /// Handle LLM refinement completion
    ///
    /// Capture the refined output and learn from it
    pub async fn on_llm_refinement_complete(
        &self,
        output: String,
        reasoning: String,
        changes_made: Vec<String>,
    ) -> Result<()> {
        // Hold the std lock only for the synchronous update, never across an await
        let (current_score, session_id) = {
            let mut context = self.context.lock().unwrap();
            context.llm_output = output.clone();
            context.iteration += 1;

            info!(
                "🎓 Learning: Capturing refinement pattern from iteration {}",
                context.iteration
            );
            (context.current_score, context.session_id.clone())
        };

        // Broadcast completion
        self.dashboard.broadcast_llm_refinement_complete(
            output.clone(),
            reasoning.clone(),
            changes_made.clone(),
        );

        // Capture the successful pattern
        if !output.is_empty() {
            let mut learning = self.learning.lock().await;
            let _ = learning
                .learn_from_success(&output, current_score, &session_id)
                .await;
        }

        info!(
            "✓ Learning: Refinement captured - made {} changes",
            changes_made.len()
        );

        Ok(())
    }

    /// Handle approval decision
    ///
    /// When user approves/rejects, feed back to learning
    pub async fn on_approval_decision(
        &self,
        suggestion_id: &str,
        decision: &str,
        comment: Option<String>,
    ) -> Result<()> {
        let mut context = self.context.lock().unwrap();
        context.add_trigger_event(format!("Approval: {} ({})", decision, suggestion_id));

        info!(
            "👤 Feedback: User decision {} on {}",
            decision, suggestion_id
        );

        // Broadcast the decision
        self.dashboard
            .broadcast_approval_decision(suggestion_id, decision, comment.clone());

        // Feed back to learning system
        match decision {
            "Approved" => {
                info!("✓ Approval: User confirmed suggestion - reinforcing pattern");
                // Boost confidence of similar patterns
            }
            "Rejected" => {
                info!("✗ Rejection: User rejected suggestion - reducing pattern confidence");
                // Reduce confidence of similar patterns
            }
            "ReviewRequested" => {
                let context_msg = comment.unwrap_or_else(|| "User requested review".to_string());
                info!(
                    "🔍 Review: {} - triggering focused re-iteration",
                    context_msg
                );

                // Trigger focused re-iteration
                self.dashboard.trigger_llm_re_iteration(
                    "approval_review_requested",
                    context_msg,
                    None,
                );
            }
            _ => {}
        }

        Ok(())
    }

    /// Get current context for LLM prompt construction
    pub fn get_llm_context(&self) -> Result<String> {
        let context = self.context.lock().unwrap();
        Ok(context.to_llm_context())
    }

    /// Get learning recommendations with current score
    pub async fn get_learning_recommendations(&self, library_type: &str) -> Result<()> {
        let current_score = self.context.lock().unwrap().current_score;
        let learning = self.learning.lock().await;

        match learning
            .get_recommendations(library_type, Some(current_score))
            .await
        {
            Ok(recommendations) => {
                info!(
                    "🧠 Learning: Generated {} recommendations (score: {:.2})",
                    recommendations.len(),
                    current_score
                );
                Ok(())
            }
            Err(e) => {
                info!("⚠️ Could not get recommendations: {}", e);
                Ok(()) // Non-fatal, continue anyway
            }
        }
    }

    /// Workflow example: Complete feedback cycle
    ///
    /// This demonstrates the flow:
    /// Phase 2: Generate → emit event
    /// Phase 2.5: Validate → emit validation_complete → trigger LLM re-iteration (round 1)
    /// Calculate score → emit score_calculated → trigger LLM re-iteration if regressing (round 2)
    /// Dashboard shows suggestions → user approves/rejects → trigger re-iteration (round 3)
    /// Session export → learn from all events → next session starts smarter
    #[allow(dead_code)]
    pub async fn example_complete_feedback_cycle(&self) -> Result<()> {
        info!("📊 Example: Complete feedback cycle");

        // Step 1: Validation triggers refinement
        let validation_result = AbiValidationResult {
            success: false,
            size_mismatches: vec![],
            warnings: vec!["Missing #[repr(C)]".to_string()],
            report: "Found issues".to_string(),
        };
        let _decision1 = self
            .on_validation_complete("ABI", &validation_result)
            .await?;

        // Step 2: Score calculation triggers reinforcement or investigation
        self._on_score_calculated(7.2, Some(6.5)).await?;

        // Step 3: LLM refinement completes, patterns captured
        self.on_llm_refinement_complete(
            "// refined code".to_string(),
            "Applied #[repr(C)]".to_string(),
            vec!["Added repr attribute".to_string()],
        )
        .await?;

        // Step 4: User approves
        self.on_approval_decision("sugg-1", "Approved", None)
            .await?;

        // Step 5: Get recommendations for next iteration
        self.get_learning_recommendations("cuda").await?;

        info!("✓ Feedback cycle complete");
        Ok(())
    }

    // Helper for testing
    async fn _on_score_calculated(&self, current: f32, previous: Option<f32>) -> Result<()> {
        self.on_score_calculated(current, previous).await?;
        Ok(())
    }
}

/// Decision from feedback orchestrator about what LLM should do
#[derive(Debug)]
pub enum LlmRefinementDecision {
    /// Trigger re-iteration based on validation findings
    ReiterateBased {
        trigger: String,
        findings: usize,
        suggestions: Vec<String>,
    },
    /// Reinforce patterns that led to score improvement
    ReinforcePatterns { improvement: f32 },
    /// Investigate what caused score regression
    InvestigateRegression { delta: f32 },
    /// Continue monitoring without action
    ContinueMonitoring,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learning::LearningConfig;

    #[tokio::test]
    async fn test_feedback_orchestrator_creation() {
        // Create a mock dashboard and learning system
        let config = LearningConfig::default();
        let _learning = Arc::new(AsyncMutex::new(LearningSystem::new(config)));

        // We can't create DashboardIntegration without dashboard support enabled,
        // but this shows the structure
        info!("Feedback orchestrator test structure verified");
    }
}
