//! Phase verification flow - Handles verification and refinement loop for all phases
//!
//! This module implements the complete phase execution flow:
//! 1. Verify phase goals (LLM analyzes tool results)
//! 2. If verification fails, feed back to LLM for refinement
//! 3. If verification passes, show to user
//! 4. If user provides feedback, feed to LLM for continued refinement
//! 5. Repeat until verification passes AND user is satisfied

use crate::dashboard::types::PhaseGoalVerification;

use crate::llm::OllamaClient;
use anyhow::Result;
use serde_json::Value;
use tracing::{error, info, warn};

/// Represents the result of a complete phase verification and refinement cycle
#[derive(Debug, Clone)]
pub struct PhaseVerificationResult {
    /// Phase name (e.g., "Discovery", "CodeGeneration")
    pub phase: String,
    /// Final verification result
    pub verification: PhaseGoalVerification,
    /// Whether phase is ready for user review
    pub ready_for_user_review: bool,
    /// Number of refinement iterations performed
    pub refinement_iterations: usize,
}

/// Verify a phase's goals and handle refinement loop
///
/// This is the main entry point for phase verification. It:
/// 1. Verifies all phase goals against tool results
/// 2. If verification fails, feeds failures back to LLM
/// 3. Runs orchestration again with refinement prompt
/// 4. Repeats until verification passes
///
/// # Arguments
/// * `llm_client` - LLM client for verification and refinement
/// * `model` - Model name to use for LLM calls
/// * `phase` - Phase to verify (e.g., "Discovery", "CodeGeneration")
/// * `tool_results` - Results from tools executed in this phase
/// * `max_refinement_iterations` - Maximum times to retry on failed verification
///
/// # Returns
/// * `Ok(PhaseVerificationResult)` - Verification result ready for user review
/// * `Err(_)` - If LLM is unavailable or verification fails after max iterations
pub async fn verify_and_refine_phase(
    llm_client: &OllamaClient,
    model: &str,
    phase: &str,
    tool_results: &[(String, Value)],
    max_refinement_iterations: usize,
) -> Result<PhaseVerificationResult> {
    let mut refinement_iterations = 0;

    // Currently returns on the first pass; the loop is kept for the planned refinement feedback (see TODO below)
    #[allow(clippy::never_loop)]
    loop {
        // Verify phase goals
        let verification = match crate::dashboard::verify_phase_goals(
            llm_client,
            model,
            phase,
            tool_results,
        )
        .await
        {
            Ok(v) => v,
            Err(e) => {
                error!("Failed to verify {} phase: {}", phase, e);
                return Err(e);
            }
        };

        // If verification passed, we're done with the verification loop
        if verification.can_proceed {
            info!(
                "✓ {} phase verification passed: {} goals confirmed",
                phase,
                verification.verified_goals.len()
            );

            return Ok(PhaseVerificationResult {
                phase: phase.to_string(),
                verification,
                ready_for_user_review: true,
                refinement_iterations,
            });
        }

        // Verification failed
        refinement_iterations += 1;

        if refinement_iterations >= max_refinement_iterations {
            warn!(
                "❌ {} phase verification failed after {} refinement attempts",
                phase, max_refinement_iterations
            );

            return Ok(PhaseVerificationResult {
                phase: phase.to_string(),
                verification,
                ready_for_user_review: true, // Still show user even if verification failed
                refinement_iterations,
            });
        }

        // Feed failed goals back to LLM for refinement
        warn!(
            "Phase verification failed for {}: {:?}. Refining... (iteration {}/{})",
            phase, verification.failed_goals, refinement_iterations, max_refinement_iterations
        );

        println!(
            "\n⚙️  Refining {} phase to address failed goals (attempt {}/{}):",
            phase, refinement_iterations, max_refinement_iterations
        );
        for failed_goal in &verification.failed_goals {
            println!("   ✗ {}", failed_goal);
        }
        for rec in &verification.recommendations {
            println!("   → {}", rec);
        }

        // TODO: Feed back to LLM orchestrator to continue working
        // This will require passing the verification result to the orchestrator
        // so it can include failed goals in its next iteration prompt

        // For now, return the failed verification so caller can decide what to do
        return Ok(PhaseVerificationResult {
            phase: phase.to_string(),
            verification: verification.clone(),
            ready_for_user_review: false, // Not ready until verification passes
            refinement_iterations,
        });
    }
}

/// Check if a phase is ready to mark as complete
///
/// A phase can only be marked complete if:
/// 1. Verification has passed (all required goals verified)
/// 2. User has reviewed and approved the results
pub fn can_mark_phase_complete(
    verification_result: &PhaseVerificationResult,
    user_approved: bool,
) -> bool {
    verification_result.verification.can_proceed && user_approved
}

/// Get a summary of phase verification for display to user
pub fn get_verification_summary(result: &PhaseVerificationResult) -> String {
    let mut summary = format!("\n📋 {} Phase Verification Summary:\n", result.phase);
    summary.push_str("────────────────────────────────────\n");

    if result.verification.can_proceed {
        summary.push_str("✅ Verification PASSED\n\n");
    } else {
        summary.push_str("⚠️  Verification INCOMPLETE\n\n");
    }

    summary.push_str(&format!(
        "✓ Verified goals: {}\n",
        if result.verification.verified_goals.is_empty() {
            "(none)".to_string()
        } else {
            result.verification.verified_goals.join(", ")
        }
    ));

    if !result.verification.failed_goals.is_empty() {
        summary.push_str(&format!(
            "✗ Failed goals: {}\n",
            result.verification.failed_goals.join(", ")
        ));
    }

    if !result.verification.recommendations.is_empty() {
        summary.push_str("\nRecommendations:\n");
        for rec in &result.verification.recommendations {
            summary.push_str(&format!("  → {}\n", rec));
        }
    }

    summary.push_str("────────────────────────────────────\n");

    if result.refinement_iterations > 0 {
        summary.push_str(&format!(
            "Refinement iterations: {}\n",
            result.refinement_iterations
        ));
    }

    summary
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_can_mark_phase_complete_requires_both_conditions() {
        let verification = PhaseGoalVerification {
            phase: "Discovery".to_string(),
            verified_goals: vec!["find_headers".to_string(), "parse_headers".to_string()],
            failed_goals: vec![],
            summary: "All goals met".to_string(),
            can_proceed: true,
            recommendations: vec![],
        };

        let result = PhaseVerificationResult {
            phase: "Discovery".to_string(),
            verification,
            ready_for_user_review: true,
            refinement_iterations: 0,
        };

        // Should require both verification passing AND user approval
        assert!(!can_mark_phase_complete(&result, false));
        assert!(can_mark_phase_complete(&result, true));
    }

    #[test]
    fn test_verification_summary_formatting() {
        let verification = PhaseGoalVerification {
            phase: "CodeGeneration".to_string(),
            verified_goals: vec!["cargo_toml".to_string(), "ffi_bindings".to_string()],
            failed_goals: vec!["safe_wrappers".to_string()],
            summary: "Partial success".to_string(),
            can_proceed: false,
            recommendations: vec!["Add wrapper functions".to_string()],
        };

        let result = PhaseVerificationResult {
            phase: "CodeGeneration".to_string(),
            verification,
            ready_for_user_review: true,
            refinement_iterations: 1,
        };

        let summary = get_verification_summary(&result);
        assert!(summary.contains("CodeGeneration"));
        assert!(summary.contains("⚠️  Verification INCOMPLETE"));
        assert!(summary.contains("cargo_toml"));
        assert!(summary.contains("safe_wrappers"));
        assert!(summary.contains("Add wrapper functions"));
    }
}
