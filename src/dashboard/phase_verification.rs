//! Phase verification system - Uses LLM to verify phase goals are met
//!
//! After tools execute in a phase, this module asks the LLM to verify
//! that the phase's goals have actually been achieved.

use crate::dashboard::types::{PhaseGoalVerification, PhaseGoals};
use anyhow::Result;
use serde_json::Value;

/// Verify phase goals by asking the LLM to review tool results
pub async fn verify_phase_goals(
    llm_client: &crate::llm::OllamaClient,
    model: &str,
    phase: &str,
    tool_results: &[(String, Value)],
) -> Result<PhaseGoalVerification> {
    let phase_goals = crate::dashboard::get_phase_goals(phase);

    // Build verification prompt
    let mut goal_prompts = String::new();
    for goal in &phase_goals.goals {
        goal_prompts.push_str(&format!(
            "- [Goal: {}] {}\n  Verify: {}\n\n",
            goal.id, goal.description, goal.verification_prompt
        ));
    }

    let mut tool_results_str = String::new();
    for (tool_name, result) in tool_results {
        tool_results_str.push_str(&format!(
            "**{}**\n{}\n\n",
            tool_name,
            serde_json::to_string_pretty(result).unwrap_or_else(|_| "{}".to_string())
        ));
    }

    let verification_prompt = format!(
        r#"You are verifying that a phase of FFI binding generation has achieved its goals.

Phase: {}

Goals to verify:
{}

Tool results from this phase:
{}

For each goal, respond with:
- VERIFIED: if the goal has been achieved based on the tool results
- FAILED: if the goal was not achieved or cannot be verified

Then provide:
1. A summary of which goals were achieved
2. A list of any goals that failed
3. Recommendations for addressing any failed goals
4. Overall assessment: Can we proceed to the next phase? (yes/no)

Be specific about what evidence from the tool results shows each goal is met or not met.
"#,
        phase, goal_prompts, tool_results_str
    );

    // Call LLM (generate is a synchronous method, but we'll wrap in async)
    let response =
        tokio::task::block_in_place(|| llm_client.generate(model, &verification_prompt))?;

    // Parse LLM response to extract goal verification
    parse_verification_response(phase_goals, &response)
}

/// Parse LLM response to extract which goals were verified
fn parse_verification_response(
    phase_goals: PhaseGoals,
    llm_response: &str,
) -> Result<PhaseGoalVerification> {
    let mut verified_goals = Vec::new();
    let mut failed_goals = Vec::new();
    let mut recommendations = Vec::new();
    let mut can_proceed = true;

    // Simple parsing: look for "VERIFIED: goal_id" and "FAILED: goal_id"
    let response_lower = llm_response.to_lowercase();

    for goal in &phase_goals.goals {
        let goal_id_lower = goal.id.to_lowercase();

        // Check if this goal appears as verified
        if response_lower.contains(&format!("verified: {}", goal_id_lower))
            || (response_lower.contains(&goal_id_lower)
                && response_lower.contains("verified")
                && response_lower.find(&goal_id_lower).unwrap_or(0)
                    < response_lower.find("verified").unwrap_or(usize::MAX) + 50)
        {
            verified_goals.push(goal.id.clone());
        } else if response_lower.contains(&format!("failed: {}", goal_id_lower))
            || (response_lower.contains(&goal_id_lower)
                && response_lower.contains("failed")
                && response_lower.find(&goal_id_lower).unwrap_or(0)
                    < response_lower.find("failed").unwrap_or(usize::MAX) + 50)
        {
            failed_goals.push(goal.id.clone());
            if goal.required {
                can_proceed = false;
            }
        }
    }

    // Extract recommendations - look for lines with bullet points or dashes
    for line in llm_response.lines() {
        let trimmed = line.trim();
        if (trimmed.starts_with('-') || trimmed.starts_with('•')) && trimmed.len() > 2 {
            recommendations.push(trimmed[1..].trim().to_string());
        }
    }

    Ok(PhaseGoalVerification {
        phase: phase_goals.phase.clone(),
        verified_goals: verified_goals.clone(),
        failed_goals,
        summary: format!(
            "{} phase verification complete. {} of {} goals verified.",
            phase_goals.phase,
            verified_goals.len(),
            phase_goals.goals.len()
        ),
        can_proceed,
        recommendations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_verified_goals() {
        let phase_goals = crate::dashboard::get_phase_goals("Discovery");
        let llm_response = r#"
Looking at the tool results:

- VERIFIED: find_headers - Found all 7 header files in the include directory
- VERIFIED: parse_headers - Successfully extracted all function signatures
- VERIFIED: understand_structure - API is organized into functional modules
- FAILED: identify_dependencies - Could not determine all external dependencies

Recommendations:
- Review CUDA dependencies more carefully
- Check for nvidia-ml-dev requirements
        "#;

        let verification = parse_verification_response(phase_goals, llm_response).unwrap();
        assert!(
            verification
                .verified_goals
                .contains(&"find_headers".to_string())
        );
        assert!(
            verification
                .failed_goals
                .contains(&"identify_dependencies".to_string())
        );
        assert!(!verification.can_proceed); // Required goal failed
    }

    #[test]
    fn test_all_goals_verified() {
        let phase_goals = crate::dashboard::get_phase_goals("Discovery");
        let llm_response = r#"
All discovery goals have been successfully achieved:

- VERIFIED: find_headers
- VERIFIED: parse_headers
- VERIFIED: understand_structure
- VERIFIED: identify_dependencies
- VERIFIED: analyze_patterns

Recommendations:
- Proceed to code generation phase
        "#;

        let verification = parse_verification_response(phase_goals, llm_response).unwrap();
        assert_eq!(verification.verified_goals.len(), 5);
        assert!(verification.can_proceed);
    }
}
