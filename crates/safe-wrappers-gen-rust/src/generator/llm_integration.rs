//! LLM integration for code generation enhancement

use crate::wrapper_info::WrapperInfo;
use ffi_analysis::analyzer::{
    llm_client::LlmClient,
    llm_response_parser::{GroupedLlmSuggestions, parse_llm_response},
    wrapper_context::build_wrapper_context,
};

/// Query LLM for code enhancement suggestions based on WrapperInfo
pub async fn get_llm_suggestions(
    client: &LlmClient,
    wrapper_info: &WrapperInfo,
) -> Result<GroupedLlmSuggestions, String> {
    // Serialize WrapperInfo to JSON
    let wrapper_json = serde_json::to_string_pretty(wrapper_info)
        .map_err(|e| format!("Failed to serialize WrapperInfo: {}", e))?;

    // Build prompt with wrapper context
    let prompt = build_wrapper_context(&serde_json::from_str(&wrapper_json).unwrap());

    // Query LLM
    let response = client
        .query(&prompt)
        .await
        .map_err(|e| format!("LLM query failed: {}", e))?;

    // Parse JSON response
    parse_llm_response(&response)
}

/// Apply LLM suggestions to generated code
pub fn apply_llm_suggestions(code: &mut String, suggestions: &GroupedLlmSuggestions) {
    // Apply naming improvements (simple string replacement)
    for naming in suggestions.high_confidence_naming() {
        let old_pattern = format!("fn {}", naming.current_name);
        let new_pattern = format!("fn {}", naming.suggested_name);
        *code = code.replace(&old_pattern, &new_pattern);
    }

    // Note: Async recommendations and other suggestions are applied
    // by the async_wrappers module and other specialized generators.
    // This function handles simple text-based transformations.
}

#[cfg(test)]
mod tests {
    use super::*;

    // Note: Async test requires tokio runtime which is not a dependency
    // This test is in the examples/llm_complete_integration.rs instead

    #[test]
    fn test_apply_naming_improvements() {
        let mut code = "fn cudnn_create() -> Handle { }".to_string();

        let suggestions = GroupedLlmSuggestions {
            naming_improvements: vec![ffi_analysis::analyzer::llm_suggestions::NamingImprovement {
                target: "function".to_string(),
                current_name: "cudnn_create".to_string(),
                suggested_name: "new".to_string(),
                reasoning: "Rust convention".to_string(),
                confidence: 0.95,
            }],
            ..Default::default()
        };

        apply_llm_suggestions(&mut code, &suggestions);
        assert!(code.contains("fn new()"));
        assert!(!code.contains("fn cudnn_create()"));
    }
}
