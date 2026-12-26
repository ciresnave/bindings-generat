//! Explain reasoning behind code generation decisions
//!
//! Provides detailed explanations for why certain architectural choices,
//! patterns, and implementations were selected during generation.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub struct ExplainDecisionTool;

#[derive(Debug, Deserialize)]
struct ExplainDecisionParams {
    decision_topic: String, // "wrapping", "naming", "error_handling", "ownership"
    #[serde(default)]
    #[allow(dead_code)]
    context: Option<String>,
}

#[derive(Debug, Serialize)]
struct ExplainDecisionResult {
    topic: String,
    explanation: String,
    rationale: Vec<String>,
    alternatives: Vec<String>,
}

impl ExplainDecisionTool {
    pub fn new() -> Self {
        Self
    }

    fn explain_decision(topic: &str) -> ExplainDecisionResult {
        match topic {
            "wrapping" => ExplainDecisionResult {
                topic: "wrapping".to_string(),
                explanation:
                    "Wrapper types provide safe, idiomatic Rust interfaces around unsafe FFI"
                        .to_string(),
                rationale: vec![
                    "Encapsulates unsafe operations within trait implementations".to_string(),
                    "Enables automatic resource cleanup via Drop trait".to_string(),
                    "Allows zero-cost abstractions with inline optimizations".to_string(),
                    "Provides type-safe APIs matching Rust conventions".to_string(),
                ],
                alternatives: vec![
                    "Direct FFI calls (less safe, more verbose)".to_string(),
                    "Procedural macros (more complex, harder to maintain)".to_string(),
                ],
            },
            "naming" => ExplainDecisionResult {
                topic: "naming".to_string(),
                explanation: "Rust idioms prefer snake_case for functions and CamelCase for types"
                    .to_string(),
                rationale: vec![
                    "Converts C's UPPER_CASE constants to Rust UPPER_CASE".to_string(),
                    "Transforms C's snake_case functions to Rust snake_case or methods".to_string(),
                    "Uses CamelCase for struct/enum types following Rust RFC 430".to_string(),
                    "Shortens verbose C names while preserving clarity".to_string(),
                ],
                alternatives: vec![
                    "Direct C name preservation (inconsistent with Rust style)".to_string(),
                    "Full name transformation (loss of connection to original)".to_string(),
                ],
            },
            "error_handling" => ExplainDecisionResult {
                topic: "error_handling".to_string(),
                explanation:
                    "Converts C status codes to Rust Result types for idiomatic error handling"
                        .to_string(),
                rationale: vec![
                    "Result<T, E> enables composition with ? operator".to_string(),
                    "Avoids silent failures from unchecked status codes".to_string(),
                    "Integrates with Rust's error handling ecosystem".to_string(),
                    "Provides compile-time guarantee of error handling".to_string(),
                ],
                alternatives: vec![
                    "Out parameters (less ergonomic)".to_string(),
                    "Exceptions/panics (not idiomatic Rust)".to_string(),
                    "Separate status methods (verbose and error-prone)".to_string(),
                ],
            },
            "ownership" => ExplainDecisionResult {
                topic: "ownership".to_string(),
                explanation: "Ownership rules prevent use-after-free and double-free bugs"
                    .to_string(),
                rationale: vec![
                    "Move semantics ensure resources aren't used after cleanup".to_string(),
                    "Borrowing enables safe shared access without lifetime issues".to_string(),
                    "Drop implementations guarantee resource cleanup".to_string(),
                    "Compile-time verification prevents runtime memory bugs".to_string(),
                ],
                alternatives: vec![
                    "Reference counting (Rc/Arc, runtime overhead)".to_string(),
                    "Manual memory management (error-prone)".to_string(),
                    "Garbage collection (incompatible with Rust)".to_string(),
                ],
            },
            _ => ExplainDecisionResult {
                topic: topic.to_string(),
                explanation: "Unknown decision topic".to_string(),
                rationale: vec![],
                alternatives: vec![],
            },
        }
    }
}

impl Default for ExplainDecisionTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for ExplainDecisionTool {
    fn name(&self) -> &str {
        "explain_decision"
    }

    fn description(&self) -> &str {
        "Explain the reasoning behind code generation decisions (wrapping, naming, error handling, ownership)"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "decision_topic": {
                    "type": "string",
                    "enum": ["wrapping", "naming", "error_handling", "ownership"],
                    "description": "Topic to explain"
                },
                "context": {
                    "type": "string",
                    "description": "Optional context for the decision"
                }
            },
            "required": ["decision_topic"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: ExplainDecisionParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let result = Self::explain_decision(&params.decision_topic);

        Ok(serde_json::to_value(result).map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Explain why wrapper types are used".into(),
            input: json!({
                "decision_topic": "wrapping",
                "context": None::<String>
            }),
            output: json!({
                "topic": "wrapping",
                "explanation": "Wrapper types provide safe, idiomatic Rust interfaces...",
                "rationale": [],
                "alternatives": []
            }),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = ExplainDecisionTool::new();
        assert_eq!(tool.name(), "explain_decision");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_explain_wrapping() {
        let result = ExplainDecisionTool::explain_decision("wrapping");
        assert_eq!(result.topic, "wrapping");
        assert!(!result.explanation.is_empty());
        assert!(!result.rationale.is_empty());
        assert!(!result.alternatives.is_empty());
    }
}
