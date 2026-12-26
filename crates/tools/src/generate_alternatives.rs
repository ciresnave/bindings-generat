//! Generate alternative implementations for code that fails validation
//!
//! This tool uses different design patterns to create alternative versions
//! of wrapper code when the initial approach has issues.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use bindings_generat_common::iterative_refinement::AlternativeGenerator;
use serde::Deserialize;
use serde_json::{Value, json};

pub struct GenerateAlternativesTool;

#[derive(Debug, Deserialize)]
struct GenerateAlternativesParams {
    current_code: String,
    #[serde(default)]
    reason: Option<String>,
}

impl GenerateAlternativesTool {
    pub fn new() -> Self {
        Self
    }
}

impl Default for GenerateAlternativesTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for GenerateAlternativesTool {
    fn name(&self) -> &str {
        "generate_alternatives"
    }

    fn description(&self) -> &str {
        "Generate alternative implementations using different design patterns when current \
         code fails validation. Tries builder patterns, different error handling approaches, \
         or alternative memory management strategies"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "current_code": {
                    "type": "string",
                    "description": "The current code that needs an alternative implementation"
                },
                "reason": {
                    "type": "string",
                    "description": "Optional reason why alternative is needed (e.g., 'compilation failed', 'poor API design')"
                }
            },
            "required": ["current_code"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: GenerateAlternativesParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let generator = AlternativeGenerator::new();
        let alternative = generator
            .generate_alternative(&params.current_code)
            .await
            .map_err(ToolError::ExecutionFailed)?;

        // Extract key differences
        let differences = Self::compare_approaches(&params.current_code, &alternative);

        Ok(json!({
            "status": "success",
            "alternative_code": alternative,
            "reason_for_alternative": params.reason.unwrap_or_else(|| "No reason provided".to_string()),
            "key_differences": differences,
            "lines_changed": alternative.lines().count()
        }))
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Generate alternative when compilation fails".into(),
            input: json!({
                "current_code": "pub fn process(data: &[u8]) -> Result<(), Error> { ... }",
                "reason": "Lifetime issues in current implementation"
            }),
            output: json!({
                "status": "success",
                "alternative_code": "pub fn process(data: Vec<u8>) -> Result<(), Error> { ... }",
                "key_differences": ["Changed from borrowed slice to owned Vec"]
            }),
        }]
    }
}

impl GenerateAlternativesTool {
    fn compare_approaches(original: &str, alternative: &str) -> Vec<String> {
        let mut differences = Vec::new();

        // Check for ownership changes
        if original.contains("&") && !alternative.contains("&") {
            differences.push("Changed from borrowed to owned data".to_string());
        }

        // Check for pattern changes
        if original.contains("match") && alternative.contains("if let") {
            differences.push("Simplified error handling pattern".to_string());
        }

        if original.contains("unsafe") && !alternative.contains("unsafe") {
            differences.push("Eliminated unsafe code".to_string());
        }

        // Check for API design changes
        if original.lines().filter(|l| l.contains("pub fn")).count()
            > alternative.lines().filter(|l| l.contains("pub fn")).count()
        {
            differences.push("Consolidated API surface".to_string());
        }

        if differences.is_empty() {
            differences.push("Refactored implementation details".to_string());
        }

        differences
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = GenerateAlternativesTool::new();
        assert_eq!(tool.name(), "generate_alternatives");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_parameters_schema() {
        let tool = GenerateAlternativesTool::new();
        let schema = tool.parameters_schema();
        assert_eq!(schema["type"], "object");
        assert!(schema["properties"]["current_code"].is_object());
        assert!(
            schema["required"]
                .as_array()
                .unwrap()
                .contains(&json!("current_code"))
        );
    }

    #[test]
    fn test_compare_approaches() {
        let original = "fn foo(x: &str) -> Result<(), Error> { unsafe { ... } }";
        let alternative = "fn foo(x: String) -> Result<(), Error> { ... }";
        let diffs = GenerateAlternativesTool::compare_approaches(original, alternative);
        assert!(!diffs.is_empty());
    }
}
