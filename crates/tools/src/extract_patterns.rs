//! Extract learned patterns from successful code generation
//!
//! This tool analyzes generated Rust code and extracts reusable patterns
//! that can be applied to future generations.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use bindings_generat_common::learning::PatternExtractor;
use serde::Deserialize;
use serde_json::{Value, json};

pub struct ExtractPatternsTool;

#[derive(Debug, Deserialize)]
struct ExtractPatternsParams {
    code: String,
    #[serde(default)]
    library_name: Option<String>,
}

impl ExtractPatternsTool {
    pub fn new() -> Self {
        Self
    }
}

impl Default for ExtractPatternsTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for ExtractPatternsTool {
    fn name(&self) -> &str {
        "extract_patterns"
    }

    fn description(&self) -> &str {
        "Analyze generated code and extract reusable patterns for RAII, error handling, \
         resource management, and API design that can be applied to future generations"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "The Rust code to analyze for patterns"
                },
                "library_name": {
                    "type": "string",
                    "description": "Optional name of the library this code is for (helps categorize patterns)"
                }
            },
            "required": ["code"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: ExtractPatternsParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let extractor = PatternExtractor::new();
        let patterns = extractor
            .extract_patterns(&params.code)
            .await
            .map_err(ToolError::ExecutionFailed)?;

        // Format patterns for LLM consumption
        let pattern_summaries: Vec<Value> = patterns
            .iter()
            .map(|pattern| {
                json!({
                    "name": pattern.name,
                    "type": format!("{:?}", pattern.pattern_type),
                    "confidence": pattern.confidence,
                    "frequency": pattern.frequency,
                    "effectiveness": pattern.effectiveness_score,
                    "examples": pattern.examples.iter().take(2).cloned().collect::<Vec<_>>(),
                })
            })
            .collect();

        Ok(json!({
            "status": "success",
            "patterns_found": patterns.len(),
            "patterns": pattern_summaries,
            "library": params.library_name.unwrap_or_else(|| "unknown".to_string())
        }))
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Extract patterns from generated wrapper code".into(),
            input: json!({
                "code": "pub struct Handle(*mut ffi::Handle);\nimpl Drop for Handle { ... }",
                "library_name": "mylib"
            }),
            output: json!({
                "status": "success",
                "patterns_found": 2,
                "patterns": [
                    {
                        "name": "RAII Handle",
                        "confidence": 0.95
                    }
                ]
            }),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = ExtractPatternsTool::new();
        assert_eq!(tool.name(), "extract_patterns");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_parameters_schema() {
        let tool = ExtractPatternsTool::new();
        let schema = tool.parameters_schema();
        assert_eq!(schema["type"], "object");
        assert!(schema["properties"]["code"].is_object());
        assert!(
            schema["required"]
                .as_array()
                .unwrap()
                .contains(&json!("code"))
        );
    }
}
