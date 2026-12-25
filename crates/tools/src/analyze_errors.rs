//! Analyze error code patterns in C APIs
//!
//! Detects error code enums and return value patterns that should be
//! converted to Rust Result types.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;

pub struct AnalyzeErrorsTool;

#[derive(Debug, Deserialize)]
struct AnalyzeErrorsParams {
    header_path: String,
}

#[derive(Debug, Serialize)]
struct ErrorPattern {
    name: String,
    pattern_type: String, // "enum", "define", "return_code"
    values: Vec<ErrorValue>,
}

#[derive(Debug, Serialize, Clone)]
struct ErrorValue {
    name: String,
    value: String,
    description: Option<String>,
}

#[derive(Debug, Serialize)]
struct ErrorAnalysis {
    patterns: Vec<ErrorPattern>,
    total_patterns: usize,
}

impl AnalyzeErrorsTool {
    pub fn new() -> Self {
        Self
    }

    fn find_error_enums(&self, content: &str) -> Vec<ErrorPattern> {
        let mut patterns = Vec::new();
        let mut in_enum = false;
        let mut current_enum = String::new();
        let mut enum_values = Vec::new();

        for line in content.lines() {
            let line = line.trim();

            // Start of enum
            if line.contains("enum") && line.contains("{") {
                in_enum = true;
                // Extract enum name
                if let Some(name_part) = line.split("enum").nth(1) {
                    current_enum = name_part
                        .split('{')
                        .next()
                        .unwrap_or("")
                        .trim()
                        .to_string();
                }
                continue;
            }

            if in_enum {
                // End of enum
                if line.contains('}') {
                    // Check if enum name suggests it's error-related
                    let is_error_enum = current_enum.to_lowercase().contains("error")
                        || current_enum.to_lowercase().contains("status")
                        || current_enum.to_lowercase().contains("result");

                    if !enum_values.is_empty() && is_error_enum {
                        patterns.push(ErrorPattern {
                            name: current_enum.clone(),
                            pattern_type: "enum".to_string(),
                            values: enum_values.clone(),
                        });
                    }
                    in_enum = false;
                    current_enum.clear();
                    enum_values.clear();
                    continue;
                }

                // Enum value
                if !line.is_empty() && !line.starts_with("//") && !line.starts_with("/*") {
                    let parts: Vec<&str> = line.split('=').collect();
                    if let Some(name) = parts.first() {
                        let name = name.trim().trim_end_matches(',').to_string();
                        let value = parts
                            .get(1)
                            .map(|v| v.trim().trim_end_matches(',').to_string())
                            .unwrap_or_default();

                        enum_values.push(ErrorValue {
                            name,
                            value,
                            description: None,
                        });
                    }
                }
            }
        }

        patterns
    }

    fn find_error_defines(&self, content: &str) -> Vec<ErrorPattern> {
        let mut patterns = Vec::new();
        let mut error_values = Vec::new();

        for line in content.lines() {
            let line = line.trim();

            if line.starts_with("#define") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 3 {
                    let name = parts[1];
                    // Look for common error prefixes
                    if name.contains("ERR") || name.contains("ERROR") || name.starts_with("E") {
                        let value = parts[2..].join(" ");
                        error_values.push(ErrorValue {
                            name: name.to_string(),
                            value,
                            description: None,
                        });
                    }
                }
            }
        }

        if !error_values.is_empty() {
            patterns.push(ErrorPattern {
                name: "Error Defines".to_string(),
                pattern_type: "define".to_string(),
                values: error_values,
            });
        }

        patterns
    }
}

impl Default for AnalyzeErrorsTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for AnalyzeErrorsTool {
    fn name(&self) -> &str {
        "analyze_errors"
    }

    fn description(&self) -> &str {
        "Analyze error code patterns in C headers to identify enums and defines that should be converted to Rust Result types"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "header_path": {
                    "type": "string",
                    "description": "Path to the C header file to analyze"
                }
            },
            "required": ["header_path"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: AnalyzeErrorsParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let path = PathBuf::from(&params.header_path);
        if !path.exists() {
            return Err(ToolError::InvalidParameters(format!(
                "Header file does not exist: {}",
                params.header_path
            )));
        }

        let content = std::fs::read_to_string(&path)
            .map_err(|e| ToolError::ExecutionFailed(format!("Failed to read file: {}", e)))?;

        let mut patterns = Vec::new();
        patterns.extend(self.find_error_enums(&content));
        patterns.extend(self.find_error_defines(&content));

        let total_patterns = patterns.len();

        let result = ErrorAnalysis {
            patterns,
            total_patterns,
        };

        Ok(serde_json::to_value(result)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Analyze error codes in cudnn.h".into(),
            input: json!({
                "header_path": "/usr/local/cuda/include/cudnn.h"
            }),
            output: json!({
                "patterns": [],
                "total_patterns": 0
            }),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = AnalyzeErrorsTool::new();
        assert_eq!(tool.name(), "analyze_errors");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_find_error_enum() {
        let tool = AnalyzeErrorsTool::new();
        let content = r#"
            enum cudnnStatus_t {
                CUDNN_STATUS_SUCCESS = 0,
                CUDNN_STATUS_NOT_INITIALIZED = 1,
                CUDNN_STATUS_ALLOC_FAILED = 2
            };
        "#;

        let patterns = tool.find_error_enums(content);
        assert_eq!(patterns.len(), 1);
        assert_eq!(patterns[0].pattern_type, "enum");
        assert_eq!(patterns[0].values.len(), 3);
    }
}
