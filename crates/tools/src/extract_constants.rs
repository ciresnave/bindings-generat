//! Extract constant definitions from C headers
//!
//! Finds #define constants that should be exposed in the Rust wrapper.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;

pub struct ExtractConstantsTool;

#[derive(Debug, Deserialize)]
struct ExtractParams {
    header_path: String,
}

#[derive(Debug, Serialize)]
struct Constant {
    name: String,
    value: String,
    kind: String, // "integer", "string", "float", "hex"
}

#[derive(Debug, Serialize)]
struct ConstantsResult {
    constants: Vec<Constant>,
    total: usize,
}

impl ExtractConstantsTool {
    pub fn new() -> Self {
        Self
    }

    fn parse_constants(&self, content: &str) -> Vec<Constant> {
        let mut constants = Vec::new();

        for line in content.lines() {
            let line = line.trim();

            // Simple #define pattern: #define NAME VALUE
            if line.starts_with("#define") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 3 {
                    let name = parts[1].to_string();
                    let value = parts[2..].join(" ");

                    // Skip function-like macros
                    if name.contains('(') {
                        continue;
                    }

                    // Determine constant type
                    let kind = if value.starts_with("0x") || value.starts_with("0X") {
                        "hex"
                    } else if value.starts_with('"') && value.ends_with('"') {
                        "string"
                    } else if value.contains('.') && value.parse::<f64>().is_ok() {
                        "float"
                    } else if value.parse::<i64>().is_ok() {
                        "integer"
                    } else {
                        "other"
                    };

                    constants.push(Constant {
                        name,
                        value: value.to_string(),
                        kind: kind.to_string(),
                    });
                }
            }
        }

        constants
    }
}

impl Default for ExtractConstantsTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for ExtractConstantsTool {
    fn name(&self) -> &str {
        "extract_constants"
    }

    fn description(&self) -> &str {
        "Extract #define constants from C header files for inclusion in Rust bindings"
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
        let params: ExtractParams = serde_json::from_value(params)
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

        let constants = self.parse_constants(&content);
        let total = constants.len();

        let result = ConstantsResult { constants, total };

        Ok(serde_json::to_value(result)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Extract constants from cudnn.h".into(),
            input: json!({
                "header_path": "/usr/local/cuda/include/cudnn.h"
            }),
            output: json!({
                "constants": [],
                "total": 0
            }),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = ExtractConstantsTool::new();
        assert_eq!(tool.name(), "extract_constants");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_parse_simple_constants() {
        let tool = ExtractConstantsTool::new();
        let content = r#"
            #define MAX_SIZE 1024
            #define VERSION "1.0"
            #define FLAG 0x01
        "#;

        let constants = tool.parse_constants(content);
        assert_eq!(constants.len(), 3);
        assert_eq!(constants[0].name, "MAX_SIZE");
        assert_eq!(constants[0].kind, "integer");
    }

    #[test]
    fn test_skip_function_macros() {
        let tool = ExtractConstantsTool::new();
        let content = "#define MACRO(x) ((x) * 2)";

        let constants = tool.parse_constants(content);
        assert_eq!(constants.len(), 0);
    }
}
