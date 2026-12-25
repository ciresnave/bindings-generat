//! Format generated Rust code using rustfmt
//!
//! Applies Rust formatting standards to generated code for consistency
//! and readability.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::Command;

pub struct FormatCodeTool;

#[derive(Debug, Deserialize)]
struct FormatParams {
    path: String,
    #[serde(default)]
    check_only: bool,
}

#[derive(Debug, Serialize)]
struct FormatResult {
    success: bool,
    files_formatted: usize,
    output: String,
}

impl FormatCodeTool {
    pub fn new() -> Self {
        Self
    }
}

impl Default for FormatCodeTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for FormatCodeTool {
    fn name(&self) -> &str {
        "format_code"
    }

    fn description(&self) -> &str {
        "Format generated Rust code using rustfmt to ensure consistent style"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to Rust code file or directory"
                },
                "check_only": {
                    "type": "boolean",
                    "description": "Only check format without making changes",
                    "default": false
                }
            },
            "required": ["path"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: FormatParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let path = PathBuf::from(&params.path);
        if !path.exists() {
            return Err(ToolError::InvalidParameters(format!(
                "Path does not exist: {}",
                params.path
            )));
        }

        // Build rustfmt command
        let mut cmd = Command::new("rustfmt");
        
        if params.check_only {
            cmd.arg("--check");
        }

        cmd.arg(&params.path);

        let output = cmd
            .output()
            .map_err(|e| ToolError::ExecutionFailed(format!("Failed to run rustfmt: {}", e)))?;

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);

        let result = FormatResult {
            success: output.status.success(),
            files_formatted: if path.is_file() { 1 } else { 0 },
            output: format!("{}\n{}", stdout, stderr),
        };

        Ok(serde_json::to_value(result)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Format generated code in bindings crate".into(),
            input: json!({
                "path": "./bindings-output/src/lib.rs",
                "check_only": false
            }),
            output: json!({
                "success": true,
                "files_formatted": 1,
                "output": ""
            }),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = FormatCodeTool::new();
        assert_eq!(tool.name(), "format_code");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_parameters_schema() {
        let tool = FormatCodeTool::new();
        let schema = tool.parameters_schema();
        assert_eq!(schema["type"], "object");
        assert!(schema["properties"]["path"].is_object());
        assert!(schema["properties"]["check_only"].is_object());
    }
}
