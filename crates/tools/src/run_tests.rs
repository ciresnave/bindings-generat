//! Run tests on generated bindings
//!
//! Executes cargo test on the generated crate and reports results.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::Command;

pub struct RunTestsTool;

#[derive(Debug, Deserialize)]
struct RunTestsParams {
    path: String,
    #[serde(default)]
    test_filter: Option<String>,
}

#[derive(Debug, Serialize)]
struct TestResult {
    success: bool,
    tests_run: usize,
    output: String,
}

impl RunTestsTool {
    pub fn new() -> Self {
        Self
    }
}

impl Default for RunTestsTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for RunTestsTool {
    fn name(&self) -> &str {
        "run_tests"
    }

    fn description(&self) -> &str {
        "Run the test suite on generated bindings using cargo test"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the crate directory"
                },
                "test_filter": {
                    "type": "string",
                    "description": "Optional filter for specific tests"
                }
            },
            "required": ["path"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: RunTestsParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let path = PathBuf::from(&params.path);
        if !path.exists() {
            return Err(ToolError::InvalidParameters(format!(
                "Path does not exist: {}",
                params.path
            )));
        }

        let mut cmd = Command::new("cargo");
        cmd.arg("test")
            .arg("--lib")
            .current_dir(&path);

        if let Some(filter) = &params.test_filter {
            cmd.arg(filter);
        }

        let output = cmd
            .output()
            .map_err(|e| ToolError::ExecutionFailed(format!("Failed to run cargo test: {}", e)))?;

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);

        // Try to extract test count from output
        let tests_run = stdout
            .lines()
            .find(|line| line.contains("test result:"))
            .and_then(|line| {
                line.split_whitespace()
                    .find_map(|word| word.parse::<usize>().ok())
            })
            .unwrap_or(0);

        let result = TestResult {
            success: output.status.success(),
            tests_run,
            output: format!("{}\n{}", stdout, stderr),
        };

        Ok(serde_json::to_value(result)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Run all tests in generated bindings".into(),
            input: json!({
                "path": "./bindings-output"
            }),
            output: json!({
                "success": true,
                "tests_run": 42,
                "output": "test result: ok. 42 passed..."
            }),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = RunTestsTool::new();
        assert_eq!(tool.name(), "run_tests");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_parameters_schema() {
        let tool = RunTestsTool::new();
        let schema = tool.parameters_schema();
        assert_eq!(schema["type"], "object");
        assert!(schema["properties"]["path"].is_object());
        assert!(schema["properties"]["test_filter"].is_object());
    }
}
