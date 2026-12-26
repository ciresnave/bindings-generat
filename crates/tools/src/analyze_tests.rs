//! Analyze test files and generate coverage metrics
//!
//! Examines test files to extract coverage information and test patterns.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;

pub struct AnalyzeTestsTool;

#[derive(Debug, Deserialize)]
struct AnalyzeTestsParams {
    path: String,
}

#[derive(Debug, Serialize, Clone)]
struct TestInfo {
    test_count: usize,
    test_types: Vec<String>,
    coverage_estimate: f32,
}

#[derive(Debug, Serialize)]
struct AnalyzeTestsResult {
    info: TestInfo,
    analyzed_files: usize,
}

impl AnalyzeTestsTool {
    pub fn new() -> Self {
        Self
    }

    fn analyze_file(&self, path: &PathBuf) -> TestInfo {
        let mut test_count = 0;
        let mut test_types = Vec::new();

        if let Ok(content) = std::fs::read_to_string(path) {
            for line in content.lines() {
                if line.contains("#[test]") || line.contains("fn test_") {
                    test_count += 1;
                }

                if line.contains("integration") {
                    if !test_types.contains(&"integration".to_string()) {
                        test_types.push("integration".to_string());
                    }
                } else if line.contains("unit") {
                    if !test_types.contains(&"unit".to_string()) {
                        test_types.push("unit".to_string());
                    }
                } else if test_count > 0
                    && !test_types.contains(&"unit".to_string()) {
                        test_types.push("unit".to_string());
                    }
            }
        }

        let coverage = (test_count as f32 / 100.0).min(1.0);

        TestInfo {
            test_count,
            test_types,
            coverage_estimate: coverage,
        }
    }

    fn analyze_directory(&self, dir: &PathBuf) -> (TestInfo, usize) {
        let mut total_tests = 0;
        let mut total_types = Vec::new();
        let mut file_count = 0;

        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();

                if path.is_file() && path.extension().is_some_and(|e| e == "rs") {
                    let info = self.analyze_file(&path);
                    total_tests += info.test_count;
                    for t in info.test_types {
                        if !total_types.contains(&t) {
                            total_types.push(t);
                        }
                    }
                    file_count += 1;
                }
            }
        }

        let coverage = (total_tests as f32 / 100.0).min(1.0);

        (
            TestInfo {
                test_count: total_tests,
                test_types: total_types,
                coverage_estimate: coverage,
            },
            file_count,
        )
    }
}

impl Default for AnalyzeTestsTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for AnalyzeTestsTool {
    fn name(&self) -> &str {
        "analyze_tests"
    }

    fn description(&self) -> &str {
        "Analyze test files and estimate test coverage"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to test file or directory"
                }
            },
            "required": ["path"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: AnalyzeTestsParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let path = PathBuf::from(&params.path);
        if !path.exists() {
            return Err(ToolError::InvalidParameters(format!(
                "Path does not exist: {}",
                params.path
            )));
        }

        let (info, analyzed_files) = if path.is_file() {
            (self.analyze_file(&path), 1)
        } else {
            self.analyze_directory(&path)
        };

        let result = AnalyzeTestsResult { info, analyzed_files };

        Ok(serde_json::to_value(result)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Analyze test coverage in bindings crate".into(),
            input: json!({
                "path": "./tests"
            }),
            output: json!({
                "info": {
                    "test_count": 42,
                    "test_types": ["unit", "integration"],
                    "coverage_estimate": 0.42
                },
                "analyzed_files": 5
            }),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = AnalyzeTestsTool::new();
        assert_eq!(tool.name(), "analyze_tests");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_parameters_schema() {
        let tool = AnalyzeTestsTool::new();
        let schema = tool.parameters_schema();
        assert_eq!(schema["type"], "object");
        assert!(schema["properties"]["path"].is_object());
    }
}
