//! Analyze generated code for unsafe patterns and safety issues
//!
//! Scans generated bindings for potentially unsafe patterns that should be
//! reviewed or wrapped with additional safety checks.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;

pub struct CheckSafetyTool;

#[derive(Debug, Deserialize)]
struct CheckSafetyParams {
    path: String,
}

#[derive(Debug, Serialize, Clone)]
struct SafetyIssue {
    issue_type: String, // "unsafe_fn", "unchecked_cast", "null_deref", "memory_leak"
    description: String,
    line_number: Option<usize>,
    severity: String, // "high", "medium", "low"
}

#[derive(Debug, Serialize)]
struct CheckSafetyResult {
    issues: Vec<SafetyIssue>,
    total_issues: usize,
    critical_count: usize,
}

impl CheckSafetyTool {
    pub fn new() -> Self {
        Self
    }

    fn check_file(&self, path: &PathBuf) -> Vec<SafetyIssue> {
        let mut issues = Vec::new();

        if let Ok(content) = std::fs::read_to_string(path) {
            for (line_num, line) in content.lines().enumerate() {
                // Check for unsafe blocks
                if line.contains("unsafe {") {
                    issues.push(SafetyIssue {
                        issue_type: "unsafe_fn".to_string(),
                        description: "Contains unsafe block - verify FFI safety".to_string(),
                        line_number: Some(line_num + 1),
                        severity: "medium".to_string(),
                    });
                }

                // Check for null pointer operations
                if line.contains("is_null()") || line.contains("ptr::null") {
                    issues.push(SafetyIssue {
                        issue_type: "null_deref".to_string(),
                        description: "Null pointer check detected - ensure proper validation"
                            .to_string(),
                        line_number: Some(line_num + 1),
                        severity: "high".to_string(),
                    });
                }

                // Check for transmute
                if line.contains("transmute") {
                    issues.push(SafetyIssue {
                        issue_type: "unchecked_cast".to_string(),
                        description: "transmute used - verify type safety".to_string(),
                        line_number: Some(line_num + 1),
                        severity: "high".to_string(),
                    });
                }

                // Check for unwrap() which could panic
                if line.contains(".unwrap()") {
                    issues.push(SafetyIssue {
                        issue_type: "memory_leak".to_string(),
                        description: "unwrap() without error handling - could panic"
                            .to_string(),
                        line_number: Some(line_num + 1),
                        severity: "medium".to_string(),
                    });
                }
            }
        }

        issues
    }

    fn check_directory(&self, dir: &PathBuf) -> Vec<SafetyIssue> {
        let mut all_issues = Vec::new();

        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file() && path.extension().is_some_and(|e| e == "rs") {
                    all_issues.extend(self.check_file(&path));
                }
            }
        }

        all_issues
    }
}

impl Default for CheckSafetyTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for CheckSafetyTool {
    fn name(&self) -> &str {
        "check_safety"
    }

    fn description(&self) -> &str {
        "Analyze generated code for unsafe patterns, null dereferences, and potential safety issues"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to Rust code file or directory"
                }
            },
            "required": ["path"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: CheckSafetyParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let path = PathBuf::from(&params.path);
        if !path.exists() {
            return Err(ToolError::InvalidParameters(format!(
                "Path does not exist: {}",
                params.path
            )));
        }

        let mut issues = if path.is_file() {
            self.check_file(&path)
        } else {
            self.check_directory(&path)
        };

        // Sort by severity (high first)
        issues.sort_by_key(|i| {
            match i.severity.as_str() {
                "high" => 0,
                "medium" => 1,
                _ => 2,
            }
        });

        let critical_count = issues.iter().filter(|i| i.severity == "high").count();
        let total_issues = issues.len();

        let result = CheckSafetyResult {
            issues,
            total_issues,
            critical_count,
        };

        Ok(serde_json::to_value(result)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Check safety of generated bindings".into(),
            input: json!({
                "path": "./generated-bindings/src"
            }),
            output: json!({
                "issues": [],
                "total_issues": 0,
                "critical_count": 0
            }),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = CheckSafetyTool::new();
        assert_eq!(tool.name(), "check_safety");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_parameters_schema() {
        let tool = CheckSafetyTool::new();
        let schema = tool.parameters_schema();
        assert_eq!(schema["type"], "object");
        assert!(schema["properties"]["path"].is_object());
    }
}
