//! Search for usage examples in code repositories
//!
//! Finds example code, test files, and documentation that demonstrate
//! how to use library functions.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;

pub struct SearchExamplesTool;

#[derive(Debug, Deserialize)]
struct SearchExamplesParams {
    path: String,
    #[serde(default)]
    max_results: Option<usize>,
}

#[derive(Debug, Serialize, Clone)]
struct Example {
    path: String,
    filename: String,
    category: String, // "example", "test", "documentation"
}

#[derive(Debug, Serialize)]
struct SearchExamplesResult {
    examples: Vec<Example>,
    total: usize,
}

impl SearchExamplesTool {
    pub fn new() -> Self {
        Self
    }

    fn is_example_file(filename: &str) -> bool {
        let lower = filename.to_lowercase();
        lower.contains("example")
            || lower.contains("sample")
            || lower.contains("demo")
            || lower.starts_with("main.")
    }

    fn is_test_file(filename: &str) -> bool {
        let lower = filename.to_lowercase();
        lower.contains("test") || lower.ends_with("_test.c") || lower.ends_with("_test.cpp")
    }

    fn is_doc_file(filename: &str) -> bool {
        let lower = filename.to_lowercase();
        lower.ends_with(".md") || lower.ends_with(".txt") || lower.ends_with(".rst")
    }

    fn categorize(filename: &str) -> Option<String> {
        if Self::is_example_file(filename) {
            Some("example".to_string())
        } else if Self::is_test_file(filename) {
            Some("test".to_string())
        } else if Self::is_doc_file(filename) {
            Some("documentation".to_string())
        } else {
            None
        }
    }

    fn search_recursive(&self, dir: &PathBuf, max_results: usize) -> Vec<Example> {
        let mut examples = Vec::new();

        if examples.len() >= max_results {
            return examples;
        }

        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                if examples.len() >= max_results {
                    break;
                }

                let path = entry.path();

                if path.is_dir() {
                    // Skip common unneeded directories
                    if let Some(name) = path.file_name().and_then(|n| n.to_str())
                        && matches!(name, ".git" | "target" | "build" | "node_modules") {
                            continue;
                        }
                    examples.extend(self.search_recursive(&path, max_results - examples.len()));
                } else if let Some(filename) = path.file_name().and_then(|n| n.to_str())
                    && let Some(category) = Self::categorize(filename) {
                        examples.push(Example {
                            path: path.to_string_lossy().to_string(),
                            filename: filename.to_string(),
                            category,
                        });
                    }
            }
        }

        examples
    }
}

impl Default for SearchExamplesTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for SearchExamplesTool {
    fn name(&self) -> &str {
        "search_examples"
    }

    fn description(&self) -> &str {
        "Find usage examples, test files, and documentation in a code repository"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Root directory to search"
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results to return",
                    "default": 50
                }
            },
            "required": ["path"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: SearchExamplesParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let path = PathBuf::from(&params.path);
        if !path.exists() {
            return Err(ToolError::InvalidParameters(format!(
                "Path does not exist: {}",
                params.path
            )));
        }

        let max_results = params.max_results.unwrap_or(50);
        let mut examples = self.search_recursive(&path, max_results);

        // Sort by category (examples first, then tests, then docs)
        examples.sort_by(|a, b| {
            let order = |cat: &str| match cat {
                "example" => 0,
                "test" => 1,
                "documentation" => 2,
                _ => 3,
            };
            order(&a.category)
                .cmp(&order(&b.category))
                .then_with(|| a.filename.cmp(&b.filename))
        });

        let total = examples.len();

        let result = SearchExamplesResult { examples, total };

        Ok(serde_json::to_value(result)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Search for examples in library source".into(),
            input: json!({
                "path": "./library-src",
                "max_results": 20
            }),
            output: json!({
                "examples": [],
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
        let tool = SearchExamplesTool::new();
        assert_eq!(tool.name(), "search_examples");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_categorize_example() {
        assert_eq!(
            SearchExamplesTool::categorize("example_cuda.c"),
            Some("example".to_string())
        );
        assert_eq!(
            SearchExamplesTool::categorize("test_api.cpp"),
            Some("test".to_string())
        );
        assert_eq!(
            SearchExamplesTool::categorize("README.md"),
            Some("documentation".to_string())
        );
    }

    #[test]
    fn test_is_example_file() {
        assert!(SearchExamplesTool::is_example_file("example_usage.c"));
        assert!(SearchExamplesTool::is_example_file("demo.cpp"));
        assert!(!SearchExamplesTool::is_example_file("util.c"));
    }
}
