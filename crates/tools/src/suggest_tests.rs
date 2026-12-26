//! Suggest test cases for generated bindings
//!
//! Generates test case templates based on function signatures and patterns.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub struct SuggestTestsTool;

#[derive(Debug, Deserialize)]
struct SuggestTestsParams {
    function_name: String,
    #[serde(default)]
    has_error_return: bool,
    #[serde(default)]
    is_constructor: bool,
    #[serde(default)]
    #[allow(dead_code)]
    is_destructor: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct TestCase {
    name: String,
    description: String,
    test_type: String, // "basic", "error", "lifecycle", "edge_case"
    code_template: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct TestSuggestions {
    tests: Vec<TestCase>,
    total: usize,
}

impl SuggestTestsTool {
    pub fn new() -> Self {
        Self
    }

    fn suggest_basic_test(&self, function_name: &str) -> TestCase {
        TestCase {
            name: format!("test_{}_basic", function_name),
            description: format!("Basic functionality test for {}", function_name),
            test_type: "basic".to_string(),
            code_template: format!(
                r#"#[test]
fn test_{}_basic() {{
    // Call {} and verify basic behavior
    let result = {}();
    assert!(result.is_ok());
}}"#,
                function_name, function_name, function_name
            ),
        }
    }

    fn suggest_error_test(&self, function_name: &str) -> TestCase {
        TestCase {
            name: format!("test_{}_error_handling", function_name),
            description: format!("Error handling test for {}", function_name),
            test_type: "error".to_string(),
            code_template: format!(
                r#"#[test]
fn test_{}_error_handling() {{
    // Test error conditions for {}
    let result = {}(invalid_input);
    assert!(result.is_err());
}}"#,
                function_name, function_name, function_name
            ),
        }
    }

    fn suggest_lifecycle_test(&self, function_name: &str) -> TestCase {
        TestCase {
            name: format!("test_{}_lifecycle", function_name),
            description: format!("Lifecycle test for {}", function_name),
            test_type: "lifecycle".to_string(),
            code_template: format!(
                r#"#[test]
fn test_{}_lifecycle() {{
    // Test creation and destruction
    let handle = {}().unwrap();
    // Use handle...
    drop(handle); // Explicit drop
}}"#,
                function_name, function_name
            ),
        }
    }

    fn suggest_edge_case_test(&self, function_name: &str) -> TestCase {
        TestCase {
            name: format!("test_{}_edge_cases", function_name),
            description: format!("Edge case tests for {}", function_name),
            test_type: "edge_case".to_string(),
            code_template: format!(
                r#"#[test]
fn test_{}_edge_cases() {{
    // Test edge cases: null, zero, max values
    // Add specific edge case tests
}}"#,
                function_name
            ),
        }
    }
}

impl Default for SuggestTestsTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for SuggestTestsTool {
    fn name(&self) -> &str {
        "suggest_tests"
    }

    fn description(&self) -> &str {
        "Suggest test cases for generated bindings based on function signatures and patterns"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "function_name": {
                    "type": "string",
                    "description": "Name of the function to generate tests for"
                },
                "has_error_return": {
                    "type": "boolean",
                    "description": "Whether the function returns an error code",
                    "default": false
                },
                "is_constructor": {
                    "type": "boolean",
                    "description": "Whether the function is a constructor/creator",
                    "default": false
                },
                "is_destructor": {
                    "type": "boolean",
                    "description": "Whether the function is a destructor",
                    "default": false
                }
            },
            "required": ["function_name"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: SuggestTestsParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let mut tests = Vec::new();

        // Always suggest basic test
        tests.push(self.suggest_basic_test(&params.function_name));

        // Add error handling test if function has error return
        if params.has_error_return {
            tests.push(self.suggest_error_test(&params.function_name));
        }

        // Add lifecycle test for constructors
        if params.is_constructor {
            tests.push(self.suggest_lifecycle_test(&params.function_name));
        }

        // Always suggest edge case tests
        tests.push(self.suggest_edge_case_test(&params.function_name));

        let total = tests.len();

        let result = TestSuggestions { tests, total };

        Ok(serde_json::to_value(result)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![
            crate::trait_def::ToolExample {
                description: "Suggest tests for a constructor function".into(),
                input: json!({
                    "function_name": "cudnn_create",
                    "has_error_return": true,
                    "is_constructor": true
                }),
                output: json!({
                    "tests": [],
                    "total": 4
                }),
            },
            crate::trait_def::ToolExample {
                description: "Suggest tests for a regular function".into(),
                input: json!({
                    "function_name": "cudnn_set_tensor",
                    "has_error_return": true
                }),
                output: json!({
                    "tests": [],
                    "total": 3
                }),
            },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = SuggestTestsTool::new();
        assert_eq!(tool.name(), "suggest_tests");
        assert!(!tool.description().is_empty());
        assert_eq!(tool.examples().len(), 2);
    }

    #[tokio::test]
    async fn test_basic_function() {
        let tool = SuggestTestsTool::new();
        let params = json!({
            "function_name": "test_func"
        });

        let result = tool.execute(params).await.unwrap();
        let suggestions: TestSuggestions = serde_json::from_value(result).unwrap();

        assert_eq!(suggestions.total, 2); // basic + edge_case
        assert!(suggestions.tests.iter().any(|t| t.test_type == "basic"));
    }

    #[tokio::test]
    async fn test_constructor_function() {
        let tool = SuggestTestsTool::new();
        let params = json!({
            "function_name": "create_handle",
            "has_error_return": true,
            "is_constructor": true
        });

        let result = tool.execute(params).await.unwrap();
        let suggestions: TestSuggestions = serde_json::from_value(result).unwrap();

        assert_eq!(suggestions.total, 4); // basic + error + lifecycle + edge_case
        assert!(suggestions.tests.iter().any(|t| t.test_type == "lifecycle"));
    }
}
