use crate::{Tool, ToolResult};
use async_trait::async_trait;
use serde_json::{json, Value};

/// Generate usage examples for a wrapper crate
pub struct GenerateUsageExamplesTool;

impl GenerateUsageExamplesTool {
    pub fn new() -> Self {
        Self
    }
}

impl Default for GenerateUsageExamplesTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for GenerateUsageExamplesTool {
    fn name(&self) -> &str {
        "generate_usage_examples"
    }

    fn description(&self) -> &str {
        "Generate example code demonstrating how to use the safe wrapper crate. \
        Creates standalone examples in the examples/ directory showing common usage patterns."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "functions": {
                    "type": "array",
                    "description": "Functions to create examples for",
                    "items": {"type": "object"}
                },
                "example_type": {
                    "type": "string",
                    "enum": ["basic", "advanced", "comprehensive"],
                    "description": "Level of example detail"
                }
            }
        })
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Create example files showing library usage".to_string(),
            input: json!({"functions": []}),
            output: json!({"status": "examples_generated"}),
        }]
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let example_type = params["example_type"]
            .as_str()
            .unwrap_or("basic");

        let mut basic_example = String::new();
        basic_example.push_str("//! Basic usage example\n");
        basic_example.push_str("//!\n");
        basic_example.push_str("//! This example demonstrates the basic usage of the wrapper crate.\n\n");
        basic_example.push_str("use wrapper_crate::*;\n\n");
        basic_example.push_str("fn main() -> Result<(), Box<dyn std::error::Error>> {\n");
        basic_example.push_str("    // Initialize library\n");
        basic_example.push_str("    // Call library functions\n");
        basic_example.push_str("    // Handle errors appropriately\n");
        basic_example.push_str("    Ok(())\n");
        basic_example.push_str("}\n");

        let examples = vec![
            ("basic_usage.rs".to_string(), basic_example),
        ];

        Ok(json!({
            "examples": examples,
            "example_type": example_type,
            "example_count": 1,
            "status": "examples_generated"
        }))
    }
}
