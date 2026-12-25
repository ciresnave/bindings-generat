use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde_json::{json, Value};

/// Generate raw FFI bindings from parsed C headers
pub struct GenerateBindingsTool;

impl GenerateBindingsTool {
    pub fn new() -> Self {
        Self
    }
}

impl Default for GenerateBindingsTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for GenerateBindingsTool {
    fn name(&self) -> &str {
        "generate_bindings"
    }

    fn description(&self) -> &str {
        "Generate raw FFI declarations (extern \"C\" functions and types) from parsed C headers. \
        This creates the minimal unsafe bindings that map directly to C APIs without any safety abstractions. \
        Output is suitable for the -sys crate."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "functions": {
                    "type": "array",
                    "description": "List of function signatures to wrap",
                    "items": {"type": "object"}
                },
                "types": {
                    "type": "array",
                    "description": "List of C types to map to Rust",
                    "items": {"type": "object"}
                },
                "constants": {
                    "type": "array",
                    "description": "Constants and defines to include",
                    "items": {"type": "object"}
                }
            },
            "required": ["functions"]
        })
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Generate bindings for C functions".to_string(),
            input: json!({"functions": []}),
            output: json!({"bindings": "", "status": "bindings_generated"}),
        }]
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let functions = params["functions"]
            .as_array()
            .ok_or_else(|| ToolError::InvalidParameters("Missing 'functions' array".to_string()))?;

        let mut bindings = String::new();
        bindings.push_str("// Raw FFI bindings - auto-generated\n");
        bindings.push_str("// This file contains unsafe extern \"C\" declarations\n\n");

        // Generate extern "C" block
        bindings.push_str("extern \"C\" {\n");

        for func in functions {
            let name = func["name"]
                .as_str()
                .unwrap_or("unknown_function");
            let return_type = func["return_type"]
                .as_str()
                .unwrap_or("c_int");
            let params = func["parameters"]
                .as_array()
                .map(|p| {
                    p.iter()
                        .filter_map(|param| {
                            let param_name = param["name"].as_str()?;
                            let param_type = param["type"].as_str().unwrap_or("c_int");
                            Some(format!("{}: {}", param_name, param_type))
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();

            bindings.push_str(&format!(
                "    pub fn {}({}) -> {};\n",
                name, params, return_type
            ));
        }

        bindings.push_str("}\n");

        Ok(json!({
            "bindings": bindings,
            "function_count": functions.len(),
            "status": "bindings_generated"
        }))
    }
}
