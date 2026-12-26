//! Generate Cargo.toml for bindings crate
//!
//! Creates a complete Cargo.toml file with dependencies, metadata,
//! and build configuration.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub struct GenerateCargoTomlTool;

#[derive(Debug, Deserialize)]
struct GenerateCargoTomlParams {
    crate_name: String,
    version: String,
    description: String,
    #[serde(default)]
    dependencies: Vec<(String, String)>,
}

#[derive(Debug, Serialize)]
struct GenerateCargoTomlResult {
    success: bool,
    content: String,
}

impl GenerateCargoTomlTool {
    pub fn new() -> Self {
        Self
    }

    fn generate_toml(&self, params: &GenerateCargoTomlParams) -> String {
        let mut toml = format!(
            r#"[package]
name = "{}"
version = "{}"
edition = "2021"
description = "{}"
authors = ["bindings-generat"]

[lib]
name = "{}"

[dependencies]
"#,
            params.crate_name, params.version, params.description, params.crate_name
        );

        // Add dependencies
        for (name, version) in &params.dependencies {
            toml.push_str(&format!("{} = \"{}\"\n", name, version));
        }

        // Add default dependencies for FFI
        if !params
            .dependencies
            .iter()
            .any(|(n, _)| n == "libc")
        {
            toml.push_str("libc = \"0.2\"\n");
        }

        toml
    }
}

impl Default for GenerateCargoTomlTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for GenerateCargoTomlTool {
    fn name(&self) -> &str {
        "generate_cargo_toml"
    }

    fn description(&self) -> &str {
        "Generate a Cargo.toml manifest for the bindings crate with dependencies and metadata"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "crate_name": {
                    "type": "string",
                    "description": "Name of the crate"
                },
                "version": {
                    "type": "string",
                    "description": "Crate version (e.g., '0.1.0')"
                },
                "description": {
                    "type": "string",
                    "description": "Short description of the crate"
                },
                "dependencies": {
                    "type": "array",
                    "description": "List of [name, version] dependency pairs",
                    "items": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 2
                    }
                }
            },
            "required": ["crate_name", "version", "description"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: GenerateCargoTomlParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        if params.crate_name.is_empty() {
            return Err(ToolError::InvalidParameters(
                "crate_name cannot be empty".into(),
            ));
        }

        let content = self.generate_toml(&params);

        let result = GenerateCargoTomlResult {
            success: true,
            content,
        };

        Ok(serde_json::to_value(result)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Generate Cargo.toml for CUDA bindings".into(),
            input: json!({
                "crate_name": "cudnn-sys",
                "version": "0.1.0",
                "description": "CUDA cuDNN FFI bindings",
                "dependencies": [["cuda-sys", "0.1.0"]]
            }),
            output: json!({
                "success": true,
                "content": "[package]\nname = \"cudnn-sys\"\n..."
            }),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = GenerateCargoTomlTool::new();
        assert_eq!(tool.name(), "generate_cargo_toml");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_generate_toml() {
        let tool = GenerateCargoTomlTool::new();
        let params = GenerateCargoTomlParams {
            crate_name: "test-sys".to_string(),
            version: "0.1.0".to_string(),
            description: "Test bindings".to_string(),
            dependencies: vec![("libc".to_string(), "0.2".to_string())],
        };

        let toml = tool.generate_toml(&params);
        assert!(toml.contains("name = \"test-sys\""));
        assert!(toml.contains("version = \"0.1.0\""));
        assert!(toml.contains("[dependencies]"));
    }
}
