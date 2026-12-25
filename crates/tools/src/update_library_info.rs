//! Update library metadata in the database
//!
//! Adds or updates library information such as versions, bindings status,
//! and metadata for future reference.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub struct UpdateLibraryInfoTool;

#[derive(Debug, Deserialize)]
struct UpdateLibraryInfoParams {
    library_name: String,
    version: String,
    #[serde(default)]
    has_bindings: bool,
}

#[derive(Debug, Serialize)]
struct UpdateResult {
    success: bool,
    message: String,
    updated_fields: Vec<String>,
}

impl UpdateLibraryInfoTool {
    pub fn new() -> Self {
        Self
    }
}

impl Default for UpdateLibraryInfoTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for UpdateLibraryInfoTool {
    fn name(&self) -> &str {
        "update_library_info"
    }

    fn description(&self) -> &str {
        "Update library metadata in the database after generating bindings"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "library_name": {
                    "type": "string",
                    "description": "Name of the library to update"
                },
                "version": {
                    "type": "string",
                    "description": "Version of the library"
                },
                "has_bindings": {
                    "type": "boolean",
                    "description": "Whether bindings have been generated",
                    "default": true
                }
            },
            "required": ["library_name", "version"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: UpdateLibraryInfoParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        // Mock implementation - in production would update actual database
        let mut updated_fields = vec!["version".to_string()];
        
        if params.has_bindings {
            updated_fields.push("has_bindings".to_string());
        }

        updated_fields.push("last_updated".to_string());

        let result = UpdateResult {
            success: true,
            message: format!(
                "Successfully updated {} v{}",
                params.library_name, params.version
            ),
            updated_fields,
        };

        Ok(serde_json::to_value(result)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Update CUDA bindings metadata".into(),
            input: json!({
                "library_name": "cuda",
                "version": "12.4",
                "has_bindings": true
            }),
            output: json!({
                "success": true,
                "message": "Successfully updated cuda v12.4",
                "updated_fields": ["version", "has_bindings", "last_updated"]
            }),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = UpdateLibraryInfoTool::new();
        assert_eq!(tool.name(), "update_library_info");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_parameters_schema() {
        let tool = UpdateLibraryInfoTool::new();
        let schema = tool.parameters_schema();
        assert_eq!(schema["type"], "object");
        assert!(schema["properties"]["library_name"].is_object());
    }
}
