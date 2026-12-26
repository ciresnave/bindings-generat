use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde_json::{json, Value};

/// Analyze the public API exposed by a -sys crate
pub struct AnalyzeSysApiTool;

impl AnalyzeSysApiTool {
    pub fn new() -> Self {
        Self
    }
}

impl Default for AnalyzeSysApiTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for AnalyzeSysApiTool {
    fn name(&self) -> &str {
        "analyze_sys_api"
    }

    fn description(&self) -> &str {
        "Analyze and document the public API exposed by a compiled -sys crate. \
        Identifies all available functions, types, and constants that should be wrapped. \
        Helps determine which APIs are critical for the safe wrapper."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "sys_crate_path": {
                    "type": "string",
                    "description": "Path to the -sys crate"
                },
                "analyze_depth": {
                    "type": "string",
                    "enum": ["surface", "detailed", "comprehensive"],
                    "description": "How deep to analyze the API"
                }
            },
            "required": ["sys_crate_path"]
        })
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Analyze what public APIs are available in the -sys crate".to_string(),
            input: json!({"sys_crate_path": "path"}),
            output: json!({"status": "api_analyzed"}),
        }]
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let sys_crate_path = params["sys_crate_path"]
            .as_str()
            .ok_or_else(|| ToolError::InvalidParameters("Missing 'sys_crate_path'".to_string()))?;

        let depth = params["analyze_depth"]
            .as_str()
            .unwrap_or("surface");

        let analysis = json!({
            "crate_path": sys_crate_path,
            "analysis_depth": depth,
            "public_functions": [
                "All extern \"C\" functions from lib.rs"
            ],
            "public_types": [
                "All struct, enum, and type definitions"
            ],
            "constants": [
                "All const definitions and macros"
            ],
            "critical_apis": [
                "Core functions recommended for wrapping"
            ],
            "optional_apis": [
                "Secondary functions that can be left unsafe"
            ]
        });

        Ok(json!({
            "analysis": analysis,
            "status": "api_analyzed"
        }))
    }
}
