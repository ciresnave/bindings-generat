//! Query the library database for bindings information
//!
//! Searches the database for existing bindings, versions, and metadata
//! about C/C++ libraries.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub struct QueryLibraryDbTool;

#[derive(Debug, Deserialize)]
struct QueryLibraryDbParams {
    library_name: String,
    #[serde(default)]
    #[allow(dead_code)]
    query_type: Option<String>, // "exists", "versions", "metadata"
}

#[derive(Debug, Serialize)]
struct LibraryRecord {
    name: String,
    versions: Vec<String>,
    has_bindings: bool,
    last_updated: String,
    popularity: i32,
}

#[derive(Debug, Serialize)]
struct QueryLibraryDbResult {
    found: bool,
    record: Option<LibraryRecord>,
    similar_libraries: Vec<String>,
}

impl QueryLibraryDbTool {
    pub fn new() -> Self {
        Self
    }

    fn mock_query(&self, library_name: &str) -> Option<LibraryRecord> {
        // Mock implementation - in production this would query actual database
        let known_libraries = vec![
            ("cuda", vec!["11.0", "12.0", "12.4"]),
            ("cudnn", vec!["8.0", "9.0"]),
            ("openssl", vec!["1.1", "3.0", "3.1"]),
            ("zlib", vec!["1.2.11", "1.3"]),
        ];

        for (name, versions) in known_libraries {
            if name == library_name.to_lowercase() {
                return Some(LibraryRecord {
                    name: name.to_string(),
                    versions: versions.iter().map(|s| s.to_string()).collect(),
                    has_bindings: true,
                    last_updated: "2025-12-25".to_string(),
                    popularity: 85,
                });
            }
        }

        None
    }

    fn find_similar(&self, library_name: &str) -> Vec<String> {
        let all_libraries = vec![
            "cuda",
            "cudnn",
            "openssl",
            "zlib",
            "jpeg",
            "png",
            "boost",
            "opengl",
            "glfw",
            "sdl2",
            "vulkan",
            "tensorflow",
            "pytorch",
        ];

        all_libraries
            .iter()
            .filter(|lib| {
                let lower = lib.to_lowercase();
                let query_lower = library_name.to_lowercase();
                lower.contains(&query_lower) || query_lower.contains(&lower)
            })
            .map(|s| s.to_string())
            .collect()
    }
}

impl Default for QueryLibraryDbTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for QueryLibraryDbTool {
    fn name(&self) -> &str {
        "query_library_db"
    }

    fn description(&self) -> &str {
        "Query the library database for existing bindings and version information"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "library_name": {
                    "type": "string",
                    "description": "Name of the library to query"
                },
                "query_type": {
                    "type": "string",
                    "enum": ["exists", "versions", "metadata"],
                    "description": "Type of query to perform"
                }
            },
            "required": ["library_name"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: QueryLibraryDbParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let record = self.mock_query(&params.library_name);
        let similar = self.find_similar(&params.library_name);

        let result = QueryLibraryDbResult {
            found: record.is_some(),
            record,
            similar_libraries: similar,
        };

        Ok(serde_json::to_value(result).map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Query database for CUDA library bindings".into(),
            input: json!({
                "library_name": "cuda",
                "query_type": Some("versions")
            }),
            output: json!({
                "found": true,
                "record": {
                    "name": "cuda",
                    "versions": ["11.0", "12.0"],
                    "has_bindings": true,
                    "last_updated": "2025-12-25",
                    "popularity": 85
                },
                "similar_libraries": []
            }),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = QueryLibraryDbTool::new();
        assert_eq!(tool.name(), "query_library_db");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_find_similar() {
        let tool = QueryLibraryDbTool::new();
        let similar = tool.find_similar("cuda");
        assert!(similar.iter().any(|s| s.contains("cuda")));
    }
}
