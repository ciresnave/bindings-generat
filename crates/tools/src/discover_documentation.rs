//! Discover documentation files in a directory tree

use crate::trait_def::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use enrichment::discover_library_files;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::PathBuf;

pub struct DiscoverDocumentationTool;

#[derive(Debug, Deserialize)]
struct DiscoverDocumentationParams {
    root_path: String,
}

#[derive(Debug, Serialize)]
struct DiscoverDocumentationResult {
    documentation_files: Vec<String>,
    example_files: Vec<String>,
    test_files: Vec<String>,
    total_files: usize,
}

impl DiscoverDocumentationTool {
    pub fn new() -> Self {
        Self
    }
}

impl Default for DiscoverDocumentationTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for DiscoverDocumentationTool {
    fn name(&self) -> &str {
        "discover_documentation"
    }

    fn description(&self) -> &str {
        "Discover documentation, examples, and test files in a library directory tree. \
         Finds README, docs folders, example code, and test suites to enrich context."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "root_path": {
                    "type": "string",
                    "description": "Root directory to search for documentation"
                }
            },
            "required": ["root_path"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: DiscoverDocumentationParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let root = PathBuf::from(&params.root_path);

        if !root.exists() {
            return Err(ToolError::InvalidParameters(format!(
                "Path does not exist: {}",
                params.root_path
            )));
        }

        // Discover files
        let library_files = discover_library_files(&root);

        // Convert to result format
        let doc_files: Vec<String> = library_files
            .documentation
            .iter()
            .map(|d| d.path.display().to_string())
            .collect();

        let example_files: Vec<String> = library_files
            .examples
            .iter()
            .map(|e| e.path.display().to_string())
            .collect();

        let test_files: Vec<String> = library_files
            .tests
            .iter()
            .map(|t| t.path.display().to_string())
            .collect();

        let total = doc_files.len() + example_files.len() + test_files.len();

        let result = DiscoverDocumentationResult {
            documentation_files: doc_files,
            example_files,
            test_files,
            total_files: total,
        };

        Ok(serde_json::to_value(result)?)
    }
}
