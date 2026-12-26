//! Tool for analyzing and splitting generated crates into sub-crates

use crate::trait_def::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde_json::{Value, json};

pub struct SplitCratesTool;

impl SplitCratesTool {
    pub fn new() -> Self {
        Self
    }
}

impl Default for SplitCratesTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for SplitCratesTool {
    fn name(&self) -> &str {
        "split_crates"
    }

    fn description(&self) -> &str {
        "Analyze module dependencies and split large crates into smaller, focused sub-crates. \
         Uses graph algorithms to detect independent modules and strongly connected components."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "source_directory": {
                    "type": "string",
                    "description": "Path to the source directory containing Rust modules to analyze"
                },
                "min_module_size": {
                    "type": "integer",
                    "description": "Minimum number of lines for a sub-crate to be created (default: 5000)",
                    "default": 5000
                }
            },
            "required": ["source_directory"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let source_dir = params["source_directory"].as_str().ok_or_else(|| {
            ToolError::InvalidParameters("source_directory must be a string".into())
        })?;

        let min_size = params["min_module_size"].as_u64().unwrap_or(5000) as usize;

        // Build dependency graph
        let graph = crate_splitter::DependencyGraph::from_directory(source_dir).map_err(|e| {
            ToolError::ExecutionFailed(format!("Failed to build dependency graph: {}", e))
        })?;

        // Analyze and generate splits
        let splits = crate_splitter::analyze_and_split(&graph, min_size)
            .map_err(|e| ToolError::ExecutionFailed(format!("Failed to analyze splits: {}", e)))?;

        // Format results
        let results: Vec<Value> = splits
            .iter()
            .map(|split| {
                json!({
                    "name": split.name,
                    "modules": split.modules,
                    "quality_score": split.quality_score,
                    "cargo_toml": split.cargo_toml,
                    "lib_rs_preview": split.lib_rs.lines().take(20).collect::<Vec<_>>().join("\n")
                })
            })
            .collect();

        Ok(json!({
            "status": "success",
            "total_modules": graph.modules().len(),
            "suggested_splits": splits.len(),
            "splits": results
        }))
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![
            crate::trait_def::ToolExample {
                description: "Analyze a generated bindings crate".into(),
                input: json!({
                    "source_directory": "./bindings-output/src",
                    "min_module_size": 5000
                }),
                output: json!({
                    "status": "success",
                    "suggested_splits": 2
                }),
            },
            crate::trait_def::ToolExample {
                description: "Find sub-crate opportunities with lower threshold".into(),
                input: json!({
                    "source_directory": "./my-wrapper/src",
                    "min_module_size": 2000
                }),
                output: json!({
                    "status": "success",
                    "suggested_splits": 3
                }),
            },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_split_crates_tool() {
        let tool = SplitCratesTool::new();
        assert_eq!(tool.name(), "split_crates");
        assert!(!tool.description().is_empty());
    }

    #[test]
    fn test_tool_metadata() {
        let tool = SplitCratesTool::new();
        assert_eq!(tool.name(), "split_crates");
        assert!(!tool.description().is_empty());

        let schema = tool.parameters_schema();
        assert!(schema["properties"]["source_directory"].is_object());
    }
}
