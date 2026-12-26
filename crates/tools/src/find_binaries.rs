//! Find compiled binary libraries (.so, .dll, .a, .lib, .dylib)
//!
//! Locates pre-built library files in standard installation directories
//! and other common locations.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;

pub struct FindBinariesTool;

#[derive(Debug, Deserialize)]
struct FindBinariesParams {
    path: String,
    #[serde(default)]
    library_name: Option<String>,
}

#[derive(Debug, Serialize, Clone)]
struct BinaryInfo {
    path: String,
    filename: String,
    lib_type: String, // "static", "dynamic", "object"
}

#[derive(Debug, Serialize)]
struct FindBinariesResult {
    binaries: Vec<BinaryInfo>,
    total: usize,
}

impl FindBinariesTool {
    pub fn new() -> Self {
        Self
    }

    fn is_library_file(filename: &str) -> bool {
        let lower = filename.to_lowercase();
        lower.ends_with(".so")
            || lower.ends_with(".dll")
            || lower.ends_with(".dylib")
            || lower.ends_with(".a")
            || lower.ends_with(".lib")
            || lower.ends_with(".o")
    }

    fn classify_library(filename: &str) -> String {
        let lower = filename.to_lowercase();
        if lower.ends_with(".a") || lower.ends_with(".lib") {
            "static".to_string()
        } else if lower.ends_with(".o") {
            "object".to_string()
        } else {
            "dynamic".to_string()
        }
    }

    fn search_recursive(&self, dir: &PathBuf) -> Vec<BinaryInfo> {
        let mut binaries = Vec::new();

        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();

                if path.is_dir() {
                    if let Some(name) = path.file_name().and_then(|n| n.to_str())
                        && !matches!(name, ".git" | "target" | "build" | "node_modules") {
                            binaries.extend(self.search_recursive(&path));
                        }
                } else if let Some(filename) = path.file_name().and_then(|n| n.to_str())
                    && Self::is_library_file(filename) {
                        binaries.push(BinaryInfo {
                            path: path.to_string_lossy().to_string(),
                            filename: filename.to_string(),
                            lib_type: Self::classify_library(filename),
                        });
                    }
            }
        }

        binaries
    }
}

impl Default for FindBinariesTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for FindBinariesTool {
    fn name(&self) -> &str {
        "find_binaries"
    }

    fn description(&self) -> &str {
        "Find compiled library files (.so, .dll, .a, .lib, .dylib) in directory tree"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Root directory to search"
                },
                "library_name": {
                    "type": "string",
                    "description": "Optional specific library name to find"
                }
            },
            "required": ["path"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: FindBinariesParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let path = PathBuf::from(&params.path);
        if !path.exists() {
            return Err(ToolError::InvalidParameters(format!(
                "Path does not exist: {}",
                params.path
            )));
        }

        let mut binaries = self.search_recursive(&path);

        // Filter by library name if specified
        if let Some(name) = &params.library_name {
            binaries.retain(|b| b.filename.contains(name));
        }

        // Sort by library type (static first, then dynamic, then object)
        binaries.sort_by_key(|b| {
            match b.lib_type.as_str() {
                "static" => 0,
                "dynamic" => 1,
                _ => 2,
            }
        });

        let total = binaries.len();

        let result = FindBinariesResult { binaries, total };

        Ok(serde_json::to_value(result)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Find CUDA libraries in installation".into(),
            input: json!({
                "path": "/usr/local/cuda/lib64",
                "library_name": Some("cudnn")
            }),
            output: json!({
                "binaries": [],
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
        let tool = FindBinariesTool::new();
        assert_eq!(tool.name(), "find_binaries");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_is_library_file() {
        assert!(FindBinariesTool::is_library_file("libcuda.so"));
        assert!(FindBinariesTool::is_library_file("cuda.dll"));
        assert!(FindBinariesTool::is_library_file("libcuda.a"));
        assert!(!FindBinariesTool::is_library_file("main.c"));
    }

    #[test]
    fn test_classify_library() {
        assert_eq!(FindBinariesTool::classify_library("libcuda.a"), "static");
        assert_eq!(FindBinariesTool::classify_library("cuda.so"), "dynamic");
        assert_eq!(FindBinariesTool::classify_library("obj.o"), "object");
    }
}
