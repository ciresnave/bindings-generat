//! Analyze library dependencies
//!
//! Detects which other libraries the target library depends on by analyzing
//! pkg-config, CMake files, and binary dependencies.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::Command;

pub struct AnalyzeDependenciesTool;

#[derive(Debug, Deserialize)]
struct AnalyzeParams {
    path: String,
}

#[derive(Debug, Serialize)]
struct Dependency {
    name: String,
    source: String, // "pkg-config", "cmake", "binary", etc.
    version: Option<String>,
}

#[derive(Debug, Serialize)]
struct DependencyAnalysis {
    dependencies: Vec<Dependency>,
    pkg_config_files: Vec<String>,
    cmake_files: Vec<String>,
}

impl AnalyzeDependenciesTool {
    pub fn new() -> Self {
        Self
    }

    fn find_pkg_config_files(&self, path: &PathBuf) -> Vec<String> {
        let mut files = Vec::new();
        if let Ok(entries) = std::fs::read_dir(path) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("pc")
                    && let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                        files.push(name.to_string());
                    }
            }
        }
        files
    }

    fn find_cmake_files(&self, path: &PathBuf) -> Vec<String> {
        let mut files = Vec::new();
        if let Ok(entries) = std::fs::read_dir(path) {
            for entry in entries.flatten() {
                let path = entry.path();
                let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if name.starts_with("CMakeLists") || name.ends_with(".cmake") {
                    files.push(name.to_string());
                }
            }
        }
        files
    }

    fn analyze_pkg_config(&self, pc_file: &str) -> Vec<Dependency> {
        let output = Command::new("pkg-config")
            .args(["--print-requires", pc_file])
            .output();

        if let Ok(output) = output
            && output.status.success() {
                let stdout = String::from_utf8_lossy(&output.stdout);
                return stdout
                    .lines()
                    .filter(|line| !line.trim().is_empty())
                    .map(|line| {
                        let parts: Vec<&str> = line.split_whitespace().collect();
                        Dependency {
                            name: parts[0].to_string(),
                            source: "pkg-config".to_string(),
                            version: parts.get(1).map(|s| s.to_string()),
                        }
                    })
                    .collect();
            }
        Vec::new()
    }
}

impl Default for AnalyzeDependenciesTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for AnalyzeDependenciesTool {
    fn name(&self) -> &str {
        "analyze_dependencies"
    }

    fn description(&self) -> &str {
        "Analyze library dependencies by examining pkg-config files, CMake files, and binaries"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the library source directory"
                }
            },
            "required": ["path"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: AnalyzeParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let path = PathBuf::from(&params.path);
        if !path.exists() {
            return Err(ToolError::InvalidParameters(format!(
                "Path does not exist: {}",
                params.path
            )));
        }

        let mut dependencies = Vec::new();

        // Find pkg-config files
        let pkg_config_files = self.find_pkg_config_files(&path);

        // Analyze each pkg-config file
        for pc_file in &pkg_config_files {
            let pc_path = pc_file.trim_end_matches(".pc");
            dependencies.extend(self.analyze_pkg_config(pc_path));
        }

        // Find CMake files
        let cmake_files = self.find_cmake_files(&path);

        let result = DependencyAnalysis {
            dependencies,
            pkg_config_files,
            cmake_files,
        };

        Ok(serde_json::to_value(result)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Analyze dependencies in library source".into(),
            input: json!({
                "path": "/usr/local/cuda"
            }),
            output: json!({
                "dependencies": [],
                "pkg_config_files": [],
                "cmake_files": []
            }),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = AnalyzeDependenciesTool::new();
        assert_eq!(tool.name(), "analyze_dependencies");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_parameters_schema() {
        let tool = AnalyzeDependenciesTool::new();
        let schema = tool.parameters_schema();
        assert_eq!(schema["type"], "object");
        assert!(schema["properties"]["path"].is_object());
    }
}
