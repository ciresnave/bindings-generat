//! Scan repository for library metadata
//!
//! Searches git/svn repositories for version information, configurations,
//! and other relevant metadata.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;

pub struct ScanRepositoryTool;

#[derive(Debug, Deserialize)]
struct ScanRepositoryParams {
    path: String,
    #[serde(default)]
    #[allow(dead_code)]
    vcs_type: Option<String>, // "git", "svn", "hg", "auto"
}

#[derive(Debug, Serialize)]
struct RepositoryMetadata {
    vcs_type: String,
    has_version_file: bool,
    has_changelog: bool,
    has_cmake: bool,
    has_autoconf: bool,
    latest_tag: Option<String>,
}

#[derive(Debug, Serialize)]
struct ScanRepositoryResult {
    found_repo: bool,
    metadata: Option<RepositoryMetadata>,
}

impl ScanRepositoryTool {
    pub fn new() -> Self {
        Self
    }

    fn detect_vcs_type(path: &std::path::Path) -> Option<String> {
        if path.join(".git").exists() {
            Some("git".to_string())
        } else if path.join(".svn").exists() {
            Some("svn".to_string())
        } else if path.join(".hg").exists() {
            Some("hg".to_string())
        } else {
            None
        }
    }

    fn scan_directory(path: &std::path::Path) -> Option<RepositoryMetadata> {
        let vcs_type = Self::detect_vcs_type(path)?;

        let has_version_file = path.join("version.txt").exists()
            || path.join("VERSION").exists()
            || path.join("VERSION.txt").exists();

        let has_changelog = path.join("CHANGELOG.md").exists()
            || path.join("CHANGELOG.txt").exists()
            || path.join("ChangeLog").exists()
            || path.join("NEWS").exists();

        let has_cmake = path.join("CMakeLists.txt").exists();

        let has_autoconf =
            path.join("configure.ac").exists() || path.join("configure.in").exists();

        Some(RepositoryMetadata {
            vcs_type,
            has_version_file,
            has_changelog,
            has_cmake,
            has_autoconf,
            latest_tag: None, // Would be extracted from git/svn
        })
    }
}

impl Default for ScanRepositoryTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for ScanRepositoryTool {
    fn name(&self) -> &str {
        "scan_repository"
    }

    fn description(&self) -> &str {
        "Scan a code repository for version information and build configuration metadata"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the repository"
                },
                "vcs_type": {
                    "type": "string",
                    "enum": ["git", "svn", "hg", "auto"],
                    "description": "Version control system type"
                }
            },
            "required": ["path"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: ScanRepositoryParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let path = PathBuf::from(&params.path);
        if !path.exists() {
            return Err(ToolError::InvalidParameters(format!(
                "Path does not exist: {}",
                params.path
            )));
        }

        let metadata = Self::scan_directory(&path);

        let result = ScanRepositoryResult {
            found_repo: metadata.is_some(),
            metadata,
        };

        Ok(serde_json::to_value(result)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Scan CUDA repository for metadata".into(),
            input: json!({
                "path": "/path/to/cuda-repo",
                "vcs_type": Some("git")
            }),
            output: json!({
                "found_repo": true,
                "metadata": {
                    "vcs_type": "git",
                    "has_version_file": true,
                    "has_changelog": true,
                    "has_cmake": true,
                    "has_autoconf": false,
                    "latest_tag": Some("v12.4.0")
                }
            }),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = ScanRepositoryTool::new();
        assert_eq!(tool.name(), "scan_repository");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_parameters_schema() {
        let tool = ScanRepositoryTool::new();
        let schema = tool.parameters_schema();
        assert_eq!(schema["type"], "object");
        assert!(schema["properties"]["path"].is_object());
    }
}
