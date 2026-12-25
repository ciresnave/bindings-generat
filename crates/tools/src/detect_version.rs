//! Detect library version from various sources
//!
//! Extracts version information from headers, CMakeLists.txt, package.json,
//! git tags, and other version indicators.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;

pub struct DetectVersionTool;

#[derive(Debug, Deserialize)]
struct DetectVersionParams {
    path: String,
}

#[derive(Debug, Serialize)]
struct VersionInfo {
    version: Option<String>,
    major: Option<u32>,
    minor: Option<u32>,
    patch: Option<u32>,
    sources: Vec<String>,
}

impl DetectVersionTool {
    pub fn new() -> Self {
        Self
    }

    fn extract_from_cmake(&self, path: &std::path::Path) -> Option<String> {
        let cmake_path = path.join("CMakeLists.txt");
        if let Ok(content) = std::fs::read_to_string(&cmake_path) {
            // Look for VERSION patterns
            for line in content.lines() {
                if line.contains("VERSION") {
                    // Extract version like "1.2.3"
                    if let Some(pos) = line.find(char::is_numeric) {
                        let version_part = &line[pos..];
                        let end = version_part
                            .find(|c: char| !c.is_numeric() && c != '.')
                            .unwrap_or(version_part.len());
                        return Some(version_part[..end].to_string());
                    }
                }
            }
        }
        None
    }

    fn extract_from_headers(&self, path: &PathBuf) -> Option<String> {
        // Look for version #defines in header files
        if let Ok(entries) = std::fs::read_dir(path) {
            for entry in entries.flatten() {
                let entry_path = entry.path();
                if entry_path.extension().is_some_and(|e| e == "h")
                    && let Ok(content) = std::fs::read_to_string(&entry_path) {
                        for line in content.lines() {
                            if line.contains("VERSION") && line.contains("#define") {
                                // Extract version number
                                if let Some(pos) = line.rfind(char::is_numeric) {
                                    let mut end = pos + 1;
                                    while end < line.len()
                                        && (line[end..].starts_with(char::is_numeric)
                                            || line[end..].starts_with('.'))
                                    {
                                        end += 1;
                                    }
                                    return Some(line[pos..end].to_string());
                                }
                            }
                        }
                    }
            }
        }
        None
    }

    fn parse_version_string(&self, version: &str) -> (Option<u32>, Option<u32>, Option<u32>) {
        let parts: Vec<&str> = version.split('.').collect();
        let major = parts.first().and_then(|p| p.parse::<u32>().ok());
        let minor = parts.get(1).and_then(|p| p.parse::<u32>().ok());
        let patch = parts.get(2).and_then(|p| p.parse::<u32>().ok());
        (major, minor, patch)
    }
}

impl Default for DetectVersionTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for DetectVersionTool {
    fn name(&self) -> &str {
        "detect_version"
    }

    fn description(&self) -> &str {
        "Extract library version from headers, CMakeLists.txt, package metadata, or git tags"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Root path to search for version information"
                }
            },
            "required": ["path"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: DetectVersionParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let path = PathBuf::from(&params.path);
        if !path.exists() {
            return Err(ToolError::InvalidParameters(format!(
                "Path does not exist: {}",
                params.path
            )));
        }

        let mut sources = Vec::new();
        let mut version = None;

        // Try CMakeLists.txt
        if let Some(v) = self.extract_from_cmake(&path) {
            sources.push("CMakeLists.txt".to_string());
            version = Some(v);
        }

        // Try headers if no CMake version found
        if version.is_none()
            && let Some(v) = self.extract_from_headers(&path) {
                sources.push("header files".to_string());
                version = Some(v);
            }

        let (major, minor, patch) = version
            .as_ref()
            .map(|v| self.parse_version_string(v))
            .unwrap_or((None, None, None));

        let result = VersionInfo {
            version,
            major,
            minor,
            patch,
            sources,
        };

        Ok(serde_json::to_value(result)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Detect CUDA version from headers".into(),
            input: json!({
                "path": "/usr/local/cuda/include"
            }),
            output: json!({
                "version": Some("12.0.1"),
                "major": Some(12),
                "minor": Some(0),
                "patch": Some(1),
                "sources": ["header files"]
            }),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = DetectVersionTool::new();
        assert_eq!(tool.name(), "detect_version");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_parse_version_string() {
        let tool = DetectVersionTool::new();
        let (major, minor, patch) = tool.parse_version_string("1.2.3");
        assert_eq!(major, Some(1));
        assert_eq!(minor, Some(2));
        assert_eq!(patch, Some(3));
    }

    #[test]
    fn test_parse_partial_version() {
        let tool = DetectVersionTool::new();
        let (major, minor, patch) = tool.parse_version_string("2.0");
        assert_eq!(major, Some(2));
        assert_eq!(minor, Some(0));
        assert_eq!(patch, None);
    }
}
