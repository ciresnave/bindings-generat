//! Find C/C++ header files in a directory tree
//!
//! Searches recursively for header files (.h, .hpp, .hxx) and returns
//! their paths organized by directory.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::PathBuf;

pub struct FindHeadersTool;

#[derive(Debug, Deserialize)]
struct FindHeadersParams {
    path: String,
    #[serde(default)]
    recursive: bool,
}

#[derive(Debug, Serialize)]
struct HeaderInfo {
    path: String,
    filename: String,
    size_bytes: u64,
}

#[derive(Debug, Serialize)]
struct FindHeadersResult {
    headers: Vec<HeaderInfo>,
    total: usize,
    main_header: Option<String>,
}

impl FindHeadersTool {
    pub fn new() -> Self {
        Self
    }

    // Maximum headers to return - prevents hitting Windows command-line length limits
    const MAX_HEADERS: usize = 100;
    // Maximum recursion depth - prevents scanning too deeply
    const MAX_DEPTH: usize = 3;

    fn is_header_file(path: &std::path::Path) -> bool {
        if let Some(ext) = path.extension()
            && let Some(ext_str) = ext.to_str()
        {
            return matches!(ext_str, "h" | "hpp" | "hxx" | "h++");
        }
        false
    }

    fn find_headers_recursive(
        &self,
        dir: &PathBuf,
        depth: usize,
        found: &mut Vec<HeaderInfo>,
    ) -> bool {
        // Stop if we've hit max depth
        if depth > Self::MAX_DEPTH {
            return true; // Signal that we've stopped searching
        }

        // Stop if we've found enough headers
        if found.len() >= Self::MAX_HEADERS {
            return true;
        }

        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                if found.len() >= Self::MAX_HEADERS {
                    return true;
                }

                let path = entry.path();

                if path.is_dir() {
                    // Recurse into subdirectories
                    if self.find_headers_recursive(&path, depth + 1, found)
                        && found.len() >= Self::MAX_HEADERS
                    {
                        return true;
                    }
                } else if Self::is_header_file(&path) {
                    // Found a header file
                    if let Ok(metadata) = std::fs::metadata(&path)
                        && let Some(filename) = path.file_name().and_then(|n| n.to_str())
                    {
                        found.push(HeaderInfo {
                            path: path.to_string_lossy().to_string(),
                            filename: filename.to_string(),
                            size_bytes: metadata.len(),
                        });
                        if found.len() >= Self::MAX_HEADERS {
                            return true;
                        }
                    }
                }
            }
        }

        false
    }

    fn guess_main_header(headers: &[HeaderInfo]) -> Option<String> {
        // Heuristics for finding the main header:
        // 1. Library-named files (e.g., "cudnn.h" for CUDA)
        // 2. Shortest path length (usually at top level)
        // 3. Exclude "config.h", "version.h", etc.

        let candidates: Vec<_> = headers
            .iter()
            .filter(|h| {
                !h.filename.starts_with("config")
                    && !h.filename.contains("version")
                    && !h.filename.contains("internal")
            })
            .collect();

        candidates.first().map(|h| h.filename.clone())
    }
}

impl Default for FindHeadersTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for FindHeadersTool {
    fn name(&self) -> &str {
        "find_headers"
    }

    fn description(&self) -> &str {
        "Find all C/C++ header files (.h, .hpp, .hxx) in a directory tree"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Root directory to search"
                },
                "recursive": {
                    "type": "boolean",
                    "description": "Whether to search subdirectories",
                    "default": true
                }
            },
            "required": ["path"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: FindHeadersParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let path = PathBuf::from(&params.path);
        if !path.exists() {
            return Err(ToolError::InvalidParameters(format!(
                "Path does not exist: {}",
                params.path
            )));
        }

        let mut headers = if params.recursive {
            let mut found = Vec::new();
            self.find_headers_recursive(&path, 0, &mut found);
            found
        } else {
            let mut result = Vec::new();
            if let Ok(entries) = std::fs::read_dir(&path) {
                for entry in entries.flatten() {
                    if result.len() >= Self::MAX_HEADERS {
                        break;
                    }
                    let entry_path = entry.path();
                    if entry_path.is_file()
                        && Self::is_header_file(&entry_path)
                        && let Ok(metadata) = std::fs::metadata(&entry_path)
                        && let Some(filename) = entry_path.file_name().and_then(|n| n.to_str())
                    {
                        result.push(HeaderInfo {
                            path: entry_path.to_string_lossy().to_string(),
                            filename: filename.to_string(),
                            size_bytes: metadata.len(),
                        });
                    }
                }
            }
            result
        };

        // Sort by filename for consistent results
        headers.sort_by(|a, b| a.filename.cmp(&b.filename));

        let total = headers.len();
        let main_header = Self::guess_main_header(&headers);

        let result = FindHeadersResult {
            headers,
            total,
            main_header,
        };

        Ok(serde_json::to_value(result).map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Find all headers in CUDA installation".into(),
            input: json!({
                "path": "/usr/local/cuda/include",
                "recursive": true
            }),
            output: json!({
                "headers": [],
                "total": 0,
                "main_header": Some("cudnn.h")
            }),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = FindHeadersTool::new();
        assert_eq!(tool.name(), "find_headers");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_is_header_file() {
        assert!(FindHeadersTool::is_header_file(&PathBuf::from("test.h")));
        assert!(FindHeadersTool::is_header_file(&PathBuf::from("test.hpp")));
        assert!(FindHeadersTool::is_header_file(&PathBuf::from("test.hxx")));
        assert!(!FindHeadersTool::is_header_file(&PathBuf::from("test.c")));
        assert!(!FindHeadersTool::is_header_file(&PathBuf::from("test.txt")));
    }
}
