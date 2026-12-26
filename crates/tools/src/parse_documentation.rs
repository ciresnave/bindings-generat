//! Parse and extract documentation from various formats
//!
//! Extracts content from Markdown, HTML, Doxygen, Sphinx, and other documentation
//! formats to enrich generated bindings.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;

pub struct ParseDocumentationTool;

#[derive(Debug, Deserialize)]
struct ParseDocumentationParams {
    path: String,
}

#[derive(Debug, Serialize)]
struct DocSection {
    title: String,
    content: String,
    format: String, // "markdown", "doxygen", "plain"
}

#[derive(Debug, Serialize)]
struct ParseDocumentationResult {
    sections: Vec<DocSection>,
    total_sections: usize,
    primary_format: String,
}

impl ParseDocumentationTool {
    pub fn new() -> Self {
        Self
    }

    fn parse_markdown(&self, path: &PathBuf) -> Vec<DocSection> {
        let mut sections = Vec::new();

        if let Ok(content) = std::fs::read_to_string(path) {
            let mut current_title = String::new();
            let mut current_content = String::new();

            for line in content.lines() {
                if line.starts_with('#') {
                    // Save previous section if any
                    if !current_title.is_empty() {
                        sections.push(DocSection {
                            title: current_title.clone(),
                            content: current_content.trim().to_string(),
                            format: "markdown".to_string(),
                        });
                    }
                    // Start new section
                    current_title = line.trim_start_matches('#').trim().to_string();
                    current_content.clear();
                } else {
                    current_content.push_str(line);
                    current_content.push('\n');
                }
            }

            // Save last section
            if !current_title.is_empty() {
                sections.push(DocSection {
                    title: current_title,
                    content: current_content.trim().to_string(),
                    format: "markdown".to_string(),
                });
            }
        }

        sections
    }

    fn parse_doxygen_comments(&self, path: &PathBuf) -> Vec<DocSection> {
        let mut sections = Vec::new();

        if let Ok(content) = std::fs::read_to_string(path) {
            let mut in_comment = false;
            let mut comment_lines = Vec::new();

            for line in content.lines() {
                if line.contains("/**") {
                    in_comment = true;
                    comment_lines.clear();
                } else if line.contains("*/") {
                    in_comment = false;
                    if !comment_lines.is_empty() {
                        let content_text = comment_lines.join("\n");
                        sections.push(DocSection {
                            title: "Doxygen Comment".to_string(),
                            content: content_text,
                            format: "doxygen".to_string(),
                        });
                    }
                } else if in_comment {
                    comment_lines.push(line.trim_start_matches('*').trim().to_string());
                }
            }
        }

        sections
    }

    fn detect_format(filename: &str) -> &'static str {
        let lower = filename.to_lowercase();
        if lower.ends_with(".md") || lower.ends_with(".markdown") {
            "markdown"
        } else if lower.ends_with(".html") {
            "html"
        } else if lower.ends_with(".rst") {
            "sphinx"
        } else if lower.ends_with(".h") || lower.ends_with(".cpp") || lower.ends_with(".c") {
            "doxygen"
        } else {
            "plain"
        }
    }
}

impl Default for ParseDocumentationTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for ParseDocumentationTool {
    fn name(&self) -> &str {
        "parse_documentation"
    }

    fn description(&self) -> &str {
        "Extract and parse documentation from Markdown, Doxygen, HTML, and other formats"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to documentation file"
                }
            },
            "required": ["path"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: ParseDocumentationParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let path = PathBuf::from(&params.path);
        if !path.exists() {
            return Err(ToolError::InvalidParameters(format!(
                "Path does not exist: {}",
                params.path
            )));
        }

        let filename = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown");

        let format = Self::detect_format(filename);

        let sections = match format {
            "markdown" => self.parse_markdown(&path),
            "doxygen" => self.parse_doxygen_comments(&path),
            _ => {
                // For other formats, just read the content as a single section
                if let Ok(content) = std::fs::read_to_string(&path) {
                    vec![DocSection {
                        title: filename.to_string(),
                        content,
                        format: format.to_string(),
                    }]
                } else {
                    Vec::new()
                }
            }
        };

        let total_sections = sections.len();

        let result = ParseDocumentationResult {
            sections,
            total_sections,
            primary_format: format.to_string(),
        };

        Ok(serde_json::to_value(result)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Parse API documentation from Markdown".into(),
            input: json!({
                "path": "./docs/API.md"
            }),
            output: json!({
                "sections": [],
                "total_sections": 0,
                "primary_format": "markdown"
            }),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = ParseDocumentationTool::new();
        assert_eq!(tool.name(), "parse_documentation");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_detect_format() {
        assert_eq!(ParseDocumentationTool::detect_format("README.md"), "markdown");
        assert_eq!(ParseDocumentationTool::detect_format("api.html"), "html");
        assert_eq!(ParseDocumentationTool::detect_format("conf.rst"), "sphinx");
        assert_eq!(
            ParseDocumentationTool::detect_format("header.h"),
            "doxygen"
        );
    }
}
