//! Extract code examples from documentation and comments
//!
//! Finds and extracts example code snippets from Markdown, comments,
//! and documentation files for enriching generated bindings.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::PathBuf;

pub struct ExtractExamplesTool;

#[derive(Debug, Deserialize)]
struct ExtractExamplesParams {
    path: String,
    #[serde(default)]
    max_examples: Option<usize>,
}

#[derive(Debug, Serialize, Clone)]
struct CodeExample {
    description: String,
    language: String,
    code: String,
    source_file: String,
}

#[derive(Debug, Serialize)]
struct ExtractExamplesResult {
    examples: Vec<CodeExample>,
    total: usize,
}

impl ExtractExamplesTool {
    pub fn new() -> Self {
        Self
    }

    fn extract_markdown_examples(&self, path: &PathBuf) -> Vec<CodeExample> {
        let mut examples = Vec::new();

        if let Ok(content) = std::fs::read_to_string(path) {
            let mut in_code_block = false;
            let mut code_language = String::new();
            let mut code_content = String::new();
            let mut block_description = String::new();

            for line in content.lines() {
                if line.starts_with("```") {
                    if in_code_block {
                        // End of code block
                        examples.push(CodeExample {
                            description: if block_description.is_empty() {
                                "Code example".to_string()
                            } else {
                                block_description.clone()
                            },
                            language: code_language.clone(),
                            code: code_content.trim().to_string(),
                            source_file: path
                                .file_name()
                                .unwrap_or_default()
                                .to_string_lossy()
                                .to_string(),
                        });
                        in_code_block = false;
                        code_content.clear();
                        block_description.clear();
                    } else {
                        // Start of code block
                        in_code_block = true;
                        code_language = line.trim_start_matches("```").to_string();
                    }
                } else if in_code_block {
                    code_content.push_str(line);
                    code_content.push('\n');
                } else if line.starts_with("##") {
                    block_description = line.trim_start_matches('#').trim().to_string();
                }
            }
        }

        examples
    }

    fn extract_from_directory(&self, dir: &PathBuf, max: usize) -> Vec<CodeExample> {
        let mut all_examples = Vec::new();

        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                if all_examples.len() >= max {
                    break;
                }

                let path = entry.path();
                if path.is_file()
                    && let Some(ext) = path.extension()
                    && matches!(ext.to_str(), Some("md" | "txt" | "rst"))
                {
                    all_examples.extend(self.extract_markdown_examples(&path));
                }
            }
        }

        all_examples.truncate(max);
        all_examples
    }
}

impl Default for ExtractExamplesTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for ExtractExamplesTool {
    fn name(&self) -> &str {
        "extract_examples"
    }

    fn description(&self) -> &str {
        "Extract code examples from documentation and comments"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to documentation file or directory"
                },
                "max_examples": {
                    "type": "integer",
                    "description": "Maximum number of examples to extract",
                    "default": 10
                }
            },
            "required": ["path"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: ExtractExamplesParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let path = PathBuf::from(&params.path);
        if !path.exists() {
            return Err(ToolError::InvalidParameters(format!(
                "Path does not exist: {}",
                params.path
            )));
        }

        let max = params.max_examples.unwrap_or(10);

        let examples = if path.is_file() {
            self.extract_markdown_examples(&path)
        } else {
            self.extract_from_directory(&path, max)
        };

        let total = examples.len();

        let result = ExtractExamplesResult { examples, total };

        Ok(serde_json::to_value(result).map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Extract examples from API documentation".into(),
            input: json!({
                "path": "./docs",
                "max_examples": Some(10)
            }),
            output: json!({
                "examples": [],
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
        let tool = ExtractExamplesTool::new();
        assert_eq!(tool.name(), "extract_examples");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_parameters_schema() {
        let tool = ExtractExamplesTool::new();
        let schema = tool.parameters_schema();
        assert_eq!(schema["type"], "object");
        assert!(schema["properties"]["path"].is_object());
    }
}
