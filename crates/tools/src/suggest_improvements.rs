//! Suggest improvements to generated code
//!
//! Analyzes generated bindings and provides suggestions for improvements
//! in API design, documentation, naming, and performance.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use bindings_generat_common::iterative_refinement::BindingsImprover;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::PathBuf;

pub struct SuggestImprovementsTool;

#[derive(Debug, Deserialize)]
struct SuggestImprovementsParams {
    path: String,
    #[serde(default)]
    focus_area: Option<String>, // "api", "docs", "performance", "safety"
}

#[derive(Debug, Serialize, Clone)]
struct Suggestion {
    category: String,
    suggestion: String,
    priority: String, // "high", "medium", "low"
    example: Option<String>,
}

#[derive(Debug, Serialize)]
struct SuggestImprovementsResult {
    suggestions: Vec<Suggestion>,
    total: usize,
}

impl SuggestImprovementsTool {
    pub fn new() -> Self {
        Self
    }

    fn analyze_code(&self, path: &PathBuf) -> Vec<Suggestion> {
        let mut suggestions = Vec::new();

        if let Ok(content) = std::fs::read_to_string(path) {
            let lines: Vec<&str> = content.lines().collect();

            // Check for missing documentation
            for (i, line) in lines.iter().enumerate() {
                if line.trim().starts_with("pub fn ") && (i == 0 || !lines[i - 1].contains("///")) {
                    suggestions.push(Suggestion {
                        category: "docs".to_string(),
                        suggestion: "Add documentation comment to public function".to_string(),
                        priority: "high".to_string(),
                        example: Some("/// Docstring here\npub fn ...".to_string()),
                    });
                }

                // Check for long function signatures
                if line.len() > 100 && line.contains("pub fn") {
                    suggestions.push(Suggestion {
                        category: "api".to_string(),
                        suggestion: "Function signature is very long - consider builder pattern"
                            .to_string(),
                        priority: "medium".to_string(),
                        example: None,
                    });
                }

                // Check for inconsistent naming
                if line.contains("ffi::")
                    && let Some(fn_start) = line.find("ffi::") {
                        let after_ffi = &line[fn_start + 5..];
                        if after_ffi.starts_with(char::is_lowercase)
                            && after_ffi.contains('_') {
                                suggestions.push(Suggestion {
                                    category: "api".to_string(),
                                    suggestion: "Consider snake_case to camelCase conversion for C functions"
                                        .to_string(),
                                    priority: "low".to_string(),
                                    example: None,
                                });
                            }
                    }
            }

            // Check for unwrap patterns
            if content.contains(".unwrap()") {
                suggestions.push(Suggestion {
                    category: "safety".to_string(),
                    suggestion:
                        "Code uses unwrap() - consider using ? operator or proper error handling"
                            .to_string(),
                    priority: "high".to_string(),
                    example: Some("result.context(\"failed to ...\")?".to_string()),
                });
            }

            // Check for TODO/FIXME comments
            if content.contains("TODO") || content.contains("FIXME") {
                suggestions.push(Suggestion {
                    category: "maintenance".to_string(),
                    suggestion: "Code contains TODO/FIXME markers - address before release"
                        .to_string(),
                    priority: "medium".to_string(),
                    example: None,
                });
            }
        }

        suggestions
    }
}

impl Default for SuggestImprovementsTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for SuggestImprovementsTool {
    fn name(&self) -> &str {
        "suggest_improvements"
    }

    fn description(&self) -> &str {
        "Analyze generated code and suggest improvements for API design, documentation, naming, and performance"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to Rust code file or directory"
                },
                "focus_area": {
                    "type": "string",
                    "enum": ["api", "docs", "performance", "safety"],
                    "description": "Focus area for suggestions"
                }
            },
            "required": ["path"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: SuggestImprovementsParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let path = PathBuf::from(&params.path);
        if !path.exists() {
            return Err(ToolError::InvalidParameters(format!(
                "Path does not exist: {}",
                params.path
            )));
        }

        // Use real BindingsImprover for intelligent suggestions
        let improver = BindingsImprover::new();
        let code = std::fs::read_to_string(&path)
            .map_err(|e| ToolError::ExecutionFailed(format!("Failed to read file: {}", e)))?;

        // improve_code returns a list of suggested improvements, not the improved code
        let improvement_suggestions = improver
            .improve_code(&code, &[])
            .await
            .map_err(ToolError::ExecutionFailed)?;

        // Convert improvement suggestions to our format
        let mut suggestions = vec![];
        for (i, improvement) in improvement_suggestions.iter().enumerate().take(5) {
            suggestions.push(Suggestion {
                category: "improvement".to_string(),
                suggestion: improvement.clone(),
                priority: if i == 0 { "high" } else { "medium" }.to_string(),
                example: None,
            });
        }

        // Also run basic heuristic analysis
        suggestions.extend(self.analyze_code(&path));

        // Filter by focus area if specified
        if let Some(focus) = params.focus_area {
            suggestions.retain(|s| s.category == focus);
        }

        // Sort by priority
        suggestions.sort_by_key(|s| match s.priority.as_str() {
            "high" => 0,
            "medium" => 1,
            _ => 2,
        });

        let total = suggestions.len();

        let result = SuggestImprovementsResult { suggestions, total };

        Ok(serde_json::to_value(result).map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Suggest improvements to generated bindings".into(),
            input: json!({
                "path": "./generated-bindings/src/lib.rs",
                "focus_area": "docs"
            }),
            output: json!({
                "suggestions": [],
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
        let tool = SuggestImprovementsTool::new();
        assert_eq!(tool.name(), "suggest_improvements");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_parameters_schema() {
        let tool = SuggestImprovementsTool::new();
        let schema = tool.parameters_schema();
        assert_eq!(schema["type"], "object");
        assert!(schema["properties"]["path"].is_object());
        assert!(schema["properties"]["focus_area"].is_object());
    }
}
