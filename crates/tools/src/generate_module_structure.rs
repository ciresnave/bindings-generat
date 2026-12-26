//! Generate module structure organization for generated code
//!
//! Creates optimal module hierarchy based on symbol categories and dependencies.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub struct GenerateModuleStructureTool;

#[derive(Debug, Deserialize)]
struct GenerateModuleStructureParams {
    library_name: String,
    #[serde(default)]
    #[allow(dead_code)]
    category_count: Option<usize>,
}

#[derive(Debug, Serialize, Clone)]
struct Module {
    name: String,
    path: String,
    description: String,
    is_public: bool,
}

#[derive(Debug, Serialize)]
struct GenerateModuleStructureResult {
    modules: Vec<Module>,
    structure: String, // ASCII tree representation
}

impl GenerateModuleStructureTool {
    pub fn new() -> Self {
        Self
    }

    fn suggest_modules(library_name: &str) -> Vec<Module> {
        vec![
            Module {
                name: "raw".to_string(),
                path: "raw/mod.rs".to_string(),
                description: "Raw FFI bindings from bindgen".to_string(),
                is_public: false,
            },
            Module {
                name: "safe".to_string(),
                path: "safe/mod.rs".to_string(),
                description: "Safe Rust wrappers around FFI".to_string(),
                is_public: true,
            },
            Module {
                name: "error".to_string(),
                path: "error.rs".to_string(),
                description: format!("{} error types and handling", library_name),
                is_public: true,
            },
            Module {
                name: "types".to_string(),
                path: "types.rs".to_string(),
                description: "Type definitions and conversions".to_string(),
                is_public: true,
            },
        ]
    }

    fn generate_tree_structure(modules: &[Module]) -> String {
        let mut tree = String::from("src/\n");
        for (i, module) in modules.iter().enumerate() {
            let is_last = i == modules.len() - 1;
            let prefix = if is_last { "└── " } else { "├── " };
            tree.push_str(&format!("{}(pub) {}/\n", prefix, module.name));
        }
        tree.push_str("└── lib.rs\n");
        tree
    }
}

impl Default for GenerateModuleStructureTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for GenerateModuleStructureTool {
    fn name(&self) -> &str {
        "generate_module_structure"
    }

    fn description(&self) -> &str {
        "Generate optimal module hierarchy organization for generated bindings"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "library_name": {
                    "type": "string",
                    "description": "Name of the library being wrapped"
                },
                "category_count": {
                    "type": "integer",
                    "description": "Estimated number of symbol categories"
                }
            },
            "required": ["library_name"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: GenerateModuleStructureParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let modules = Self::suggest_modules(&params.library_name);
        let structure = Self::generate_tree_structure(&modules);

        let result = GenerateModuleStructureResult { modules, structure };

        Ok(serde_json::to_value(result)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Generate module structure for CUDA bindings".into(),
            input: json!({
                "library_name": "cuda",
                "category_count": Some(5)
            }),
            output: json!({
                "modules": [],
                "structure": "src/\n..."
            }),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = GenerateModuleStructureTool::new();
        assert_eq!(tool.name(), "generate_module_structure");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_suggest_modules() {
        let modules = GenerateModuleStructureTool::suggest_modules("cuda");
        assert!(modules.len() >= 4);
        assert_eq!(modules[0].name, "raw");
        assert_eq!(modules[1].name, "safe");
    }
}
