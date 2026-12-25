//! Generate build.rs script configuration
//!
//! Creates build.rs with library discovery, linking, and environment variable setup.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub struct GenerateBuildScriptTool;

#[derive(Debug, Deserialize)]
struct GenerateBuildScriptParams {
    library_name: String,
    #[serde(default)]
    use_pkg_config: bool,
}

#[derive(Debug, Serialize)]
struct GenerateBuildScriptResult {
    script_content: String,
    includes_pkg_config: bool,
    uses_bindgen: bool,
}

impl GenerateBuildScriptTool {
    pub fn new() -> Self {
        Self
    }

    fn generate_script(library_name: &str, use_pkg_config: bool) -> String {
        let mut script = String::from(
            r#"// build.rs - Rust bindings build configuration
//
// This script discovers the C library at build time and configures
// linking and environment variables for downstream crates.

use std::env;
use std::path::PathBuf;

fn main() {
"#,
        );

        if use_pkg_config {
            script.push_str(&format!(
                r#"    // Use pkg-config to find library
    if let Ok(library) = pkg_config::probe_library("{}") {{
        for path in library.include_paths {{
            println!("cargo:include={{}}", path.display());
        }}
    }}
"#,
                library_name
            ));
        }

        script.push_str(&format!(
            r#"
    // Emit library directory for downstream crates
    let lib_dir = env::var("LIB_DIR").unwrap_or_else(|_| "/usr/local/lib".to_string());
    println!("cargo:rustc-link-search=native={{}}", lib_dir);
    println!("cargo:rustc-link-lib={{}}", "{}");
    
    // Emit include directory
    let include_dir = env::var("INCLUDE_DIR").unwrap_or_else(|_| "/usr/local/include".to_string());
    println!("cargo:include={{}}", include_dir);
    
    // Set environment variables for downstream crates
    println!("cargo:rustc-env=DEP_{}_LIB={{}}", lib_dir);
    println!("cargo:rustc-env=DEP_{}_INCLUDE={{}}", include_dir);
}}
"#,
            library_name,
            library_name.to_uppercase(),
            library_name.to_uppercase()
        ));

        script
    }
}

impl Default for GenerateBuildScriptTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for GenerateBuildScriptTool {
    fn name(&self) -> &str {
        "generate_build_script"
    }

    fn description(&self) -> &str {
        "Generate build.rs script with library discovery and linking configuration"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "library_name": {
                    "type": "string",
                    "description": "Name of the C library"
                },
                "use_pkg_config": {
                    "type": "boolean",
                    "description": "Use pkg-config for library discovery",
                    "default": true
                }
            },
            "required": ["library_name"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: GenerateBuildScriptParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let script_content = Self::generate_script(&params.library_name, params.use_pkg_config);

        let result = GenerateBuildScriptResult {
            script_content,
            includes_pkg_config: params.use_pkg_config,
            uses_bindgen: false,
        };

        Ok(serde_json::to_value(result)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Generate build script for CUDA bindings".into(),
            input: json!({
                "library_name": "cudnn",
                "use_pkg_config": true
            }),
            output: json!({
                "script_content": "// build.rs...",
                "includes_pkg_config": true,
                "uses_bindgen": false
            }),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = GenerateBuildScriptTool::new();
        assert_eq!(tool.name(), "generate_build_script");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_generate_script_basic() {
        let script = GenerateBuildScriptTool::generate_script("mylib", false);
        assert!(script.contains("fn main()"));
        assert!(script.contains("mylib"));
    }
}
