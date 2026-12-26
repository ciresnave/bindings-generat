use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde_json::{Value, json};

/// Generate the skeleton structure for a safe wrapper crate
pub struct GenerateSafeWrapperSkeletonTool;

impl GenerateSafeWrapperSkeletonTool {
    pub fn new() -> Self {
        Self
    }
}

impl Default for GenerateSafeWrapperSkeletonTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for GenerateSafeWrapperSkeletonTool {
    fn name(&self) -> &str {
        "generate_safe_wrapper_skeleton"
    }

    fn description(&self) -> &str {
        "Generate the directory structure and module skeleton for a safe wrapper crate. \
        Creates Cargo.toml with dependency on -sys crate, and initializes lib.rs with \
        proper module structure for error types, safe wrappers, and documentation."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "wrapper_name": {
                    "type": "string",
                    "description": "Name of the wrapper crate"
                },
                "sys_crate_name": {
                    "type": "string",
                    "description": "Name of the -sys crate to depend on"
                },
                "modules": {
                    "type": "array",
                    "description": "Module names for the wrapper",
                    "items": {"type": "string"}
                }
            },
            "required": ["wrapper_name", "sys_crate_name"]
        })
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Create skeleton for a safe wrapper over a -sys crate".to_string(),
            input: json!({"wrapper_name": "libname", "sys_crate_name": "libname-sys"}),
            output: json!({"status": "skeleton_generated"}),
        }]
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let wrapper_name = params["wrapper_name"]
            .as_str()
            .ok_or_else(|| ToolError::InvalidParameters("Missing 'wrapper_name'".to_string()))?;
        let sys_crate_name = params["sys_crate_name"]
            .as_str()
            .ok_or_else(|| ToolError::InvalidParameters("Missing 'sys_crate_name'".to_string()))?;
        let modules = params["modules"]
            .as_array()
            .map(|m| {
                m.iter()
                    .filter_map(|mod_name| mod_name.as_str())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_else(|| vec!["error", "types", "functions"]);

        let mut cargo_toml = String::new();
        cargo_toml.push_str("[package]\n");
        cargo_toml.push_str(&format!("name = \"{}\"\n", wrapper_name));
        cargo_toml.push_str("version = \"0.1.0\"\n");
        cargo_toml.push_str("edition = \"2021\"\n\n");
        cargo_toml.push_str("[dependencies]\n");
        cargo_toml.push_str(&format!(
            "{} = {{ path = \"../{}\" }}\n",
            sys_crate_name.replace('-', "_"),
            sys_crate_name
        ));

        let mut lib_rs = String::new();
        lib_rs.push_str(&format!("//! Safe wrapper for {}\n", sys_crate_name));
        lib_rs.push_str("//!\n");
        lib_rs.push_str(
            "//! This crate provides ergonomic, safe Rust bindings to the underlying C library.\n",
        );
        lib_rs.push_str(&format!(
            "//! It wraps the raw FFI bindings from the {} crate.\n\n",
            sys_crate_name
        ));

        lib_rs.push_str(&format!(
            "use {} as ffi;\n\n",
            sys_crate_name.replace('-', "_")
        ));

        for module in &modules {
            lib_rs.push_str(&format!("pub mod {};\n", module));
            lib_rs.push_str(&format!("pub use {}::*;\n\n", module));
        }

        Ok(json!({
            "wrapper_name": wrapper_name,
            "cargo_toml": cargo_toml,
            "lib_rs": lib_rs,
            "modules": modules,
            "status": "skeleton_generated"
        }))
    }
}
