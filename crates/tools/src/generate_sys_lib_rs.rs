use crate::{Tool, ToolResult};
use async_trait::async_trait;
use serde_json::{json, Value};

/// Generate the lib.rs file for a -sys crate
pub struct GenerateSysLibRsTool;

impl GenerateSysLibRsTool {
    pub fn new() -> Self {
        Self
    }
}

impl Default for GenerateSysLibRsTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for GenerateSysLibRsTool {
    fn name(&self) -> &str {
        "generate_sys_lib_rs"
    }

    fn description(&self) -> &str {
        "Generate the lib.rs file for a -sys crate, including module declarations and re-exports of raw bindings. \
        Creates proper module structure and visibility controls."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "crate_name": {
                    "type": "string",
                    "description": "The crate name for documentation"
                },
                "modules": {
                    "type": "array",
                    "description": "Module names to declare",
                    "items": {"type": "string"}
                },
                "has_build_script": {
                    "type": "boolean",
                    "description": "Whether this crate has a build.rs script"
                }
            }
        })
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Generate lib.rs for a C library wrapper".to_string(),
            input: json!({"crate_name": "example"}),
            output: json!({"lib_rs": "", "status": "lib_rs_generated"}),
        }]
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let crate_name = params["crate_name"]
            .as_str()
            .unwrap_or("libname_sys");
        let modules = params["modules"]
            .as_array()
            .map(|m| {
                m.iter()
                    .filter_map(|mod_name| mod_name.as_str())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        let mut lib_rs = String::new();
        lib_rs.push_str(&format!("//! Raw FFI bindings for {}\n", crate_name));
        lib_rs.push_str("//!\n");
        lib_rs.push_str("//! This crate provides minimal, unsafe FFI bindings to the underlying C library.\n");
        lib_rs.push_str("//! Users should typically use the safe wrapper crate instead.\n\n");

        lib_rs.push_str("#![allow(non_upper_case_globals)]\n");
        lib_rs.push_str("#![allow(non_camel_case_types)]\n");
        lib_rs.push_str("#![allow(non_snake_case)]\n\n");

        lib_rs.push_str("extern \"C\" {\n");
        lib_rs.push_str("    // Raw C function declarations\n");
        lib_rs.push_str("}\n\n");

        if !modules.is_empty() {
            lib_rs.push_str("// Module declarations\n");
            for module in &modules {
                lib_rs.push_str(&format!("pub mod {};\n", module));
            }
        }

        Ok(json!({
            "lib_rs": lib_rs,
            "module_count": modules.len(),
            "status": "lib_rs_generated"
        }))
    }
}
