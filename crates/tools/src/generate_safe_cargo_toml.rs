use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde_json::{Value, json};

/// Generate Cargo.toml for a safe wrapper crate
pub struct GenerateSafeCargoTomlTool;

impl GenerateSafeCargoTomlTool {
    pub fn new() -> Self {
        Self
    }
}

impl Default for GenerateSafeCargoTomlTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for GenerateSafeCargoTomlTool {
    fn name(&self) -> &str {
        "generate_safe_cargo_toml"
    }

    fn description(&self) -> &str {
        "Generate a properly configured Cargo.toml for a safe wrapper crate. \
        Sets up dependencies on the -sys crate, includes appropriate metadata, \
        and configures publication settings."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "crate_name": {
                    "type": "string",
                    "description": "Name of the wrapper crate"
                },
                "version": {
                    "type": "string",
                    "description": "Crate version",
                    "default": "0.1.0"
                },
                "sys_crate_name": {
                    "type": "string",
                    "description": "Name of the -sys crate to depend on"
                },
                "description": {
                    "type": "string",
                    "description": "Short description of the crate"
                }
            },
            "required": ["crate_name", "sys_crate_name"]
        })
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Generate Cargo.toml for a wrapper crate with proper dependencies"
                .to_string(),
            input: json!({"crate_name": "libname", "sys_crate_name": "libname-sys"}),
            output: json!({"status": "cargo_toml_generated"}),
        }]
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let crate_name = params["crate_name"]
            .as_str()
            .ok_or_else(|| ToolError::InvalidParameters("Missing 'crate_name'".to_string()))?;
        let sys_crate_name = params["sys_crate_name"]
            .as_str()
            .ok_or_else(|| ToolError::InvalidParameters("Missing 'sys_crate_name'".to_string()))?;
        let version = params["version"].as_str().unwrap_or("0.1.0");
        let description = params["description"]
            .as_str()
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("Safe wrapper for {}", sys_crate_name));

        let mut cargo_toml = String::new();
        cargo_toml.push_str("[package]\n");
        cargo_toml.push_str(&format!("name = \"{}\"\n", crate_name));
        cargo_toml.push_str(&format!("version = \"{}\"\n", version));
        cargo_toml.push_str("edition = \"2021\"\n");
        cargo_toml.push_str(&format!("description = \"{}\"\n", description));
        cargo_toml.push_str("license = \"MIT OR Apache-2.0\"\n");
        cargo_toml.push_str("repository = \"https://github.com/example/repo\"\n\n");

        cargo_toml.push_str("[dependencies]\n");
        cargo_toml.push_str(&format!(
            "{} = {{ path = \"../{}\" }}\n\n",
            sys_crate_name.replace('-', "_"),
            sys_crate_name
        ));

        cargo_toml.push_str("[dev-dependencies]\n");
        // Add test utilities as needed

        Ok(json!({
            "cargo_toml": cargo_toml,
            "crate_name": crate_name,
            "status": "cargo_toml_generated"
        }))
    }
}
