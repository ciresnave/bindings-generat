//! Generate safe Rust wrapper code

use crate::trait_def::{Tool, ToolError, ToolExample, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub struct GenerateSafeWrapperTool;

#[derive(Debug, Deserialize)]
struct GenerateSafeWrapperParams {
    #[serde(default)]
    function_name: Option<String>,
    #[serde(default)]
    pattern: Option<String>,
    #[serde(default)]
    functions: Option<Vec<Value>>, // New: array of parsed functions
    #[serde(default)]
    #[allow(dead_code)] // part of the tool input schema
    output_path: Option<String>,
    #[allow(dead_code)]
    context: Option<Value>,
}

#[derive(Debug, Serialize)]
struct GenerateSafeWrapperResult {
    code: String,
    description: String,
}

impl GenerateSafeWrapperTool {
    pub fn new() -> Self {
        Self
    }
}

impl Default for GenerateSafeWrapperTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for GenerateSafeWrapperTool {
    fn name(&self) -> &str {
        "generate_safe_wrapper"
    }

    fn description(&self) -> &str {
        "Generate safe Rust wrapper code for C functions. Can generate wrappers for a single function \
         with a specific pattern, or batch-generate wrappers for multiple functions. Supports RAII, \
         error handling, builders, and more. Returns idiomatic Rust code."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "function_name": {
                    "type": "string",
                    "description": "Name of a single function to wrap (alternative to functions array)"
                },
                "pattern": {
                    "type": "string",
                    "enum": ["raii", "error_handling", "builder", "simple"],
                    "description": "Wrapper pattern to apply for single function"
                },
                "functions": {
                    "type": "array",
                    "description": "Array of functions to generate wrappers for (from parse_headers output)",
                    "items": {
                        "type": "object"
                    }
                },
                "output_path": {
                    "type": "string",
                    "description": "Output file path for generated code"
                },
                "context": {
                    "type": "object",
                    "description": "Additional context (RAII pairs, error codes, etc.)"
                }
            },
            "oneOf": [
                {"required": ["function_name", "pattern"]},
                {"required": ["functions"]}
            ]
        })
    }

    fn examples(&self) -> Vec<ToolExample> {
        vec![ToolExample {
            description:
                "Generate a safe wrapper for a single C function using error handling pattern"
                    .to_string(),
            input: json!({
                "function_name": "init_library",
                "pattern": "error_handling"
            }),
            output: json!({
                "code": "pub fn init_library() -> Result<(), Error> {\n    let status = unsafe { ffi::init_library() };\n    check_status(status)\n}",
                "description": "Generated wrapper code"
            }),
        }]
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: GenerateSafeWrapperParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        // Check which mode we're in: single function or batch
        let code = if let Some(functions) = params.functions {
            // Batch mode: generate wrappers for multiple functions
            generate_batch_wrappers(&functions)?
        } else if let (Some(func_name), Some(pattern)) = (params.function_name, params.pattern) {
            // Single function mode: generate one wrapper with specific pattern
            match pattern.as_str() {
                "raii" => generate_raii_wrapper(&func_name),
                "error_handling" => generate_error_wrapper(&func_name),
                "builder" => generate_builder_wrapper(&func_name),
                "simple" => generate_simple_wrapper(&func_name),
                _ => {
                    return Err(ToolError::InvalidParameters(format!(
                        "Unknown pattern: {}",
                        pattern
                    )));
                }
            }
        } else {
            return Err(ToolError::InvalidParameters(
                "Must provide either (function_name + pattern) or (functions array)".to_string(),
            ));
        };

        let result = GenerateSafeWrapperResult {
            code,
            description: "Generated wrapper code".to_string(),
        };

        Ok(serde_json::to_value(result)?)
    }
}

fn generate_batch_wrappers(functions: &[Value]) -> ToolResult<String> {
    let mut code = String::from("// Generated Rust FFI wrapper functions\n\n");

    for func in functions {
        let name = func
            .get("name")
            .and_then(|n| n.as_str())
            .unwrap_or("unknown");
        let return_type = func
            .get("return_type")
            .and_then(|rt| rt.as_str())
            .unwrap_or("void");

        // Generate a simple wrapper for each function
        code.push_str(&format!(
            "/// Wrapper for {}\n\
             pub fn {}_safe(/* parameters */) -> Result<{}, Error> {{\n    \
             // TODO: Implement safe wrapper\n    \
             unimplemented!()\n\
             }}\n\n",
            name, name, return_type
        ));
    }

    Ok(code)
}

fn generate_raii_wrapper(name: &str) -> String {
    format!(
        r#"pub struct Handle {{
    inner: *mut ffi::{}_t,
}}

impl Handle {{
    pub fn new() -> Result<Self, Error> {{
        let mut handle = std::ptr::null_mut();
        unsafe {{
            check_status(ffi::{}(&mut handle))?;
        }}
        Ok(Self {{ inner: handle }})
    }}
}}

impl Drop for Handle {{
    fn drop(&mut self) {{
        unsafe {{
            ffi::{}_destroy(self.inner);
        }}
    }}
}}"#,
        name, name, name
    )
}

fn generate_error_wrapper(name: &str) -> String {
    format!(
        r#"pub fn {}() -> Result<(), Error> {{
    let status = unsafe {{ ffi::{}() }};
    check_status(status)
}}"#,
        name, name
    )
}

fn generate_builder_wrapper(name: &str) -> String {
    format!(
        r#"pub struct {}Builder {{
    // fields...
}}

impl {}Builder {{
    pub fn new() -> Self {{
        Self {{ /* ... */ }}
    }}
    
    pub fn build(self) -> Result<{}, Error> {{
        // Build logic
        Ok({} {{ /* ... */ }})
    }}
}}"#,
        name, name, name, name
    )
}

fn generate_simple_wrapper(name: &str) -> String {
    format!(
        r#"pub fn {}() {{
    unsafe {{ ffi::{}() }}
}}"#,
        name, name
    )
}
