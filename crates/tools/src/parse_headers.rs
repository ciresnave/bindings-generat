//! Parse C/C++ header files

use crate::trait_def::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use c_header_analyzer::analyze_headers;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub struct ParseHeadersTool;

#[derive(Debug, Deserialize)]
struct ParseHeadersParams {
    headers: Vec<String>,
    #[serde(default)]
    include_paths: Vec<String>,
}

#[derive(Debug, Serialize)]
struct ParseHeadersResult {
    functions: Vec<FunctionInfo>,
    types: Vec<TypeInfo>,
    constants: usize,
}

#[derive(Debug, Serialize)]
struct FunctionInfo {
    name: String,
    return_type: String,
    parameters: Vec<ParamInfo>,
}

#[derive(Debug, Serialize)]
struct ParamInfo {
    name: String,
    type_name: String,
}

#[derive(Debug, Serialize)]
struct TypeInfo {
    name: String,
    kind: String,
}

impl ParseHeadersTool {
    pub fn new() -> Self {
        Self
    }
}

impl Default for ParseHeadersTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for ParseHeadersTool {
    fn name(&self) -> &str {
        "parse_headers"
    }

    fn description(&self) -> &str {
        "Parse C/C++ header files to extract function signatures, types, and constants. \
         Uses clang/bindgen to generate FFI bindings."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "headers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of header file paths to parse"
                },
                "include_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Additional include directories for header resolution"
                }
            },
            "required": ["headers"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: ParseHeadersParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        if params.headers.is_empty() {
            return Err(ToolError::InvalidParameters(
                "No headers provided".to_string(),
            ));
        }

        // Parse headers - analyze_headers takes &[String]
        let header_strs: Vec<String> = params.headers.clone();
        let include_strs: Vec<String> = params.include_paths.clone();

        let ffi_info = analyze_headers(&header_strs, &include_strs)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?;

        // Convert to result format
        let functions: Vec<FunctionInfo> = ffi_info
            .functions
            .iter()
            .map(|f| FunctionInfo {
                name: f.name.clone(),
                return_type: f.return_type.clone(),
                parameters: f
                    .params
                    .iter()
                    .map(|p| ParamInfo {
                        name: p.name.clone(),
                        type_name: p.ty.clone(),
                    })
                    .collect(),
            })
            .collect();

        let types: Vec<TypeInfo> = ffi_info
            .types
            .iter()
            .map(|t| TypeInfo {
                name: t.name.clone(),
                kind: if t.is_opaque {
                    "opaque".to_string()
                } else {
                    "struct".to_string()
                },
            })
            .collect();

        let result = ParseHeadersResult {
            functions,
            types,
            constants: ffi_info.constants.len(),
        };

        Ok(serde_json::to_value(result)?)
    }
}
