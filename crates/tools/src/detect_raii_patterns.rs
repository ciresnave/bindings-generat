//! Detect RAII patterns (create/destroy pairs)

use crate::trait_def::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use ffi_analysis::analyzer::detect_raii_patterns;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub struct DetectRaiiPatternsTool;

#[derive(Debug, Deserialize)]
struct DetectRaiiPatternsParams {
    functions: Vec<FunctionForAnalysis>,
}

#[derive(Debug, Deserialize)]
struct FunctionForAnalysis {
    name: String,
    return_type: String,
}

#[derive(Debug, Serialize)]
struct DetectRaiiPatternsResult {
    patterns: Vec<RaiiPatternInfo>,
}

#[derive(Debug, Serialize)]
struct RaiiPatternInfo {
    resource_type: String,
    constructor: String,
    destructor: String,
    confidence: String,
}

impl DetectRaiiPatternsTool {
    pub fn new() -> Self {
        Self
    }
}

impl Default for DetectRaiiPatternsTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for DetectRaiiPatternsTool {
    fn name(&self) -> &str {
        "detect_raii_patterns"
    }
    
    fn description(&self) -> &str {
        "Analyze function names and signatures to detect RAII patterns \
         (constructor/destructor pairs like create/destroy, init/cleanup). \
         Returns matched pairs that should have Drop implementations."
    }
    
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "functions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "return_type": {"type": "string"}
                        },
                        "required": ["name", "return_type"]
                    },
                    "description": "List of functions to analyze for RAII patterns"
                }
            },
            "required": ["functions"]
        })
    }
    
    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: DetectRaiiPatternsParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;
        
        // Create minimal FFI info for analysis
        let mut ffi_info = c_header_analyzer::FfiInfo::default();
        
        for func in params.functions {
            ffi_info.functions.push(c_header_analyzer::FfiFunction {
                parsed_from: String::new(),
                name: func.name,
                params: Vec::new(),
                return_type: func.return_type,
                return_spec: None,
                docs: None,
                source_library: None,
                source_file: None,
            });
        }
        
        // Detect patterns
        let patterns = detect_raii_patterns(&ffi_info);
        
        // Convert to result format
        let pattern_infos: Vec<RaiiPatternInfo> = patterns.lifecycle_pairs.iter()
            .map(|p| RaiiPatternInfo {
                resource_type: p.handle_type.clone(),
                constructor: p.create_fn.clone(),
                destructor: p.destroy_fn.clone(),
                confidence: format!("{:?}", p.confidence),
            })
            .collect();
        
        let result = DetectRaiiPatternsResult {
            patterns: pattern_infos,
        };
        
        Ok(serde_json::to_value(result)?)
    }
}
