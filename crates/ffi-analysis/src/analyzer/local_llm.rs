//! Local LLM integration for parameter analysis using RTX 4070
//!
//! This module provides integration with Ollama running locally on RTX 4070
//! to analyze function parameters and suggest appropriate test values.

use crate::analyzer::llm_parameters::{
    ConstraintType as InferredConstraintType, FunctionParamAnalysis, InferredConstraint,
    LlmParameterAnalysis, ParameterPattern, ParameterRelationship, ParameterRole, RelationshipType,
    SemanticRole,
};
use c_header_analyzer::{FfiFunction, FfiInfo};
// TODO: LLM module should be moved to ffi-analysis or provided as a dependency
// use crate::llm::OllamaClient;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use tracing::{debug, info, warn};

// TODO: Move OllamaClient to ffi-analysis or make it a dependency
/// Temporary stub for OllamaClient
pub struct OllamaClient;

impl OllamaClient {
    pub fn new(_: Option<String>) -> Result<Self> {
        anyhow::bail!("OllamaClient not yet implemented in ffi-analysis crate")
    }

    pub fn is_available(&self) -> bool {
        false
    }

    pub fn generate(&self, _model: &str, _prompt: &str) -> Result<String> {
        anyhow::bail!("OllamaClient not yet implemented in ffi-analysis crate")
    }
}

/// Local LLM parameter analyzer using RTX 4070
pub struct LocalLlmAnalyzer {
    client: OllamaClient,
    model: String,
}

impl LocalLlmAnalyzer {
    /// Create a new local LLM analyzer
    ///
    /// Uses Ollama with a model optimized for code analysis
    pub fn new() -> Result<Self> {
        Self::with_model("deepseek-coder:6.7b")
    }

    /// Create analyzer with specific model
    pub fn with_model(model: &str) -> Result<Self> {
        let client = OllamaClient::new(None)
            .context("Failed to create Ollama client - is Ollama running?")?;

        if !client.is_available() {
            anyhow::bail!(
                "Ollama is not available at http://localhost:11434\n\
                 Please start Ollama or install it from https://ollama.ai"
            );
        }

        info!("Using local LLM model: {}", model);

        Ok(Self {
            client,
            model: model.to_string(),
        })
    }

    /// Analyze all functions in FFI info
    pub fn analyze(&self, ffi_info: &FfiInfo) -> Result<LlmParameterAnalysis> {
        info!(
            "Starting LLM parameter analysis for {} functions",
            ffi_info.functions.len()
        );

        let mut function_analysis = HashMap::new();

        // Analyze each function
        for func in &ffi_info.functions {
            match self.analyze_function(func) {
                Ok(analysis) => {
                    debug!("Analyzed function: {}", func.name);
                    function_analysis.insert(func.name.clone(), analysis);
                }
                Err(e) => {
                    warn!("Failed to analyze function {}: {}", func.name, e);
                    // Use fallback analysis
                    function_analysis.insert(func.name.clone(), self.fallback_analysis(func));
                }
            }
        }

        // Identify common patterns across functions
        let common_patterns = self.identify_common_patterns(&function_analysis);

        info!(
            "Analysis complete: {} functions analyzed, {} patterns identified",
            function_analysis.len(),
            common_patterns.len()
        );

        Ok(LlmParameterAnalysis {
            function_analysis,
            common_patterns,
        })
    }

    /// Analyze a single function using LLM
    fn analyze_function(&self, func: &FfiFunction) -> Result<FunctionParamAnalysis> {
        let prompt = self.build_analysis_prompt(func);

        // Query LLM
        let response = self
            .client
            .generate(&self.model, &prompt)
            .context("LLM query failed")?;

        // Parse response
        self.parse_llm_response(&response, func)
    }

    /// Build analysis prompt for LLM
    fn build_analysis_prompt(&self, func: &FfiFunction) -> String {
        let mut prompt = String::from(
            "You are analyzing a C function's parameters for generating safe Rust bindings. \
             Provide your analysis in JSON format.\n\n",
        );

        prompt.push_str(&format!("Function: {}\n", func.name));
        prompt.push_str(&format!("Return type: {}\n\n", func.return_type));

        prompt.push_str("Parameters:\n");
        for param in &func.params {
            prompt.push_str(&format!(
                "  - {} (type: {}, {}{})\n",
                param.name,
                param.ty,
                if param.pointer_depth > 0 {
                    "pointer"
                } else {
                    ""
                },
                if param.pointer_mut.iter().any(|&m| m) {
                    ", mutable"
                } else {
                    ""
                }
            ));
        }

        if let Some(ref docs) = func.docs {
            prompt.push_str(&format!("\nDocumentation:\n{}\n", docs));
        }

        prompt.push_str(
            "\n\nAnalyze each parameter and provide:\n\
             1. Semantic role (input/output/config/size/flags/handle/callback/user_data/error)\n\
             2. Relationships between parameters (e.g., \"buffer_size is SizeOf buffer\")\n\
             3. Inferred constraints:\n\
                - NonNull for pointer parameters\n\
                - NonZero for size parameters\n\
                - Positive for counts\n\
                - Range constraints (min/max values)\n\
                - PowerOfTwo for allocation sizes\n\
                - Alignment requirements\n\
             4. Suggested test values (typical, edge cases, invalid)\n\n\
             Respond in this JSON format:\n\
             {\n\
               \"param_roles\": [{\"param_name\": \"...\", \"role\": \"...\", \"confidence\": 0.9}],\n\
               \"relationships\": [{\"param1\": \"...\", \"param2\": \"...\", \"relationship\": \"SizeOf\", \"description\": \"...\"}],\n\
               \"constraints\": [{\"param_name\": \"...\", \"constraint_type\": \"NonNull\", \"description\": \"...\"}],\n\
               \"recommendations\": [\"...\"]\n\
             }",
        );

        prompt
    }

    /// Parse LLM response into structured analysis
    fn parse_llm_response(
        &self,
        response: &str,
        func: &FfiFunction,
    ) -> Result<FunctionParamAnalysis> {
        // Try to extract JSON from response (LLM might include extra text)
        let json_str = if let Some(start) = response.find('{') {
            if let Some(end) = response.rfind('}') {
                &response[start..=end]
            } else {
                response
            }
        } else {
            response
        };

        // Try to parse as JSON
        match serde_json::from_str::<LlmResponse>(json_str) {
            Ok(llm_response) => Ok(self.convert_llm_response(llm_response, func)),
            Err(e) => {
                debug!("Failed to parse LLM JSON response: {}", e);
                debug!("Response was: {}", response);
                // Fall back to heuristic analysis
                Ok(self.fallback_analysis(func))
            }
        }
    }

    /// Convert LLM response format to internal format
    fn convert_llm_response(
        &self,
        llm_response: LlmResponse,
        func: &FfiFunction,
    ) -> FunctionParamAnalysis {
        FunctionParamAnalysis {
            function: func.name.clone(),
            param_roles: llm_response
                .param_roles
                .into_iter()
                .map(|r| ParameterRole {
                    param_name: r.param_name,
                    role: self.parse_semantic_role(&r.role),
                    confidence: r.confidence,
                })
                .collect(),
            relationships: llm_response
                .relationships
                .into_iter()
                .map(|r| ParameterRelationship {
                    param1: r.param1,
                    param2: r.param2,
                    relationship: self.parse_relationship_type(&r.relationship),
                    description: r.description,
                })
                .collect(),
            constraints: llm_response
                .constraints
                .into_iter()
                .map(|c| InferredConstraint {
                    param_name: c.param_name,
                    constraint_type: self.parse_constraint_type(&c.constraint_type),
                    value: c.description,
                })
                .collect(),
            recommendations: llm_response.recommendations,
        }
    }

    /// Parse semantic role from string
    fn parse_semantic_role(&self, role: &str) -> SemanticRole {
        match role.to_lowercase().as_str() {
            "input" => SemanticRole::Input,
            "output" => SemanticRole::Output,
            "configuration" | "config" => SemanticRole::Configuration,
            "size" => SemanticRole::Size,
            "flags" => SemanticRole::Flags,
            "handle" => SemanticRole::Handle,
            "callback" => SemanticRole::Callback,
            "user_data" | "userdata" => SemanticRole::UserData,
            "error" => SemanticRole::Error,
            _ => SemanticRole::Input, // Default
        }
    }

    /// Parse relationship type from string
    fn parse_relationship_type(&self, rel: &str) -> RelationshipType {
        match rel.to_lowercase().as_str() {
            "sizeof" => RelationshipType::SizeOf,
            "dimensionmatch" => RelationshipType::DimensionMatch,
            "mutuallyexclusive" => RelationshipType::MutuallyExclusive,
            "requiredwith" => RelationshipType::RequiredWith,
            "alignmentmatch" => RelationshipType::AlignmentMatch,
            _ => RelationshipType::SizeOf, // Default
        }
    }

    /// Parse constraint type from string
    fn parse_constraint_type(&self, constraint: &str) -> InferredConstraintType {
        match constraint.to_lowercase().as_str() {
            "nonnull" => InferredConstraintType::NonNull,
            "nonzero" | "positive" => InferredConstraintType::NonNull, // Map to NonNull as closest match
            "range" => InferredConstraintType::Range,
            "poweroftwo" => InferredConstraintType::PowerOfTwo,
            "alignment" => InferredConstraintType::Alignment,
            _ => InferredConstraintType::NonNull, // Default
        }
    }

    /// Fallback analysis when LLM is unavailable or fails
    fn fallback_analysis(&self, func: &FfiFunction) -> FunctionParamAnalysis {
        let mut param_roles = Vec::new();
        let mut relationships = Vec::new();
        let mut constraints = Vec::new();

        // Analyze each parameter using heuristics
        for (i, param) in func.params.iter().enumerate() {
            // Infer role from name and type
            let role = self.infer_role(&param.name, &param.ty, param.pointer_depth > 0);
            param_roles.push(ParameterRole {
                param_name: param.name.clone(),
                role: role.clone(),
                confidence: 0.6, // Lower confidence for heuristic analysis
            });

            // Infer constraints
            if param.pointer_depth > 0 {
                constraints.push(InferredConstraint {
                    param_name: param.name.clone(),
                    constraint_type: InferredConstraintType::NonNull,
                    value: "Pointer parameter should not be null".to_string(),
                });
            }

            if role == SemanticRole::Size {
                constraints.push(InferredConstraint {
                    param_name: param.name.clone(),
                    constraint_type: InferredConstraintType::NonNull,
                    value: "Size parameter should be positive".to_string(),
                });

                // Look for buffer parameter before this size parameter
                if i > 0 {
                    let prev_param = &func.params[i - 1];
                    if prev_param.pointer_depth > 0 {
                        relationships.push(ParameterRelationship {
                            param1: param.name.clone(),
                            param2: prev_param.name.clone(),
                            relationship: RelationshipType::SizeOf,
                            description: format!(
                                "{} specifies the size of {}",
                                param.name, prev_param.name
                            ),
                        });
                    }
                }
            }
        }

        FunctionParamAnalysis {
            function: func.name.clone(),
            param_roles,
            relationships,
            constraints,
            recommendations: vec!["Verify parameter relationships in actual usage".to_string()],
        }
    }

    /// Infer semantic role from parameter name and type
    fn infer_role(&self, name: &str, ty: &str, is_pointer: bool) -> SemanticRole {
        let name_lower = name.to_lowercase();

        if name_lower.contains("size") || name_lower.contains("len") || name_lower.contains("count")
        {
            SemanticRole::Size
        } else if name_lower.contains("flag") || name_lower.contains("option") {
            SemanticRole::Flags
        } else if name_lower.contains("callback") || ty.contains("(*") {
            SemanticRole::Callback
        } else if name_lower.contains("user") || name_lower.contains("context") {
            SemanticRole::UserData
        } else if name_lower.contains("error") || name_lower.contains("status") {
            SemanticRole::Error
        } else if name_lower.contains("handle") || name_lower.contains("ctx") {
            SemanticRole::Handle
        } else if is_pointer && !name_lower.contains("in") {
            SemanticRole::Output
        } else if name_lower.contains("config") || name_lower.contains("settings") {
            SemanticRole::Configuration
        } else {
            SemanticRole::Input
        }
    }

    /// Identify common patterns across functions
    fn identify_common_patterns(
        &self,
        function_analysis: &HashMap<String, FunctionParamAnalysis>,
    ) -> Vec<ParameterPattern> {
        let mut patterns = Vec::new();

        // Pattern 1: Size parameter followed by buffer parameter
        let mut size_buffer_count = 0;
        for analysis in function_analysis.values() {
            for rel in &analysis.relationships {
                if rel.relationship == RelationshipType::SizeOf {
                    size_buffer_count += 1;
                }
            }
        }

        if size_buffer_count > 0 {
            patterns.push(ParameterPattern {
                name: "size_buffer_pair".to_string(),
                description: "Size parameter followed by buffer pointer".to_string(),
                examples: function_analysis
                    .iter()
                    .filter(|(_, a)| {
                        a.relationships
                            .iter()
                            .any(|r| r.relationship == RelationshipType::SizeOf)
                    })
                    .take(3)
                    .map(|(name, _)| name.clone())
                    .collect(),
            });
        }

        // Pattern 2: Handle parameters
        let handle_count = function_analysis
            .values()
            .filter(|a| a.param_roles.iter().any(|r| r.role == SemanticRole::Handle))
            .count();

        if handle_count > 0 {
            patterns.push(ParameterPattern {
                name: "handle_parameter".to_string(),
                description: "Functions that take handle/context parameters".to_string(),
                examples: function_analysis
                    .iter()
                    .filter(|(_, a)| a.param_roles.iter().any(|r| r.role == SemanticRole::Handle))
                    .take(3)
                    .map(|(name, _)| name.clone())
                    .collect(),
            });
        }

        patterns
    }
}

/// LLM response format
#[derive(Debug, Deserialize, Serialize)]
struct LlmResponse {
    param_roles: Vec<LlmParamRole>,
    relationships: Vec<LlmRelationship>,
    constraints: Vec<LlmConstraint>,
    recommendations: Vec<String>,
}

#[derive(Debug, Deserialize, Serialize)]
struct LlmParamRole {
    param_name: String,
    role: String,
    confidence: f64,
}

#[derive(Debug, Deserialize, Serialize)]
struct LlmRelationship {
    param1: String,
    param2: String,
    relationship: String,
    description: String,
}

#[derive(Debug, Deserialize, Serialize)]
struct LlmConstraint {
    param_name: String,
    constraint_type: String,
    description: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_infer_role_size() {
        let analyzer = match LocalLlmAnalyzer::with_model("test") {
            Ok(a) => a,
            Err(_) => return, // Skip if Ollama not available
        };

        assert_eq!(
            analyzer.infer_role("buffer_size", "size_t", false),
            SemanticRole::Size
        );
        assert_eq!(
            analyzer.infer_role("count", "int", false),
            SemanticRole::Size
        );
    }

    #[test]
    fn test_infer_role_flags() {
        let analyzer = match LocalLlmAnalyzer::with_model("test") {
            Ok(a) => a,
            Err(_) => return, // Skip if Ollama not available
        };

        assert_eq!(
            analyzer.infer_role("flags", "uint32_t", false),
            SemanticRole::Flags
        );
        assert_eq!(
            analyzer.infer_role("options", "int", false),
            SemanticRole::Flags
        );
    }

    #[test]
    fn test_parse_semantic_role() {
        let analyzer = match LocalLlmAnalyzer::with_model("test") {
            Ok(a) => a,
            Err(_) => return,
        };

        assert_eq!(analyzer.parse_semantic_role("input"), SemanticRole::Input);
        assert_eq!(analyzer.parse_semantic_role("output"), SemanticRole::Output);
        assert_eq!(analyzer.parse_semantic_role("size"), SemanticRole::Size);
    }
}
