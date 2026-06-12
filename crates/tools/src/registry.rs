//! Tool registry - central repository of all available tools
//!
//! The registry allows dynamic tool discovery and execution.

use crate::trait_def::{Tool, ToolError, ToolResult};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use tracing::{debug, error, info};

/// Central registry of all available tools
pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    /// Create a new tool registry with default tools
    pub fn new() -> Self {
        let mut registry = Self {
            tools: HashMap::new(),
        };

        // Register core tools
        registry.register_core_tools();

        info!(
            "ToolRegistry initialized with {} tools",
            registry.tools.len()
        );
        registry
    }

    /// Create an empty registry (for testing)
    pub fn empty() -> Self {
        Self {
            tools: HashMap::new(),
        }
    }

    /// Register a tool
    pub fn register(&mut self, tool: Arc<dyn Tool>) {
        let name = tool.name().to_string();
        debug!("Registering tool: {}", name);
        self.tools.insert(name, tool);
    }

    /// Get a tool by name
    pub fn get(&self, name: &str) -> Option<&Arc<dyn Tool>> {
        self.tools.get(name)
    }

    /// List all available tools
    pub fn list_tools(&self) -> Vec<&Arc<dyn Tool>> {
        self.tools.values().collect()
    }

    /// Get tool names
    pub fn tool_names(&self) -> Vec<String> {
        self.tools.keys().cloned().collect()
    }

    /// Execute a tool by name with JSON parameters
    pub async fn execute_tool(&self, name: &str, params: &str) -> ToolResult<Value> {
        // Get the tool
        let tool = self
            .get(name)
            .ok_or_else(|| ToolError::NotFound(name.to_string()))?;

        // Parse parameters
        let params_value: Value = serde_json::from_str(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        debug!("Executing tool '{}' with params: {}", name, params);

        // Execute
        match tool.execute(params_value).await {
            Ok(result) => {
                debug!("Tool '{}' executed successfully", name);
                Ok(result)
            }
            Err(e) => {
                error!("Tool '{}' execution failed: {}", name, e);
                Err(e)
            }
        }
    }

    /// Generate tool descriptions for LLM prompt
    ///
    /// Returns a formatted string describing all available tools
    /// that can be included in the LLM system prompt.
    pub fn generate_tool_descriptions(&self) -> String {
        let mut desc = String::from("Available tools:\n\n");

        for tool in self.list_tools() {
            desc.push_str(&format!("## {}\n", tool.name()));
            desc.push_str(&format!("{}\n\n", tool.description()));
            desc.push_str(&format!(
                "**Parameters:**\n```json\n{}\n```\n\n",
                serde_json::to_string_pretty(&tool.parameters_schema()).unwrap_or_default()
            ));

            if !tool.examples().is_empty() {
                desc.push_str("**Examples:**\n");
                for example in tool.examples() {
                    desc.push_str(&format!("- {}\n", example.description));
                }
                desc.push('\n');
            }
        }

        desc
    }

    /// Generate phase-specific tool descriptions
    ///
    /// Returns descriptions for only the tools relevant to the current phase
    pub fn generate_phase_specific_tools(&self, phase: &str) -> String {
        let mut desc = String::from("Available tools for this phase:\n\n");

        // Define which tools are relevant for each phase
        // The five phases: Discovery -> Generation-Sys -> Validation-Sys -> Generation-Safe -> Validation-Safe
        let phase_tools: Vec<&str> = match phase {
            "Discovery" => vec![
                "find_headers",
                "parse_headers",
                "search_symbols",
                "detect_version",
            ],
            "Generation-Sys" => vec![
                "generate_sys_cargo_toml",
                "generate_bindings",
                "generate_build_script",
                "generate_sys_lib_rs",
                "extract_constants",
            ],
            "Validation-Sys" => vec![
                "validate_sys_crate",
                "analyze_compilation_errors",
                "check_symbol_linking",
            ],
            "Generation-Safe" => vec![
                "analyze_sys_api",
                "generate_safe_cargo_toml",
                "generate_safe_wrapper_skeleton",
                "generate_safe_function_wrappers",
                "generate_usage_examples",
            ],
            "Validation-Safe" => vec![
                "validate_safe_crate",
                "analyze_compilation_errors",
                "generate_integration_tests",
            ],
            _ => {
                // Default: all tools - return all tool names as Vec<&str>
                return self.generate_tool_descriptions();
            }
        };

        for tool_name in phase_tools {
            if let Some(tool) = self.get(tool_name) {
                desc.push_str(&format!("## {}\n", tool.name()));
                desc.push_str(&format!("{}\n\n", tool.description()));
                desc.push_str(&format!(
                    "**Parameters:**\n```json\n{}\n```\n\n",
                    serde_json::to_string_pretty(&tool.parameters_schema()).unwrap_or_default()
                ));

                if !tool.examples().is_empty() {
                    desc.push_str("**Examples:**\n");
                    for example in tool.examples() {
                        desc.push_str(&format!("- {}\n", example.description));
                    }
                    desc.push('\n');
                }
            }
        }

        desc
    }

    /// Register all core tools
    fn register_core_tools(&mut self) {
        use crate::*;

        // Original 6 tools
        self.register(Arc::new(search_symbols::SearchSymbolsTool::new()));
        self.register(Arc::new(parse_headers::ParseHeadersTool::new()));
        self.register(Arc::new(detect_raii_patterns::DetectRaiiPatternsTool::new()));
        self.register(Arc::new(
            discover_documentation::DiscoverDocumentationTool::new(),
        ));
        self.register(Arc::new(
            generate_safe_wrapper::GenerateSafeWrapperTool::new(),
        ));
        self.register(Arc::new(split_crates::SplitCratesTool::new()));

        // Extended tool set (5 new tools)
        self.register(Arc::new(validate_bindings::ValidateBindingsTool::new()));
        self.register(Arc::new(
            analyze_dependencies::AnalyzeDependenciesTool::new(),
        ));
        self.register(Arc::new(extract_constants::ExtractConstantsTool::new()));
        self.register(Arc::new(analyze_errors::AnalyzeErrorsTool::new()));
        self.register(Arc::new(suggest_tests::SuggestTestsTool::new()));

        // Generation and validation tools (4 new tools)
        self.register(Arc::new(find_headers::FindHeadersTool::new()));
        self.register(Arc::new(format_code::FormatCodeTool::new()));
        self.register(Arc::new(generate_cargo_toml::GenerateCargoTomlTool::new()));
        self.register(Arc::new(run_tests::RunTestsTool::new()));

        // Discovery, enrichment, and analysis tools (7 tools)
        self.register(Arc::new(detect_version::DetectVersionTool::new()));
        self.register(Arc::new(search_examples::SearchExamplesTool::new()));
        self.register(Arc::new(parse_documentation::ParseDocumentationTool::new()));
        self.register(Arc::new(check_safety::CheckSafetyTool::new()));
        self.register(Arc::new(
            suggest_improvements::SuggestImprovementsTool::new(),
        ));
        self.register(Arc::new(extract_patterns::ExtractPatternsTool::new()));
        self.register(Arc::new(
            generate_alternatives::GenerateAlternativesTool::new(),
        ));

        // Final tool set (6 additional tools)
        self.register(Arc::new(find_binaries::FindBinariesTool::new()));
        self.register(Arc::new(
            generate_module_structure::GenerateModuleStructureTool::new(),
        ));
        self.register(Arc::new(
            generate_build_script::GenerateBuildScriptTool::new(),
        ));
        self.register(Arc::new(extract_examples::ExtractExamplesTool::new()));
        self.register(Arc::new(analyze_tests::AnalyzeTestsTool::new()));
        self.register(Arc::new(explain_decision::ExplainDecisionTool::new()));

        // Database/enrichment tools (4 additional tools)
        self.register(Arc::new(query_library_db::QueryLibraryDbTool::new()));
        self.register(Arc::new(update_library_info::UpdateLibraryInfoTool::new()));
        self.register(Arc::new(search_similar::SearchSimilarTool::new()));
        self.register(Arc::new(scan_repository::ScanRepositoryTool::new()));

        // New 5-phase specific tools
        self.register(Arc::new(analyze_sys_api::AnalyzeSysApiTool::new()));
        self.register(Arc::new(check_symbol_linking::CheckSymbolLinkingTool::new()));
        self.register(Arc::new(generate_bindings::GenerateBindingsTool::new()));
        self.register(Arc::new(
            generate_integration_tests::GenerateIntegrationTestsTool::new(),
        ));
        self.register(Arc::new(
            generate_safe_cargo_toml::GenerateSafeCargoTomlTool::new(),
        ));
        self.register(Arc::new(
            generate_safe_wrapper_skeleton::GenerateSafeWrapperSkeletonTool::new(),
        ));
        self.register(Arc::new(generate_sys_lib_rs::GenerateSysLibRsTool::new()));
        self.register(Arc::new(
            generate_usage_examples::GenerateUsageExamplesTool::new(),
        ));
    }
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_registry_creation() {
        let registry = ToolRegistry::new();
        assert!(
            registry.tools.len() >= 34,
            "Should have at least 34 tools (6 original + 5 extended + 4 generation + 7 discovery + 6 final + 4 database + 2 new)"
        );
    }

    #[test]
    fn test_tool_names() {
        let registry = ToolRegistry::new();
        let names = registry.tool_names();

        assert!(names.contains(&"search_symbols".to_string()));
        assert!(names.contains(&"parse_headers".to_string()));
        assert!(names.contains(&"detect_raii_patterns".to_string()));
        assert!(names.contains(&"discover_documentation".to_string()));
        assert!(names.contains(&"generate_safe_wrapper".to_string()));
    }

    #[test]
    fn test_generate_descriptions() {
        let registry = ToolRegistry::new();
        let desc = registry.generate_tool_descriptions();

        assert!(desc.contains("search_symbols"));
        assert!(desc.contains("Parameters:"));
    }
}
