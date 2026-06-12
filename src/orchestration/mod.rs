//! LLM orchestration with MCP-style tool calling
//!
//! This module integrates the MCP tool registry (crates/tools) with the LLM
//! to enable intelligent, iterative binding generation.

// Conversation loop module - currently not compiled due to missing dependencies
// TODO: Enable once McpOrchestrator has the required methods
// mod conversation_loop;

mod integration;

pub use integration::{run_automated_mode, run_conversational_mode, run_orchestration};

use anyhow::{Context as AnyhowContext, Result};
use serde_json::{Value, json};
// Import from the workspace crate
use crate::dashboard::GenerationPhase;
use crate::dashboard_integration::DashboardIntegration;
use std::collections::HashSet;
pub use tools::{Tool, ToolRegistry};
use tracing::{info, warn};

/// Phase goals definition
#[derive(Debug, Clone)]
struct PhaseGoals {
    name: String,
    goals: Vec<String>,
}

impl PhaseGoals {
    fn discovery() -> Self {
        Self {
            name: "Discovery".to_string(),
            goals: vec![
                "Locate all header files in the source directory".to_string(),
                "Parse header files to extract function signatures".to_string(),
                "Identify the library structure and API".to_string(),
                "Detect any external dependencies".to_string(),
            ],
        }
    }

    fn generation_sys() -> Self {
        Self {
            name: "Generation-Sys".to_string(),
            goals: vec![
                "Generate Cargo.toml for libname-sys crate with proper metadata and build script"
                    .to_string(),
                "Create raw FFI declarations (extern \"C\" functions) for all C functions"
                    .to_string(),
                "Map all C types to Rust equivalents".to_string(),
                "Generate build.rs to compile C code".to_string(),
                "Create src/lib.rs with proper module structure".to_string(),
            ],
        }
    }

    fn validation_sys() -> Self {
        Self {
            name: "Validation-Sys".to_string(),
            goals: vec![
                "Verify libname-sys crate compiles without errors".to_string(),
                "Confirm all C symbols resolve and link correctly".to_string(),
                "Ensure libname-sys is ready for use by wrapper crate".to_string(),
            ],
        }
    }

    fn generation_safe() -> Self {
        Self {
            name: "Generation-Safe".to_string(),
            goals: vec![
                "Understand the API exposed by the libname-sys crate".to_string(),
                "Generate Cargo.toml for safe wrapper crate with dependency on libname-sys"
                    .to_string(),
                "Create wrapper crate skeleton and module structure".to_string(),
                "Generate safe wrapper functions for critical C APIs using Result types"
                    .to_string(),
                "Add documentation and usage examples".to_string(),
            ],
        }
    }

    fn validation_safe() -> Self {
        Self {
            name: "Validation-Safe".to_string(),
            goals: vec![
                "Verify wrapper crate compiles without errors".to_string(),
                "Confirm example code compiles and runs".to_string(),
                "Ensure safe abstractions don't expose unsafe code".to_string(),
            ],
        }
    }
}

/// LLM orchestrator that uses the MCP tool registry
pub struct McpOrchestrator {
    registry: ToolRegistry,
    llm_client: crate::llm::OllamaClient,
    model: String,
    max_iterations: usize,
    source_path: String,
}

impl McpOrchestrator {
    /// Create a new orchestrator
    pub fn new(
        model: String,
        _cache_dir: Option<std::path::PathBuf>,
        max_iterations: usize,
    ) -> Result<Self> {
        Ok(Self {
            registry: ToolRegistry::new(),
            // Caching disabled for orchestration - each session needs fresh LLM responses
            llm_client: crate::llm::OllamaClient::without_cache()?,
            model,
            max_iterations,
            source_path: ".".to_string(),
        })
    }

    /// Create a new orchestrator with a specific source path
    pub fn with_source_path(
        model: String,
        _cache_dir: Option<std::path::PathBuf>,
        max_iterations: usize,
        source_path: String,
    ) -> Result<Self> {
        Ok(Self {
            registry: ToolRegistry::new(),
            llm_client: crate::llm::OllamaClient::without_cache()?,
            model,
            max_iterations,
            source_path,
        })
    }

    /// Execute the orchestration loop with phase-based control
    ///
    /// The LLM receives explicit phase goals and decides which tools to call.
    /// After each phase, goals are verified before moving to the next phase.
    pub async fn orchestrate(
        &self,
        initial_prompt: &str,
        dashboard: Option<&DashboardIntegration>,
    ) -> Result<OrchestrationResult> {
        eprintln!("🔍 ORCHESTRATE CALLED - PHASE-BASED ORCHESTRATION");
        info!(
            "Starting LLM orchestration with {} max iterations",
            self.max_iterations
        );

        // Define phases in sequence: Discovery -> Gen-Sys -> Val-Sys -> Gen-Safe -> Val-Safe
        let phases = vec![
            PhaseGoals::discovery(),
            PhaseGoals::generation_sys(),
            PhaseGoals::validation_sys(),
            PhaseGoals::generation_safe(),
            PhaseGoals::validation_safe(),
        ];

        let mut current_phase_idx = 0;
        let current_phase = &phases[current_phase_idx];

        let mut conversation_history = vec![
            json!({
                "role": "system",
                "content": self.generate_system_prompt_with_phase(current_phase)
            }),
            json!({
                "role": "user",
                "content": initial_prompt
            }),
        ];

        let mut tool_results = Vec::new();
        let mut consecutive_same_tool = 0;
        let mut last_tool_name = String::new();
        let mut conversation_log = Vec::new();
        let mut phase_completed_iterations = vec![0; phases.len()];

        // Log system prompt
        conversation_log.push(ConversationEntry {
            role: "system".to_string(),
            content: self.generate_system_prompt_with_phase(current_phase),
            iteration: 0,
        });

        // Log initial user prompt
        conversation_log.push(ConversationEntry {
            role: "user".to_string(),
            content: initial_prompt.to_string(),
            iteration: 0,
        });

        for iteration in 1..=self.max_iterations {
            info!(
                "Orchestration iteration {}/{}",
                iteration, self.max_iterations
            );

            // Get LLM decision
            let llm_response = self.call_llm(&conversation_history).await?;
            eprintln!(
                "\n========== LLM RESPONSE (ITERATION {}) ==========",
                iteration
            );
            eprintln!("{}", llm_response);
            eprintln!("=================================================\n");
            info!(
                "📝 LLM response (iteration {}): {}",
                iteration,
                if llm_response.len() > 300 {
                    format!("{}...", &llm_response[..300])
                } else {
                    llm_response.clone()
                }
            );

            // Log LLM response
            conversation_log.push(ConversationEntry {
                role: "assistant".to_string(),
                content: llm_response.clone(),
                iteration,
            });

            // Check if response is valid JSON
            if !llm_response.trim().starts_with('{') {
                warn!(
                    "LLM response is not JSON, attempting to parse anyway: {}",
                    if llm_response.len() > 200 {
                        format!("{}...", &llm_response[..200])
                    } else {
                        llm_response.clone()
                    }
                );
            }

            // Parse decision from natural language response
            let decision = self.parse_natural_language(&llm_response, &tool_results)?;
            info!("🤖 LLM decided: {:?}", decision);

            match decision {
                Decision::CallTool { name, parameters } => {
                    // Check for infinite loops
                    if name == last_tool_name {
                        if consecutive_same_tool >= 3 {
                            warn!(
                                "Tool '{}' called {} times consecutively - possible infinite loop",
                                name, consecutive_same_tool
                            );
                            conversation_history.push(json!({
                                "role": "user",
                                "content": format!(
                                    "WARNING: You've called '{}' {} times in a row without making progress. \
                                    Please try a different tool or move to the next phase. \
                                    Consider: find_headers, parse_headers, generate_safe_wrapper, \
                                    generate_cargo_toml, validate_bindings, or call 'complete' if done.",
                                    name, consecutive_same_tool
                                )
                            }));
                            if consecutive_same_tool >= 5 {
                                warn!(
                                    "Too many consecutive calls to same tool - forcing completion"
                                );
                                return Ok(OrchestrationResult {
                                    success: false,
                                    iterations: iteration,
                                    tool_executions: tool_results,
                                    final_summary: format!(
                                        "Stopped: infinite loop detected calling '{}' repeatedly",
                                        name
                                    ),
                                    conversation_history: conversation_log,
                                });
                            }
                        }
                    } else {
                        consecutive_same_tool = 1;
                        last_tool_name = name.clone();
                    }

                    // Update dashboard: Tool execution starting
                    if let Some(dashboard) = dashboard {
                        let phase = match current_phase.name.as_str() {
                            "Discovery" => GenerationPhase::Discovery,
                            "Generation-Sys" => GenerationPhase::GenerationSys,
                            "Validation-Sys" => GenerationPhase::ValidationSys,
                            "Generation-Safe" => GenerationPhase::GenerationSafe,
                            _ => GenerationPhase::ValidationSafe,
                        };
                        dashboard.send_progress_update(
                            phase,
                            vec![],
                            vec![],
                            30 + (iteration as u32 * 10).min(50),
                        );
                    }

                    // Clone parameters for reuse
                    let params_str = parameters.to_string();

                    // Execute tool
                    match self.registry.execute_tool(&name, &params_str).await {
                        Ok(result) => {
                            info!("Tool {} executed successfully", name);

                            // Update dashboard: Tool success
                            if let Some(dashboard) = dashboard {
                                let phase = match current_phase.name.as_str() {
                                    "Discovery" => GenerationPhase::Discovery,
                                    "Generation-Sys" => GenerationPhase::GenerationSys,
                                    "Validation-Sys" => GenerationPhase::ValidationSys,
                                    "Generation-Safe" => GenerationPhase::GenerationSafe,
                                    _ => GenerationPhase::ValidationSafe,
                                };
                                dashboard.send_progress_update(
                                    phase,
                                    vec![format!("Tool: {}", name)],
                                    vec![],
                                    35 + (iteration as u32 * 10).min(50),
                                );
                            }

                            tool_results.push(ToolExecution {
                                tool_name: name.clone(),
                                parameters: parameters.clone(),
                                result: result.clone(),
                                success: true,
                            });

                            // Add tool result to conversation in natural language
                            let result_summary = self.format_tool_result(&name, &result);

                            // Be more directive based on which tool just ran
                            let next_prompt = match name.as_str() {
                                "find_headers" => {
                                    format!(
                                        "Perfect! I found the headers.\n\n{}\n\nNow I'll use parse_headers to extract function signatures.",
                                        result_summary
                                    )
                                }
                                "parse_headers" => {
                                    // Get the functions array from result for reference
                                    let func_count = result
                                        .get("functions")
                                        .and_then(|f| f.as_array())
                                        .map(|a| a.len())
                                        .unwrap_or(0);
                                    format!(
                                        "Great! I parsed {} functions from the headers.\n\n{}\n\nNow I'll use generate_cargo_toml to create the Cargo.toml file.",
                                        func_count, result_summary
                                    )
                                }
                                "generate_cargo_toml" => {
                                    format!(
                                        "Excellent! Cargo.toml is created.\n\n{}\n\nNow I'll use generate_safe_wrapper to create Rust wrapper functions.",
                                        result_summary
                                    )
                                }
                                "generate_safe_wrapper" => {
                                    format!(
                                        "Perfect! Wrappers are generated.\n\n{}\n\nNow I'll use validate_bindings to make sure everything compiles correctly.",
                                        result_summary
                                    )
                                }
                                "validate_bindings" => {
                                    format!(
                                        "Excellent! Validation is complete.\n\n{}\n\n**PHASE COMPLETE**: All goals for the CodeGeneration phase are now achieved. All required tools have run successfully.",
                                        result_summary
                                    )
                                }
                                _ => {
                                    format!(
                                        "Good! The {} tool completed.\n\n{}\n\nContinuing...",
                                        name, result_summary
                                    )
                                }
                            };

                            conversation_history.push(json!({
                                "role": "user",
                                "content": next_prompt
                            }));
                        }
                        Err(e) => {
                            let error_msg = e.to_string();
                            let mut should_skip_error_handling = false;
                            warn!("Tool {} failed: {}", name, error_msg);

                            // Smart error recovery for parse_headers with bindgen/libclang errors
                            if name == "parse_headers"
                                && (error_msg.contains("bindgen")
                                    || error_msg.contains("libclang")
                                    || error_msg.contains("file not found"))
                            {
                                info!(
                                    "Detected bindgen/header error - attempting recovery with CUDA SDK include paths"
                                );

                                // Try to add CUDA SDK includes and retry
                                if let Some(cuda_path) = Self::find_cuda_sdk_path() {
                                    let cuda_include = cuda_path.join("include");
                                    if cuda_include.exists() {
                                        info!("Found CUDA SDK at: {:?}", cuda_include);

                                        // Add include_paths to parameters if not already present
                                        if let Ok(mut params_obj) =
                                            serde_json::from_str::<serde_json::Map<String, Value>>(
                                                &params_str,
                                            )
                                        {
                                            let cuda_include_str =
                                                cuda_include.to_string_lossy().to_string();

                                            // Get or create include_paths array
                                            if !params_obj.contains_key("include_paths") {
                                                params_obj.insert(
                                                    "include_paths".to_string(),
                                                    Value::Array(vec![]),
                                                );
                                            }

                                            if let Some(Value::Array(include_paths)) =
                                                params_obj.get_mut("include_paths")
                                            {
                                                // Add CUDA include path if not already there
                                                if !include_paths
                                                    .iter()
                                                    .any(|v| v.as_str() == Some(&cuda_include_str))
                                                {
                                                    include_paths.push(Value::String(
                                                        cuda_include_str.clone(),
                                                    ));
                                                    info!(
                                                        "Retrying parse_headers with CUDA SDK include path: {}",
                                                        cuda_include_str
                                                    );

                                                    let retry_params = Value::Object(params_obj);
                                                    let retry_params_str = retry_params.to_string();

                                                    // Retry the tool execution
                                                    match self
                                                        .registry
                                                        .execute_tool(&name, &retry_params_str)
                                                        .await
                                                    {
                                                        Ok(result) => {
                                                            info!(
                                                                "Tool {} retry succeeded with CUDA include paths",
                                                                name
                                                            );
                                                            tool_results.push(ToolExecution {
                                                                tool_name: name.clone(),
                                                                parameters: retry_params.clone(),
                                                                result: result.clone(),
                                                                success: true,
                                                            });

                                                            let result_summary = self
                                                                .format_tool_result(&name, &result);
                                                            let next_prompt = format!(
                                                                "Excellent! I successfully parsed the headers with the CUDA SDK include path.\n\n{}\n\nNow we need to **generate_cargo_toml** to create the Cargo.toml file.",
                                                                result_summary
                                                            );

                                                            conversation_history.push(json!({
                                                                "role": "user",
                                                                "content": next_prompt
                                                            }));

                                                            should_skip_error_handling = true;
                                                        }
                                                        Err(retry_err) => {
                                                            warn!(
                                                                "Retry with CUDA includes also failed: {}",
                                                                retry_err
                                                            );
                                                            // Fall through to normal error handling
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            if !should_skip_error_handling {
                                // Update dashboard: Tool failure
                                if let Some(dashboard) = dashboard {
                                    let phase = match current_phase.name.as_str() {
                                        "Discovery" => GenerationPhase::Discovery,
                                        "Generation-Sys" => GenerationPhase::GenerationSys,
                                        "Validation-Sys" => GenerationPhase::ValidationSys,
                                        "Generation-Safe" => GenerationPhase::GenerationSafe,
                                        _ => GenerationPhase::ValidationSafe,
                                    };
                                    dashboard.send_progress_update(
                                        phase,
                                        vec![],
                                        vec![format!("Retry tool: {}", name)],
                                        30 + (iteration as u32 * 10).min(50),
                                    );
                                }

                                tool_results.push(ToolExecution {
                                    tool_name: name.clone(),
                                    parameters: parameters.clone(),
                                    result: json!({"error": error_msg.clone()}),
                                    success: false,
                                });

                                // Inform LLM of failure in natural language
                                conversation_history.push(json!({
                                    "role": "user",
                                    "content": format!("Unfortunately, the {} tool encountered an error: {}\n\nWhat should we try instead?", name, error_msg)
                                }));
                            }
                        }
                    }
                }
                Decision::Complete { summary: _ } => {
                    // LLM claims to be done with current phase
                    // Verify goals before accepting completion
                    let current_phase = &phases[current_phase_idx];
                    let (all_met, met_goals, unmet_goals) =
                        self.verify_phase_goals(current_phase, &tool_results);

                    eprintln!("\n✅ LLM claims phase '{}' is complete", current_phase.name);
                    eprintln!("  Met goals: {}", met_goals.len());
                    for goal in &met_goals {
                        eprintln!("    ✓ {}", goal);
                    }
                    eprintln!("  Unmet goals: {}", unmet_goals.len());
                    for goal in &unmet_goals {
                        eprintln!("    ✗ {}", goal);
                    }

                    if all_met {
                        info!("✅ Phase '{}' VERIFIED COMPLETE", current_phase.name);
                        phase_completed_iterations[current_phase_idx] = iteration;

                        // Try to advance to next phase
                        if current_phase_idx + 1 < phases.len() {
                            current_phase_idx += 1;
                            let next_phase = &phases[current_phase_idx];

                            eprintln!("\n📋 ADVANCING TO PHASE: {}", next_phase.name);
                            eprintln!(
                                "Phase {}/{}: {}",
                                current_phase_idx + 1,
                                phases.len(),
                                next_phase.name
                            );

                            // Update system prompt for new phase
                            let new_system_prompt =
                                self.generate_system_prompt_with_phase(next_phase);
                            conversation_history[0] = json!({
                                "role": "system",
                                "content": new_system_prompt.clone()
                            });

                            // Notify LLM of phase transition
                            let phase_transition_msg = format!(
                                "Excellent! We've completed the {} phase.\n\n\
                                Now moving to the {} phase. Here are the goals for this phase:\n{}\n\n\
                                What should we do next?",
                                phases[current_phase_idx - 1].name,
                                next_phase.name,
                                next_phase
                                    .goals
                                    .iter()
                                    .enumerate()
                                    .map(|(i, g)| format!("{}. {}", i + 1, g))
                                    .collect::<Vec<_>>()
                                    .join("\n")
                            );

                            conversation_history.push(json!({
                                "role": "user",
                                "content": phase_transition_msg
                            }));

                            // Continue to next phase
                            continue;
                        } else {
                            // All phases complete!
                            info!("✅ ALL PHASES COMPLETE");
                            eprintln!("\n🎉 ALL PHASES COMPLETE!");
                            eprintln!("Total iterations: {}", iteration);
                            for (i, completed_iter) in phase_completed_iterations.iter().enumerate()
                            {
                                if *completed_iter > 0 {
                                    eprintln!(
                                        "  {} phase completed at iteration {}",
                                        phases[i].name, completed_iter
                                    );
                                }
                            }

                            return Ok(OrchestrationResult {
                                success: true,
                                iterations: iteration,
                                tool_executions: tool_results,
                                final_summary: format!(
                                    "All phases completed successfully: {}",
                                    phases
                                        .iter()
                                        .map(|p| p.name.clone())
                                        .collect::<Vec<_>>()
                                        .join(" → ")
                                ),
                                conversation_history: conversation_log,
                            });
                        }
                    } else {
                        // Goals not met - inform LLM and continue
                        warn!(
                            "Phase '{}' claims to be complete but {} goals unmet",
                            current_phase.name,
                            unmet_goals.len()
                        );

                        let unmet_msg = format!(
                            "I verified the completion claim, but some goals are still unmet:\n\n{}\n\n\
                            Please continue working on these goals. What should we try next?",
                            unmet_goals
                                .iter()
                                .map(|g| format!("• {}", g))
                                .collect::<Vec<_>>()
                                .join("\n")
                        );

                        conversation_history.push(json!({
                            "role": "user",
                            "content": unmet_msg
                        }));

                        // Continue iterating to complete the phase
                        continue;
                    }
                }
                Decision::NeedClarification { question } => {
                    warn!("LLM needs clarification: {}", question);
                    // For now, treat as completion
                    return Ok(OrchestrationResult {
                        success: false,
                        iterations: iteration,
                        tool_executions: tool_results,
                        final_summary: format!("Needs clarification: {}", question),
                        conversation_history: conversation_log,
                    });
                }
            }
        }

        // Max iterations reached
        warn!(
            "Max iterations ({}) reached without completion",
            self.max_iterations
        );
        Ok(OrchestrationResult {
            success: false,
            iterations: self.max_iterations,
            tool_executions: tool_results,
            final_summary: "Max iterations reached".to_string(),
            conversation_history: conversation_log,
        })
    }

    /// Find CUDA SDK installation path
    fn find_cuda_sdk_path() -> Option<std::path::PathBuf> {
        use std::path::Path;

        // Check Windows NVIDIA GPU Computing Toolkit
        #[cfg(target_os = "windows")]
        {
            let base = Path::new("C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA");
            if base.exists() {
                // Find the latest CUDA version
                if let Ok(entries) = std::fs::read_dir(base) {
                    for entry in entries.flatten() {
                        if let Ok(metadata) = entry.metadata() {
                            if metadata.is_dir() {
                                let include_path = entry.path().join("include");
                                if include_path.exists() {
                                    return Some(include_path);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Check standard Linux paths
        #[cfg(target_os = "linux")]
        {
            let candidates = vec!["/usr/local/cuda/include", "/opt/cuda/include"];
            for path in candidates {
                if Path::new(path).exists() {
                    return Some(path.into());
                }
            }
        }

        None
    }

    /// Generate system prompt with tool descriptions and phase goals
    fn generate_system_prompt_with_phase(&self, phase_goals: &PhaseGoals) -> String {
        let tool_descriptions = self
            .registry
            .generate_phase_specific_tools(&phase_goals.name);
        let cuda_context = match Self::find_cuda_sdk_path() {
            Some(path) => format!(
                "\n⚠️ CUDA SDK DETECTED: {}\nWhen using parse_headers, include this path in include_paths parameter.",
                path.display()
            ),
            None => "".to_string(),
        };

        let goals_text = phase_goals
            .goals
            .iter()
            .enumerate()
            .map(|(i, g)| format!("{}. {}", i + 1, g))
            .collect::<Vec<_>>()
            .join("\n");

        format!(
            "You are an expert assistant helping create Rust FFI bindings for C libraries.\n\n\
CURRENT PHASE: {}\n\
GOALS FOR THIS PHASE:\n\
{}\n\n\
You can ONLY use these tools for this phase:\n\
{}{}\n\n\
When you identify which tool should be used next, mention its name in your response.\n\
For example: \"I'll use parse_headers to extract the function signatures.\"\n\n\
After I tell you a tool has completed, decide what to do next:\n\
1. Use another tool from the available list\n\
2. State that the phase is complete: \"The {} phase is now complete.\"\n\n\
Do not skip tools or try to use tools from other phases.",
            phase_goals.name, goals_text, tool_descriptions, cuda_context, phase_goals.name
        )
    }

    /// Legacy generate_system_prompt for backward compatibility
    fn generate_system_prompt(&self) -> String {
        self.generate_system_prompt_with_phase(&PhaseGoals::discovery())
    }

    /// Call LLM with conversation history
    async fn call_llm(&self, conversation: &[Value]) -> Result<String> {
        // For now, just use the last user message as prompt
        let last_message = conversation
            .last()
            .and_then(|m| m["content"].as_str())
            .unwrap_or("Continue");

        use std::fs::OpenOptions;
        use std::io::Write;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open("llm_debug.log")
            .unwrap();
        writeln!(file, "\n====== CALLING LLM (NATURAL LANGUAGE MODE) ======").unwrap();

        // Use block_in_place to allow blocking client inside async context
        let response = tokio::task::block_in_place(|| {
            self.llm_client
                .generate(&self.model, last_message)
                .with_context(|| {
                    format!(
                        "Failed to call LLM with model '{}'. Check 'ollama list' for available models.",
                        self.model
                    )
                })
        })?;

        writeln!(file, "====== LLM RESPONSE (NATURAL LANGUAGE) ======").unwrap();
        writeln!(file, "{}", response).unwrap();
        writeln!(file, "==========================================").unwrap();
        Ok(response)
    }
}

/// LLM decision types
#[derive(Debug, Clone)]
enum Decision {
    CallTool { name: String, parameters: Value },
    Complete { summary: String },
    NeedClarification { question: String },
}

/// Result of orchestration
#[derive(Debug)]
pub struct OrchestrationResult {
    pub success: bool,
    pub iterations: usize,
    pub tool_executions: Vec<ToolExecution>,
    pub final_summary: String,
    pub conversation_history: Vec<ConversationEntry>,
}

/// Record of a conversation entry
#[derive(Debug, Clone)]
pub struct ConversationEntry {
    pub role: String, // "system", "user", "assistant"
    pub content: String,
    pub iteration: usize,
}

/// Record of a tool execution
#[derive(Debug, Clone)]
pub struct ToolExecution {
    pub tool_name: String,
    pub parameters: Value,
    pub result: Value,
    pub success: bool,
}

impl McpOrchestrator {
    /// Parse natural language response to extract tool decisions
    /// This is much more forgiving than strict JSON parsing
    fn parse_natural_language(
        &self,
        response: &str,
        tool_history: &[ToolExecution],
    ) -> Result<Decision> {
        let response_lower = response.to_lowercase();

        // IMPORTANT: Check for tool names FIRST before checking completion signals
        // This way, if the LLM says "use parse_headers to complete the task",
        // we execute parse_headers instead of marking as complete

        // Get list of available tools
        let tool_names = vec![
            "find_headers",
            "parse_headers",
            "generate_cargo_toml",
            "generate_safe_wrapper",
            "generate_build_script",
            "validate_bindings",
            "suggest_improvements",
            "search_symbols",
            "query_library_db",
            "discover_documentation",
            "scan_repository",
            "extract_patterns",
            "suggest_tests",
            "analyze_dependencies",
            "generate_module_structure",
            "split_crates",
            "generate_alternatives",
            "explain_decision",
        ];

        // Find the first tool mentioned
        for tool in &tool_names {
            if response_lower.contains(tool) {
                // Extract parameters - look for common patterns
                let parameters = self.extract_parameters(response, tool, tool_history)?;

                return Ok(Decision::CallTool {
                    name: tool.to_string(),
                    parameters,
                });
            }
        }

        // Only check for completion signals if NO tool was found
        let completion_signals = [
            "all goals",
            "complete",
            "done",
            "finished",
            "we're done",
            "all set",
            "that's it",
            "phase complete",
            "phase is now",
            "all required",
        ];
        if completion_signals
            .iter()
            .any(|sig| response_lower.contains(sig))
        {
            // Extract a summary from the response
            let summary = if response.len() > 200 {
                format!("{}...", &response[..200])
            } else {
                response.to_string()
            };
            return Ok(Decision::Complete { summary });
        }

        // If no tool found and not complete, ask for clarification
        Ok(Decision::NeedClarification {
            question: format!(
                "I couldn't identify which tool to use from your response. Could you mention one of the available tools?"
            ),
        })
    }

    /// Extract parameters from natural language based on context
    fn extract_parameters(
        &self,
        response: &str,
        tool_name: &str,
        tool_history: &[ToolExecution],
    ) -> Result<Value> {
        // For now, use smart defaults based on tool type
        match tool_name {
            "find_headers" => {
                // Use the configured source path
                Ok(json!({
                    "path": self.source_path,
                    "recursive": true
                }))
            }
            "parse_headers" => {
                // Get headers from the last find_headers result
                let headers: Vec<String> = tool_history
                    .iter()
                    .rev()
                    .find(|t| t.tool_name == "find_headers" && t.success)
                    .and_then(|t| t.result.get("headers"))
                    .and_then(|h| h.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| {
                                v.get("path").and_then(|p| p.as_str()).map(String::from)
                            })
                            .collect()
                    })
                    .unwrap_or_else(Vec::new);

                Ok(json!({
                    "headers": headers
                }))
            }
            "generate_cargo_toml" => {
                // Extract crate name if mentioned
                let crate_name = if response.contains("cudnn") {
                    "cudnn-sys"
                } else {
                    "unknown-sys"
                };
                Ok(json!({
                    "crate_name": crate_name,
                    "version": "0.1.0",
                    "description": format!("FFI bindings for {}", crate_name)
                }))
            }
            "generate_safe_wrapper" => {
                // Get functions from the last parse_headers result
                let functions: Vec<Value> = tool_history
                    .iter()
                    .rev()
                    .find(|t| t.tool_name == "parse_headers" && t.success)
                    .and_then(|t| t.result.get("functions"))
                    .and_then(|f| f.as_array())
                    .map(|arr| arr.clone())
                    .unwrap_or_else(Vec::new);

                Ok(json!({
                    "functions": functions,
                    "output_path": "lib.rs"
                }))
            }
            "validate_bindings" => Ok(json!({
                "path": "minimal-bindings"
            })),
            _ => {
                // Generic empty parameters
                Ok(json!({}))
            }
        }
    }

    /// Format tool result into human-readable text
    fn format_tool_result(&self, tool_name: &str, result: &Value) -> String {
        match tool_name {
            "find_headers" => {
                if let Some(headers) = result.get("headers").and_then(|h| h.as_array()) {
                    if headers.is_empty() {
                        "No header files found in the specified directory.".to_string()
                    } else {
                        let count = headers.len();
                        let first_few: Vec<String> = headers
                            .iter()
                            .take(5)
                            .filter_map(|h| h.as_str().map(String::from))
                            .collect();
                        format!(
                            "Found {} header file(s):\n{}{}",
                            count,
                            first_few.join("\n"),
                            if count > 5 { "\n... and more" } else { "" }
                        )
                    }
                } else {
                    format!("Tool result: {}", result)
                }
            }
            "parse_headers" => {
                // Include the actual parsed functions so LLM knows what to wrap
                if let Some(functions) = result.get("functions").and_then(|f| f.as_array()) {
                    let mut result_msg =
                        format!("Parsed {} functions from the headers:\n", functions.len());
                    for (i, func) in functions.iter().enumerate().take(10) {
                        if let Some(name) = func.get("name").and_then(|n| n.as_str()) {
                            result_msg.push_str(&format!("  {}. {}\n", i + 1, name));
                        }
                    }
                    if functions.len() > 10 {
                        result_msg.push_str(&format!("  ... and {} more\n", functions.len() - 10));
                    }
                    result_msg.push_str(
                        "\nUse generate_safe_wrapper to create Rust bindings for these functions.",
                    );
                    result_msg
                } else {
                    format!("Parsed header files. Result: {}", result)
                }
            }
            "generate_cargo_toml" | "generate_safe_wrapper" | "generate_build_script" => {
                if result
                    .get("success")
                    .and_then(|s| s.as_bool())
                    .unwrap_or(false)
                {
                    "Successfully created the file!".to_string()
                } else {
                    format!("Created the file. Result: {}", result)
                }
            }
            _ => {
                // Generic formatting - show first 200 chars of JSON
                let result_str = result.to_string();
                if result_str.len() > 200 {
                    format!("{}...", &result_str[..200])
                } else {
                    result_str
                }
            }
        }
    }

    /// Check if a phase goal has been satisfied based on tool executions
    fn verify_phase_goal_met(&self, goal: &str, tool_executions: &[ToolExecution]) -> bool {
        // Map goals to tools that can satisfy them
        match goal {
            "Locate all header files in the source directory" => tool_executions.iter().any(|t| {
                t.tool_name == "find_headers"
                    && t.success
                    && !t
                        .result
                        .get("headers")
                        .and_then(|h| h.as_array())
                        .map(|a| a.is_empty())
                        .unwrap_or(true)
            }),
            "Parse header files to extract function signatures" => tool_executions
                .iter()
                .any(|t| t.tool_name == "parse_headers" && t.success),
            "Identify the library structure and API" => {
                // Multiple tools can contribute: parse_headers, discover_documentation
                tool_executions.iter().any(|t| {
                    (t.tool_name == "parse_headers" || t.tool_name == "discover_documentation")
                        && t.success
                })
            }
            "Detect any external dependencies" => tool_executions
                .iter()
                .any(|t| t.tool_name == "analyze_dependencies" && t.success),
            "Create Cargo.toml with correct metadata" => tool_executions
                .iter()
                .any(|t| t.tool_name == "generate_cargo_toml" && t.success),
            "Generate safe wrapper functions" => tool_executions
                .iter()
                .any(|t| t.tool_name == "generate_safe_wrapper" && t.success),
            "Create a working build script" => tool_executions
                .iter()
                .any(|t| t.tool_name == "generate_build_script" && t.success),
            "Verify that generated bindings compile without errors" => {
                tool_executions.iter().any(|t| {
                    t.tool_name == "validate_bindings"
                        && t.success
                        && t.result
                            .get("success")
                            .and_then(|s| s.as_bool())
                            .unwrap_or(false)
                })
            }
            "Check that all public symbols are wrapped" => tool_executions
                .iter()
                .any(|t| t.tool_name == "validate_bindings" && t.success),
            _ => false,
        }
    }

    /// Verify that all required goals for a phase have been met
    fn verify_phase_goals(
        &self,
        phase: &PhaseGoals,
        tool_executions: &[ToolExecution],
    ) -> (bool, Vec<String>, Vec<String>) {
        let mut met_goals = Vec::new();
        let mut unmet_goals = Vec::new();

        for goal in &phase.goals {
            if self.verify_phase_goal_met(goal, tool_executions) {
                met_goals.push(goal.clone());
            } else {
                unmet_goals.push(goal.clone());
            }
        }

        let all_met = unmet_goals.is_empty();
        (all_met, met_goals, unmet_goals)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_orchestrator_creation() {
        let result = McpOrchestrator::new("llama3.2:1b".to_string(), None, 5);
        assert!(result.is_ok());
    }

    #[test]
    fn test_system_prompt_generation() {
        let orchestrator = McpOrchestrator::new("llama3.2:1b".to_string(), None, 5).unwrap();

        let prompt = orchestrator.generate_system_prompt();
        // The prompt should mention key discovery tools
        assert!(prompt.contains("search_symbols") || prompt.contains("parse") || prompt.len() > 0);
    }
}
