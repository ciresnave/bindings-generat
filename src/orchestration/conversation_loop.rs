// src/orchestration/conversation_loop.rs
// Human-in-the-loop conversation orchestration

use anyhow::{Context, Result};
use serde_json::json;
use tracing::{info, warn};
use uuid::Uuid;

use crate::dashboard::{
    ChatManager, ChatMessage, ChatRole, GenerationPhase, ToolResult, ToolSuggestion, UserAction,
};
use crate::orchestration::{Decision, McpOrchestrator, ToolExecution};

impl McpOrchestrator {
    /// Run orchestration in conversation mode with human in the loop
    pub async fn orchestrate_conversational(
        &self,
        initial_prompt: &str,
        phase: GenerationPhase,
        chat_manager: &ChatManager,
    ) -> Result<Vec<ToolExecution>> {
        info!(
            "🗣️ Starting conversational orchestration for phase: {}",
            phase.as_str()
        );

        // Initialize conversation with system prompt
        let system_prompt = self.generate_conversational_system_prompt(phase);
        let system_msg = ChatMessage {
            id: Uuid::new_v4().to_string(),
            role: ChatRole::System,
            content: system_prompt.clone(),
            timestamp: chrono::Utc::now(),
            iteration: 0,
            suggested_tools: Vec::new(),
            tool_result: None,
        };
        chat_manager.add_message(system_msg);

        // Add initial user prompt (the phase goal)
        let initial_msg = ChatMessage {
            id: Uuid::new_v4().to_string(),
            role: ChatRole::User,
            content: initial_prompt.to_string(),
            timestamp: chrono::Utc::now(),
            iteration: 0,
            suggested_tools: Vec::new(),
            tool_result: None,
        };
        chat_manager.add_message(initial_msg);

        let mut conversation_history = vec![
            json!({
                "role": "system",
                "content": system_prompt
            }),
            json!({
                "role": "user",
                "content": initial_prompt
            }),
        ];

        let mut tool_results = Vec::new();
        let mut iteration = 0;

        // Main conversation loop
        loop {
            iteration += 1;
            if iteration > self.max_iterations {
                warn!("Reached max iterations ({}) - stopping", self.max_iterations);
                break;
            }

            // Get LLM response
            info!("📨 Getting LLM response (iteration {})", iteration);
            let llm_response = self.call_llm(&conversation_history)?;

            // Parse for tool suggestions and explanations
            let suggested_tools = self.extract_tool_suggestions(&llm_response, &tool_results);

            // Create assistant message
            let assistant_msg = ChatMessage {
                id: Uuid::new_v4().to_string(),
                role: ChatRole::Assistant,
                content: llm_response.clone(),
                timestamp: chrono::Utc::now(),
                iteration,
                suggested_tools: suggested_tools.clone(),
                tool_result: None,
            };
            chat_manager.add_message(assistant_msg.clone());

            // Add to conversation history
            conversation_history.push(json!({
                "role": "assistant",
                "content": llm_response
            }));

            // Check if LLM thinks it's done
            let llm_wants_completion = self.check_completion_signals(&llm_response);

            // If no tools suggested and LLM wants to complete, we might be done
            if suggested_tools.is_empty() && llm_wants_completion {
                info!("✅ LLM indicates completion with no pending tools");

                // Still ask user to confirm
                chat_manager.set_awaiting_input(true);
                let action = chat_manager.wait_for_user_action().await;
                chat_manager.set_awaiting_input(false);

                match action {
                    Some(UserAction::Complete) => {
                        info!("👤 User confirmed completion");
                        break;
                    }
                    Some(UserAction::Message(msg)) => {
                        // User wants to continue
                        conversation_history.push(json!({
                            "role": "user",
                            "content": msg
                        }));
                        let user_msg = ChatMessage {
                            id: Uuid::new_v4().to_string(),
                            role: ChatRole::User,
                            content: msg,
                            timestamp: chrono::Utc::now(),
                            iteration,
                            suggested_tools: Vec::new(),
                            tool_result: None,
                        };
                        chat_manager.add_message(user_msg);
                        continue;
                    }
                    _ => {
                        // Treat as completion
                        break;
                    }
                }
            }

            // Wait for user action
            info!("⏸️ Waiting for user action...");
            chat_manager.set_awaiting_input(true);
            let action = chat_manager.wait_for_user_action().await;
            chat_manager.set_awaiting_input(false);

            match action {
                Some(UserAction::Message(msg)) => {
                    info!("👤 User sent message: {}", msg);
                    conversation_history.push(json!({
                        "role": "user",
                        "content": msg
                    }));
                    let user_msg = ChatMessage {
                        id: Uuid::new_v4().to_string(),
                        role: ChatRole::User,
                        content: msg,
                        timestamp: chrono::Utc::now(),
                        iteration,
                        suggested_tools: Vec::new(),
                        tool_result: None,
                    };
                    chat_manager.add_message(user_msg);
                }

                Some(UserAction::ApproveTool {
                    tool_name,
                    parameters,
                }) => {
                    info!("👤 User approved tool: {}", tool_name);

                    // Execute the tool
                    let start_time = std::time::Instant::now();
                    let params = if let Some(p) = parameters {
                        p
                    } else {
                        // Use smart defaults from suggestion or context
                        self.extract_parameters(&llm_response, &tool_name, &tool_results)?
                    };

                    let result = self
                        .execute_tool(&tool_name, params.clone())
                        .context("Failed to execute tool")?;

                    let duration = start_time.elapsed().as_millis() as u64;
                    let formatted = self.format_tool_result(&tool_name, &result);

                    let tool_result = ToolResult {
                        tool_name: tool_name.clone(),
                        success: true,
                        output: serde_json::to_string_pretty(&result)?,
                        formatted_result: formatted.clone(),
                        duration_ms: duration,
                        error: None,
                    };

                    // Add tool result message
                    let tool_msg = ChatMessage {
                        id: Uuid::new_v4().to_string(),
                        role: ChatRole::Tool,
                        content: formatted.clone(),
                        timestamp: chrono::Utc::now(),
                        iteration,
                        suggested_tools: Vec::new(),
                        tool_result: Some(tool_result.clone()),
                    };
                    chat_manager.add_message(tool_msg);

                    // Add to conversation history
                    conversation_history.push(json!({
                        "role": "user",
                        "content": formatted
                    }));

                    // Track execution
                    tool_results.push(ToolExecution {
                        tool_name: tool_name.clone(),
                        parameters: params,
                        result,
                        success: true,
                    });

                    info!("✅ Tool {} executed successfully", tool_name);
                }

                Some(UserAction::SkipPhase) => {
                    info!("👤 User requested to skip to next phase");
                    break;
                }

                Some(UserAction::Complete) => {
                    info!("👤 User marked phase as complete");
                    break;
                }

                Some(UserAction::Pause) => {
                    info!("⏸️ User paused workflow");
                    chat_manager.set_paused(true);
                    // Wait for resume
                    loop {
                        if let Some(UserAction::Resume) = chat_manager.wait_for_user_action().await
                        {
                            info!("▶️ User resumed workflow");
                            chat_manager.set_paused(false);
                            break;
                        }
                    }
                }

                Some(UserAction::Resume) => {
                    // Already handled above
                }

                None => {
                    warn!("❌ No user action received - ending conversation");
                    break;
                }
            }
        }

        chat_manager.set_complete();
        info!(
            "🏁 Conversational orchestration complete. Executed {} tools.",
            tool_results.len()
        );

        Ok(tool_results)
    }

    /// Generate system prompt for conversational mode
    fn generate_conversational_system_prompt(&self, phase: GenerationPhase) -> String {
        let phase_description = match phase {
            GenerationPhase::Discovery => {
                "We're in the Discovery phase. Your job is to help me find and understand the header files in this C/C++ library."
            }
            GenerationPhase::CodeGeneration => {
                "We're in the Code Generation phase. Your job is to help me parse the headers and generate Rust bindings."
            }
            GenerationPhase::Validation => {
                "We're in the Validation phase. Your job is to help me verify the generated bindings are correct."
            }
            _ => "We're working on generating Rust bindings for a C/C++ library.",
        };

        format!(
            r#"You are an AI assistant helping a human developer generate Rust FFI bindings for a C/C++ library.

{}

You have access to these tools:
{}

IMPORTANT GUIDELINES:
1. **Explain your thinking** - Tell the human what you want to do and why
2. **Suggest tools clearly** - When you want to use a tool, say "I think we should use **tool_name** because..."
3. **Be conversational** - You're working WITH a human, not alone
4. **Ask questions** - If you're unsure about something, ask the human
5. **Summarize results** - When a tool completes, explain what was found and what it means
6. **Be transparent** - If something fails or looks wrong, say so

The human will approve each tool execution. You suggest, they approve, then you see the result.

Current phase goal: {}"#,
            phase_description,
            self.get_tools_description(),
            phase.as_str()
        )
    }

    /// Extract tool suggestions from LLM response
    fn extract_tool_suggestions(
        &self,
        response: &str,
        context: &[ToolExecution],
    ) -> Vec<ToolSuggestion> {
        let mut suggestions = Vec::new();
        let response_lower = response.to_lowercase();

        // Check for each tool mention
        for tool in self.registry.list_tools() {
            let tool_name_lower = tool.name.to_lowercase();

            if response_lower.contains(&tool_name_lower)
                || response_lower.contains(&format!("**{}**", tool_name_lower))
            {
                // Calculate confidence based on how explicitly it's mentioned
                let confidence = if response.contains(&format!("**{}**", tool.name)) {
                    0.9 // Explicitly formatted
                } else if response.contains(&format!("use {}", tool.name)) {
                    0.8 // Clear usage intent
                } else {
                    0.6 // Just mentioned
                };

                // Try to extract smart parameters from context
                let suggested_parameters = if let Ok(params) =
                    self.extract_parameters(response, &tool.name, context)
                {
                    params
                } else {
                    json!({})
                };

                suggestions.push(ToolSuggestion {
                    tool_name: tool.name.clone(),
                    description: tool.description.clone(),
                    confidence,
                    suggested_parameters,
                });
            }
        }

        suggestions
    }

    /// Check if LLM response contains completion signals
    fn check_completion_signals(&self, response: &str) -> bool {
        let lower = response.to_lowercase();
        lower.contains("complete")
            || lower.contains("finished")
            || lower.contains("done")
            || lower.contains("all set")
            || lower.contains("that's it")
    }
}
