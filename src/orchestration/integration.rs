// src/orchestration/integration.rs
// Integration layer for conversational vs automated orchestration modes
// 
// NOTE: This module provides stubs for future implementation.
// The conversational mode requires additional McpOrchestrator methods
// and full WebSocket integration before it can be used.

use anyhow::Result;

/// Entry point: Detect mode and route to appropriate orchestration
/// 
/// TODO: Implement full orchestration routing once McpOrchestrator
/// has the required methods (orchestrate_conversational, etc.)
pub async fn run_orchestration(
    _config: &crate::config::GeneratorConfig,
    _use_conversational: bool,
) -> Result<()> {
    anyhow::bail!(
        "Orchestration integration not yet implemented. \
        Use --use-orchestration flag for current automated orchestration."
    )
}

/// Run conversational mode with human-in-the-loop
///
/// TODO: Full implementation pending. This will:
/// 1. Create ChatManager for session management
/// 2. Loop through phases (Discovery, CodeGen, Validation)
/// 3. Wait for human approval before executing each tool
/// 4. Execute tools on approval and show results
/// 5. Display real-time updates in chat UI
pub async fn run_conversational_mode(
    _config: &crate::config::GeneratorConfig,
) -> Result<()> {
    anyhow::bail!(
        "Conversational mode not yet fully implemented. \
        Use standard pipeline (without --conversational) for now."
    )
}

/// Run automated mode (original orchestration behavior)
///
/// TODO: Implement automated orchestration wrapper.
/// This preserves the original behavior of autonomous LLM orchestration.
pub async fn run_automated_mode(
    _config: &crate::config::GeneratorConfig,
) -> Result<()> {
    anyhow::bail!(
        "Automated orchestration wrapper not yet implemented. \
        Use --use-orchestration flag for existing orchestration."
    )
}
