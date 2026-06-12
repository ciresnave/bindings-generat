//! Tool trait definition
//!
//! Core abstraction for all tools in the system.

use async_trait::async_trait;
use serde_json::Value;
use thiserror::Error;

/// Result type for tool execution
pub type ToolResult<T> = Result<T, ToolError>;

/// Errors that can occur during tool execution
#[derive(Debug, Error)]
pub enum ToolError {
    #[error("Invalid parameters: {0}")]
    InvalidParameters(String),

    #[error("Tool execution failed: {0}")]
    ExecutionFailed(String),

    #[error("Tool not found: {0}")]
    NotFound(String),

    #[error("JSON serialization error: {0}")]
    SerializationError(#[from] serde_json::Error),

    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),

    #[error(transparent)]
    Other(#[from] anyhow::Error),
}

/// A tool that can be called by the LLM orchestrator
#[async_trait]
pub trait Tool: Send + Sync {
    /// Unique name for this tool (e.g., "search_symbols")
    fn name(&self) -> &str;

    /// Human-readable description of what this tool does
    fn description(&self) -> &str;

    /// JSON Schema describing the tool's parameters
    ///
    /// This allows the LLM to understand what parameters the tool accepts
    /// and generate valid calls.
    ///
    /// Example schema:
    /// ```json
    /// {
    ///   "type": "object",
    ///   "properties": {
    ///     "query": {
    ///       "type": "string",
    ///       "description": "Symbol name to search for"
    ///     }
    ///   },
    ///   "required": ["query"]
    /// }
    /// ```
    fn parameters_schema(&self) -> Value;

    /// Execute the tool with given parameters
    ///
    /// # Arguments
    /// * `params` - JSON object containing the tool's parameters
    ///
    /// # Returns
    /// JSON object containing the tool's results
    async fn execute(&self, params: Value) -> ToolResult<Value>;

    /// Optional: Examples of how to use this tool
    ///
    /// This helps the LLM understand proper usage patterns.
    fn examples(&self) -> Vec<ToolExample> {
        Vec::new()
    }
}

/// Example of tool usage
#[derive(Debug, Clone)]
pub struct ToolExample {
    /// Description of what this example demonstrates
    pub description: String,
    /// Example input parameters (JSON)
    pub input: Value,
    /// Expected output (JSON)
    pub output: Value,
}
