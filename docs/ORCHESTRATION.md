# LLM Orchestration Guide

This document explains the LLM-first orchestration architecture in `bindings-generat`.

## Overview

The `McpOrchestrator` is the central intelligence layer that coordinates binding generation using an LLM and a registry of tools. Instead of a fixed pipeline, the LLM decides which tools to call and when, enabling adaptive and intelligent code generation.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   McpOrchestrator                       │
│  ┌───────────────────────────────────────────────────┐  │
│  │  LLM (Ollama)                                     │  │
│  │  - Analyzes context                               │  │
│  │  - Decides tool calls                             │  │
│  │  - Validates results                              │  │
│  └───────────────┬───────────────────────────────────┘  │
│                  │ JSON decisions                       │
│                  ▼                                       │
│  ┌───────────────────────────────────────────────────┐  │
│  │  Tool Registry (MCP-style)                        │  │
│  │  - 6 registered tools                             │  │
│  │  - Async execution                                │  │
│  │  - JSON parameters/results                        │  │
│  └───────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

## Components

### McpOrchestrator

Located in `src/orchestration/mod.rs`, the orchestrator:

1. **Maintains conversation history** with the LLM
2. **Generates system prompts** with tool descriptions
3. **Parses LLM decisions** from JSON responses
4. **Executes tools** via the ToolRegistry
5. **Tracks results** and continues the loop

```rust
pub struct McpOrchestrator {
    registry: ToolRegistry,
    llm_client: OllamaClient,
    model: String,
    max_iterations: usize,
}
```

### Tool Registry

Located in `crates/tools/src/registry.rs`, the registry:

- Registers tools implementing the `Tool` trait
- Provides tool discovery and listing
- Executes tools by name with JSON parameters
- Returns JSON results

**Currently registered tools (6):**

1. `search_symbols` - Query library database for symbol matches
2. `parse_headers` - Run bindgen and parse C headers
3. `detect_raii_patterns` - Find create/destroy pairs for RAII
4. `discover_documentation` - Find docs in filesystem
5. `generate_safe_wrapper` - Create safe Rust wrapper code
6. `split_crates` - Organize bindings into sub-crates

## Usage

### Basic Example

```rust
use bindings_generat::orchestration::McpOrchestrator;

#[tokio::main]
async fn main() -> Result<()> {
    // Create orchestrator
    let orchestrator = McpOrchestrator::new(
        "llama3.2:1b".to_string(),
        Some(cache_dir),
        10,  // max iterations
    )?;

    // Start orchestration
    let result = orchestrator.orchestrate(
        "Generate bindings for cudnn library at /usr/local/cuda"
    ).await?;

    println!("Success: {}", result.success);
    println!("Iterations: {}", result.iterations);
    println!("Tools executed: {}", result.tool_executions.len());
    
    Ok(())
}
```

### LLM Decision Format

The LLM responds with JSON decisions:

**Call a tool:**
```json
{
  "action": "call_tool",
  "tool": "search_symbols",
  "parameters": {"query": "cudnn"}
}
```

**Complete the task:**
```json
{
  "action": "complete",
  "summary": "Generated safe bindings for cuDNN with 15 wrapper types"
}
```

**Ask for clarification:**
```json
{
  "action": "clarify",
  "question": "Which version of cuDNN are you targeting?"
}
```

## Tool Calling Protocol

### System Prompt

The orchestrator generates a system prompt that includes:

1. Tool descriptions with parameters schema
2. Example invocations for each tool
3. Instructions on JSON response format
4. Task description

Example:
```
You are an expert at generating safe Rust FFI bindings.

Available tools:

## search_symbols
Query the library database for symbol matches

**Parameters:**
```json
{
  "query": "string"
}
```

**Examples:**
- Search for CUDA library: {"query": "cuda"}

When you need to use a tool, respond with JSON:
{"action": "call_tool", "tool": "tool_name", "parameters": {...}}

When done:
{"action": "complete", "summary": "description"}
```

### Conversation Loop

1. **Initial prompt**: User provides task description
2. **LLM decides**: Analyzes context and decides on action
3. **Tool execution**: If CallTool, execute via registry
4. **Result feedback**: Add tool result to conversation
5. **Repeat**: Continue until Complete or max iterations

### Example Flow

```
User: Generate bindings for libfoo.so
  ↓
LLM: {"action": "call_tool", "tool": "search_symbols", "parameters": {"query": "foo"}}
  ↓
Tool: {"found": true, "library": "libfoo", "symbols": [...]}
  ↓
LLM: {"action": "call_tool", "tool": "parse_headers", "parameters": {"path": "/usr/include/foo.h"}}
  ↓
Tool: {"functions": [...], "types": [...]}
  ↓
LLM: {"action": "call_tool", "tool": "detect_raii_patterns", "parameters": {...}}
  ↓
Tool: {"patterns": [...]}
  ↓
LLM: {"action": "complete", "summary": "Generated bindings with 5 RAII wrappers"}
```

## Integration

### Current State

The orchestration module is **complete but not yet integrated** into the main pipeline.

**Files:**
- `src/orchestration/mod.rs` - McpOrchestrator implementation
- `crates/tools/` - Tool registry and tool implementations

**Tests:**
- `test_orchestrator_creation` - Verifies orchestrator can be created
- `test_system_prompt_generation` - Checks system prompt formatting
- Tool registry tests (5 unit tests + 1 doctest)

**Status:** 673 tests passing

### Next Steps

To integrate into main pipeline:

1. Add orchestration phase to `BindingsGenerator::generate()`
2. Add config flag: `use_orchestration: bool`
3. Wire orchestrator to existing phases
4. Add integration tests
5. Document usage patterns

Example integration:
```rust
impl BindingsGenerator {
    pub async fn generate(&mut self) -> Result<()> {
        if self.config.use_orchestration {
            // LLM-first mode: orchestrator decides tool calls
            let orchestrator = McpOrchestrator::new(
                self.config.llm_model.clone(),
                Some(self.config.cache_dir.clone()),
                10,
            )?;
            
            let result = orchestrator.orchestrate(&self.initial_prompt()).await?;
            
            // Process orchestration result...
        } else {
            // Traditional pipeline mode
            self.phase_discovery()?;
            self.phase_ffi_generation()?;
            // ...
        }
    }
}
```

## Tool Development

### Creating a New Tool

1. **Implement the Tool trait:**

```rust
use async_trait::async_trait;
use serde_json::Value;
use tools::{Tool, ToolResult, ToolExample};

pub struct MyNewTool;

#[async_trait]
impl Tool for MyNewTool {
    fn name(&self) -> &str {
        "my_new_tool"
    }

    fn description(&self) -> &str {
        "Does something useful"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "input": {
                    "type": "string",
                    "description": "Input parameter"
                }
            },
            "required": ["input"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let input = params["input"]
            .as_str()
            .ok_or_else(|| ToolError::InvalidParameters("Missing input".into()))?;

        // Do work...
        
        Ok(json!({
            "result": "success",
            "output": result
        }))
    }

    fn examples(&self) -> Vec<ToolExample> {
        vec![
            ToolExample {
                description: "Example usage".into(),
                parameters: json!({"input": "test"}),
            }
        ]
    }
}
```

2. **Register in ToolRegistry:**

```rust
// In crates/tools/src/registry.rs
fn register_core_tools(&mut self) {
    // ... existing tools ...
    self.register(Arc::new(MyNewTool));
}
```

3. **Add tests:**

```rust
#[tokio::test]
async fn test_my_new_tool() {
    let tool = MyNewTool;
    let params = json!({"input": "test"});
    let result = tool.execute(params).await.unwrap();
    assert_eq!(result["result"], "success");
}
```

## Performance

### Caching

The orchestrator uses `OllamaClient` which includes:
- LLM response caching (disk-based)
- Retry logic with exponential backoff
- Request deduplication

### Iteration Limits

The `max_iterations` parameter prevents infinite loops:
- Default: 10 iterations
- Typical usage: 3-5 tools calls per library
- Safety mechanism for runaway LLM behavior

### Async Tool Execution

All tools use `async fn execute()` for:
- Non-blocking I/O operations
- Concurrent tool calls (future feature)
- Better resource utilization

## Debugging

### Enable Tracing

```rust
use tracing_subscriber;

tracing_subscriber::fmt()
    .with_max_level(tracing::Level::DEBUG)
    .init();
```

### Check Orchestration Result

```rust
let result = orchestrator.orchestrate(prompt).await?;

println!("Iterations: {}", result.iterations);
println!("Success: {}", result.success);

for execution in &result.tool_executions {
    println!(
        "{}: {} - {}",
        execution.tool_name,
        if execution.success { "✅" } else { "❌" },
        execution.result
    );
}
```

### Common Issues

1. **LLM not responding with JSON:**
   - Check system prompt format
   - Try different LLM models
   - Use smaller max_iterations for testing

2. **Tool execution failures:**
   - Validate parameter schema
   - Check tool logs with DEBUG tracing
   - Verify tool registration

3. **Max iterations reached:**
   - LLM might be stuck in loop
   - Increase max_iterations if needed
   - Check if LLM understands task

## Future Enhancements

### Planned Features

1. **Expand tool set to 30+:**
   - More analysis tools
   - More generation tools
   - Validation and testing tools

2. **Concurrent tool execution:**
   - Execute independent tools in parallel
   - Dependency graph for tool calls

3. **Self-validation:**
   - LLM validates tool results
   - Retry failed tools with different parameters
   - Explore multiple approaches

4. **Learning from examples:**
   - Feed previous successful runs
   - Fine-tune decision making
   - Pattern recognition

## References

- [MCP Protocol](https://modelcontextprotocol.io/) - Model Context Protocol inspiration
- [Ollama](https://ollama.ai/) - Local LLM runtime
- [ROADMAP.md](../ROADMAP.md) - Strategic architecture roadmap
- [src/orchestration/mod.rs](../src/orchestration/mod.rs) - Implementation
- [crates/tools/](../crates/tools/) - Tool registry
