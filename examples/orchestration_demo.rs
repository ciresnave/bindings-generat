//! Example demonstrating the McpOrchestrator with tool calling
//!
//! This shows how the LLM-first architecture uses the tool registry
//! to intelligently generate bindings.

use anyhow::Result;
use bindings_generat::orchestration::McpOrchestrator;

#[tokio::main]
async fn main() -> Result<()> {
    // Initialize logging
    tracing_subscriber::fmt::init();

    println!("🚀 bindings-generat Orchestration Demo");
    println!("=======================================\n");

    // Create orchestrator with llama3.2:1b model
    // Uses 10 max iterations for safety
    let orchestrator = McpOrchestrator::new(
        "llama3.2:1b".to_string(),
        None, // No cache dir (ephemeral)
        10,   // Max 10 iterations
    )?;

    println!("✅ Orchestrator created with 6 registered tools:\n");
    println!("   1. search_symbols       - Query library database");
    println!("   2. parse_headers        - Run bindgen on C headers");
    println!("   3. detect_raii_patterns - Find create/destroy pairs");
    println!("   4. discover_documentation - Find docs in filesystem");
    println!("   5. generate_safe_wrapper - Create safe Rust wrapper");
    println!("   6. split_crates         - Organize into sub-crates\n");

    // Example prompt for binding generation
    let prompt = r#"
I need to generate Rust bindings for the cuDNN library.
The headers are located in /usr/local/cuda/include/cudnn.h.
Please analyze the headers and generate safe wrapper code.
"#;

    println!("📝 Prompt:");
    println!("{}\n", prompt);

    println!("🤖 Starting orchestration loop...\n");
    println!("The LLM will:");
    println!("  1. Decide which tools to call");
    println!("  2. Execute tools via the registry");
    println!("  3. Process results and decide next steps");
    println!("  4. Repeat until complete or max iterations\n");

    // NOTE: This will fail without actual Ollama running
    // and a real library source. This is just a demo.
    match orchestrator.orchestrate(prompt, None).await {
        Ok(result) => {
            println!("✅ Orchestration completed!");
            println!("   Iterations: {}", result.iterations);
            println!("   Tools executed: {}", result.tool_executions.len());
            println!("   Summary: {}\n", result.final_summary);

            println!("Tool execution history:");
            for (i, exec) in result.tool_executions.iter().enumerate() {
                println!(
                    "  {}. {} - {}",
                    i + 1,
                    exec.tool_name,
                    if exec.success { "✅" } else { "❌" }
                );
            }
        }
        Err(e) => {
            println!("❌ Orchestration failed: {}", e);
            println!("\nNote: This demo requires:");
            println!("  - Ollama running locally");
            println!("  - llama3.2:1b model installed");
            println!("  - Valid library source");
        }
    }

    Ok(())
}
