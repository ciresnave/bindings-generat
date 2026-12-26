//! Example: LLM-Enhanced Code Generation
//!
//! This example demonstrates how to use the LLM integration to enhance
//! generated bindings with AI-powered suggestions.
//!
//! Run with:
//! ```bash
//! # With mock provider (no API costs)
//! cargo run --example llm_enhancement
//!
//! # With real API (requires API key)
//! export ANTHROPIC_API_KEY=your_key_here
//! export LLM_ENABLED=true
//! cargo run --example llm_enhancement
//! ```

use anyhow::Result;
use ffi_analysis::analyzer::{LlmClient, LlmProvider};
use safe_wrappers_gen_rust::LlmConfig;

#[tokio::main]
async fn main() -> Result<()> {
    println!("=== LLM-Enhanced Code Generation Demo ===\n");

    // 1. Load configuration
    let config = LlmConfig::from_env();

    println!("Configuration:");
    println!("  Enabled: {}", config.enabled);
    println!("  Provider: {}", config.provider);
    println!("  Model: {}", config.model);
    println!();

    // 2. Create LLM client
    let llm_client = create_llm_client(&config)?;

    // 3. Example: Query LLM with WrapperInfo context
    if config.enabled {
        demonstrate_llm_query(&llm_client).await?;
    } else {
        println!("LLM is disabled. Set LLM_ENABLED=true to enable.");
        println!("Or provide {} environment variable.", config.api_key_env);
    }

    // 4. Show configuration options
    demonstrate_config_options();

    Ok(())
}

fn create_llm_client(config: &LlmConfig) -> Result<LlmClient> {
    let provider = if !config.enabled {
        LlmProvider::Mock
    } else {
        match config.provider.as_str() {
            "anthropic" => {
                let api_key =
                    std::env::var(&config.api_key_env).unwrap_or_else(|_| "mock_key".to_string());
                LlmProvider::Anthropic {
                    api_key,
                    model: config.model.clone(),
                }
            }
            "openai" => {
                let api_key =
                    std::env::var(&config.api_key_env).unwrap_or_else(|_| "mock_key".to_string());
                LlmProvider::OpenAI {
                    api_key,
                    model: config.model.clone(),
                }
            }
            _ => LlmProvider::Mock,
        }
    };

    Ok(LlmClient::new(provider)
        .with_max_tokens(config.max_tokens)
        .with_temperature(config.temperature))
}

async fn demonstrate_llm_query(llm: &LlmClient) -> Result<()> {
    println!("Querying LLM with example WrapperInfo context...\n");

    let example_context = r#"=== Function Analysis ===
FFI Function: cudaDeviceRegisterAsyncNotification
Wrapper Name: device_register_async_notification
Confidence: 85%

=== Detected Patterns ===
- Callback async pattern (callback: callback_func, user_data: user_data)
- Returns error code: cudaError_t (success=0)

=== Categorization ===
StaticFunction (no handle in first parameter)

=== Applied Transformations ===
- Error → Result<T, E>

=== Questions for Enhancement ===
1. Should this have an async version? (Callback pattern detected)
2. Better naming suggestions?
3. Additional safety checks needed?

Please respond with JSON:
{
  "async_recommendation": {
    "should_convert": bool,
    "confidence": 0.0-1.0,
    "reasoning": "string"
  },
  "naming_improvements": [...],
  "safety_checks": [...]
}"#;

    match llm.query(example_context).await {
        Ok(response) => {
            println!("LLM Response:");
            println!("{}", response);
            println!();
        }
        Err(e) => {
            eprintln!("LLM query failed: {}", e);
            eprintln!("(This is expected with mock provider)");
            println!();
        }
    }

    println!("Total LLM requests: {}", llm.request_count());
    println!();

    Ok(())
}

fn demonstrate_config_options() {
    println!("=== Configuration Options ===\n");

    // Show example TOML
    println!("Example bindings-generat.toml:");
    println!("{}", LlmConfig::example_toml());
    println!();

    // Show different configurations
    println!("Predefined Configurations:");
    println!();

    println!("1. Mock (for testing, no API costs):");
    let mock = LlmConfig::mock();
    println!("   Provider: {}", mock.provider);
    println!("   Enabled: {}", mock.enabled);
    println!();

    println!("2. Anthropic Claude (recommended):");
    let anthropic = LlmConfig::anthropic("ANTHROPIC_API_KEY");
    println!("   Provider: {}", anthropic.provider);
    println!("   Model: {}", anthropic.model);
    println!(
        "   Async conversion: {}",
        anthropic.features.async_conversion
    );
    println!();

    println!("3. OpenAI GPT-4:");
    let openai = LlmConfig::openai("OPENAI_API_KEY");
    println!("   Provider: {}", openai.provider);
    println!("   Model: {}", openai.model);
    println!();

    println!("Feature Flags:");
    let config = LlmConfig::default();
    println!("  - async_conversion: {}", config.features.async_conversion);
    println!(
        "  - memory_pool_suggestions: {}",
        config.features.memory_pool_suggestions
    );
    println!(
        "  - naming_improvements: {}",
        config.features.naming_improvements
    );
    println!(
        "  - documentation_enhancement: {}",
        config.features.documentation_enhancement
    );
    println!("  - safety_checks: {}", config.features.safety_checks);
    println!();

    println!("Confidence Thresholds:");
    println!(
        "  - Async conversion: {:.0}%",
        config.thresholds.async_confidence_min * 100.0
    );
    println!(
        "  - Naming improvements: {:.0}%",
        config.thresholds.naming_confidence_min * 100.0
    );
    println!(
        "  - Safety checks: {:.0}%",
        config.thresholds.safety_check_confidence_min * 100.0
    );
    println!();

    println!("=== Next Steps ===");
    println!();
    println!("1. Enable LLM: export LLM_ENABLED=true");
    println!("2. Set API key: export ANTHROPIC_API_KEY=your_key_here");
    println!("3. Run generator with --llm flag (once integrated)");
    println!();
    println!("Or create bindings-generat.toml with the configuration above.");
}
