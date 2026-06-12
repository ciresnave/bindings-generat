//! Complete LLM integration example with real API testing
//!
//! This example demonstrates:
//! 1. Creating WrapperInfo with pattern detection
//! 2. Serializing to JSON for LLM context
//! 3. Querying LLM (Anthropic Claude or Mock)
//! 4. Parsing suggestions
//! 5. Applying suggestions to generated code
//!
//! Run with:
//! - Mock provider: `cargo run --example llm_complete_integration`
//! - Real API: Set ANTHROPIC_API_KEY and run with `--features anthropic`

use ffi_analysis::analyzer::llm_client::{LlmClient, LlmProvider};
use safe_wrappers_gen_rust::{
    generator::llm_integration::{apply_llm_suggestions, get_llm_suggestions},
    llm_config::LlmConfig,
    wrapper_info::*,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== LLM Integration Complete Example ===\n");

    // Step 1: Create WrapperInfo with detected patterns
    println!("Step 1: Creating WrapperInfo with pattern detection...");
    let wrapper_info = create_sample_wrapper_info();
    println!(
        "  ✓ Created WrapperInfo with {} methods\n",
        wrapper_info.methods.len()
    );

    // Step 2: Serialize to JSON
    println!("Step 2: Serializing WrapperInfo to JSON...");
    let wrapper_json = serde_json::to_string_pretty(&wrapper_info)?;
    println!("  ✓ JSON size: {} bytes", wrapper_json.len());
    println!(
        "  Sample:\n{}\n",
        &wrapper_json[..wrapper_json.len().min(500)]
    );

    // Step 3: Configure LLM client
    println!("Step 3: Configuring LLM client...");
    let api_key_set = std::env::var("ANTHROPIC_API_KEY").is_ok();
    let config = if api_key_set {
        println!("  Using Anthropic Claude API");
        LlmConfig::anthropic("ANTHROPIC_API_KEY")
    } else {
        println!("  Using Mock provider (set ANTHROPIC_API_KEY for real API)");
        LlmConfig::mock()
    };

    let provider = if api_key_set {
        match config.provider.as_str() {
            "anthropic" => {
                let api_key =
                    std::env::var(&config.api_key_env).unwrap_or_else(|_| "mock".to_string());
                LlmProvider::Anthropic {
                    api_key,
                    model: config.model.clone(),
                }
            }
            _ => LlmProvider::Mock,
        }
    } else {
        LlmProvider::Mock
    };

    let client = LlmClient::new(provider)
        .with_max_tokens(config.max_tokens)
        .with_temperature(config.temperature);

    // Step 4: Query LLM
    println!("\nStep 4: Querying LLM for enhancement suggestions...");
    let suggestions = get_llm_suggestions(&client, &wrapper_info).await?;
    println!(
        "  ✓ Received {} suggestion types:",
        [
            suggestions.async_recommendations.len(),
            suggestions.memory_pool_suggestions.len(),
            suggestions.naming_improvements.len(),
            suggestions.safety_concerns.len(),
            suggestions.abstraction_opportunities.len()
        ]
        .iter()
        .filter(|&&x| x > 0)
        .count()
    );

    if !suggestions.async_recommendations.is_empty() {
        println!(
            "\n  Async Recommendations ({}):",
            suggestions.async_recommendations.len()
        );
        for rec in &suggestions.async_recommendations {
            println!(
                "    - {} (confidence: {:.0}%)",
                rec.function_name,
                rec.confidence * 100.0
            );
            println!("      Reason: {}", rec.reason);
        }
    }

    if !suggestions.naming_improvements.is_empty() {
        println!(
            "\n  Naming Improvements ({}):",
            suggestions.naming_improvements.len()
        );
        for naming in suggestions.high_confidence_naming() {
            println!(
                "    - {} → {} (confidence: {:.0}%)",
                naming.current_name,
                naming.suggested_name,
                naming.confidence * 100.0
            );
        }
    }

    if !suggestions.memory_pool_suggestions.is_empty() {
        println!(
            "\n  Memory Pool Suggestions ({}):",
            suggestions.memory_pool_suggestions.len()
        );
        for pool in &suggestions.memory_pool_suggestions {
            println!(
                "    - {} functions: {}",
                pool.functions.len(),
                pool.allocation_pattern
            );
        }
    }

    if !suggestions.safety_concerns.is_empty() {
        println!(
            "\n  Safety Concerns ({}):",
            suggestions.safety_concerns.len()
        );
        for concern in &suggestions.safety_concerns {
            println!(
                "    - [{}] {}: {}",
                concern.severity, concern.function_name, concern.concern
            );
        }
    }

    // Step 5: Generate sample code
    println!("\nStep 5: Generating sample Rust code...");
    let mut generated_code = generate_sample_code(&wrapper_info);
    println!(
        "  Original code ({} bytes):\n{}\n",
        generated_code.len(),
        generated_code
    );

    // Step 6: Apply LLM suggestions
    println!("Step 6: Applying LLM suggestions to code...");
    apply_llm_suggestions(&mut generated_code, &suggestions);
    println!(
        "  Enhanced code ({} bytes):\n{}\n",
        generated_code.len(),
        generated_code
    );

    // Step 7: Show statistics
    println!("=== Summary ===");
    println!("LLM Provider: {:?}", config.provider);
    println!("Wrapper Info Methods: {}", wrapper_info.methods.len());
    println!(
        "Total Suggestions: {}",
        suggestions.async_recommendations.len()
            + suggestions.memory_pool_suggestions.len()
            + suggestions.naming_improvements.len()
            + suggestions.safety_concerns.len()
            + suggestions.abstraction_opportunities.len()
    );
    println!(
        "High-confidence naming: {}",
        suggestions.high_confidence_naming().len()
    );
    println!(
        "Should generate async: {}",
        suggestions.should_generate_async(0.7)
    );

    println!("\n✓ Integration test complete!");

    Ok(())
}

fn create_sample_wrapper_info() -> WrapperInfo {
    let mut info = WrapperInfo::default();

    // Add a constructor method with callback pattern
    info.methods.insert(
        "new".to_string(),
        WrapperMethod {
            ffi_function: "cudnnCreate".to_string(),
            wrapper_name: "new".to_string(),
            method_kind: MethodKind::Constructor,
            receiver_type: None,
            parameters: vec![],
            return_type: "Result<CudnnHandle, Error>".to_string(),
            is_unsafe: false,
            doc_summary: Some("Creates a new cuDNN handle".to_string()),
            categorization_reason: CategorizationReason::LifecyclePair {
                pair_id: "cudnnHandle_t".to_string(),
                role: LifecycleRole::Constructor,
            },
            detected_patterns: vec![
                DetectedPattern::ReturnsErrorCode {
                    error_type: "cudnnStatus_t".to_string(),
                    success_value: "CUDNN_STATUS_SUCCESS".to_string(),
                },
                DetectedPattern::CallbackAsync {
                    callback_param: "callback".to_string(),
                    user_data_param: Some("userData".to_string()),
                },
            ],
            source_location: Some(SourceLocation {
                file: "cudnn.h".to_string(),
                line: 142,
                column: Some(1),
                header_comment: Some("Creates a cuDNN library handle".to_string()),
            }),
            source_library: Some("cudnn".to_string()),
            transformations: vec![
                Transformation::ErrorToResult {
                    from_type: "cudnnStatus_t".to_string(),
                    success_value: "CUDNN_STATUS_SUCCESS".to_string(),
                },
                Transformation::OutputToReturn {
                    param_name: "handle".to_string(),
                    moved_to_position: 0,
                },
            ],
            alternatives_considered: vec![AlternativeDesign {
                description: "Return raw handle, require manual destroy".to_string(),
                reason_rejected: "Violates Rust RAII principles".to_string(),
                would_enable: vec!["Manual resource control".to_string()],
                trade_offs: vec!["Easy to leak resources".to_string()],
            }],
            confidence: 0.95,
        },
    );

    // Add a method with potential async pattern
    info.methods.insert(
        "convolution_forward".to_string(),
        WrapperMethod {
            ffi_function: "cudnnConvolutionForward".to_string(),
            wrapper_name: "convolution_forward".to_string(),
            method_kind: MethodKind::InstanceMethod,
            receiver_type: Some("&self".to_string()),
            parameters: vec![
                WrapperParameter {
                    name: "input".to_string(),
                    rust_type: "&Tensor".to_string(),
                    is_mut: false,
                },
                WrapperParameter {
                    name: "filter".to_string(),
                    rust_type: "&Filter".to_string(),
                    is_mut: false,
                },
            ],
            return_type: "Result<Tensor, Error>".to_string(),
            is_unsafe: false,
            doc_summary: Some("Performs forward convolution".to_string()),
            categorization_reason: CategorizationReason::ReceiverParameter {
                handle_type: "cudnnHandle_t".to_string(),
                parameter_name: "handle".to_string(),
                is_mutable: false,
            },
            detected_patterns: vec![DetectedPattern::ReturnsErrorCode {
                error_type: "cudnnStatus_t".to_string(),
                success_value: "CUDNN_STATUS_SUCCESS".to_string(),
            }],
            source_location: None,
            source_library: Some("cudnn".to_string()),
            transformations: vec![],
            alternatives_considered: vec![],
            confidence: 0.88,
        },
    );

    info
}

fn generate_sample_code(info: &WrapperInfo) -> String {
    let mut code = String::from("// Generated wrapper code\n\n");
    code.push_str("pub struct CudnnHandle {\n");
    code.push_str("    handle: *mut ffi::cudnnHandle_t,\n");
    code.push_str("}\n\n");

    code.push_str("impl CudnnHandle {\n");

    for (name, method) in &info.methods {
        code.push_str(&format!("    pub fn {}(", name));
        if let Some(receiver) = &method.receiver_type {
            code.push_str(receiver);
            if !method.parameters.is_empty() {
                code.push_str(", ");
            }
        }

        for (i, param) in method.parameters.iter().enumerate() {
            if i > 0 {
                code.push_str(", ");
            }
            code.push_str(&format!("{}: {}", param.name, param.rust_type));
        }

        code.push_str(&format!(") -> {} {{\n", method.return_type));
        code.push_str("        // Implementation\n");
        code.push_str("        unimplemented!()\n");
        code.push_str("    }\n\n");
    }

    code.push_str("}\n");
    code
}
