//! Diagnostic tool to show WrapperInfo decision tracking
//!
//! This demonstrates what information is now tracked for each wrapper.

use c_header_analyzer::parse_ffi_bindings;
use ffi_analysis::analyzer::analyze_ffi;
use safe_wrappers_gen_rust::wrapper_info_builder::build_wrapper_info;
use std::fs;

fn main() -> anyhow::Result<()> {
    println!("=== WrapperInfo Decision Tracking Demo ===\n");

    // Read a sample from cudnn
    let cudnn_content = fs::read_to_string(
        r"C:\Users\cires\OneDrive\Documents\projects\cudnn-sys-test\src\ffi_bindings.rs",
    )
    .expect("Failed to read cudnn bindings");

    // Parse the FFI
    let ffi_info = parse_ffi_bindings(&cudnn_content)?;
    println!("✓ Parsed {} FFI functions", ffi_info.functions.len());

    // Analyze
    let analysis = analyze_ffi(&ffi_info)?;
    println!(
        "✓ Found {} RAII lifecycle pairs",
        analysis.raii_patterns.lifecycle_pairs.len()
    );

    // Build WrapperInfo with decision tracking
    let wrapper_info = build_wrapper_info(&analysis, &ffi_info.functions);

    println!(
        "\n=== Generated {} wrapper methods ===\n",
        wrapper_info.methods.len()
    );

    // Show first 3 methods with decision tracking
    for (i, (name, method)) in wrapper_info.methods.iter().enumerate().take(3) {
        println!("{}. Method: {}", i + 1, name);
        println!("   FFI Function: {}", method.ffi_function);
        println!("   Wrapper Name: {}", method.wrapper_name);
        println!("   Kind: {:?}", method.method_kind);
        println!("   Confidence: {:.1}%", method.confidence * 100.0);

        println!("\n   Categorization Reason:");
        match &method.categorization_reason {
            safe_wrappers_gen_rust::wrapper_info::CategorizationReason::LifecyclePair {
                pair_id,
                role,
            } => {
                println!("     - Part of RAII lifecycle for: {}", pair_id);
                println!("     - Role: {:?}", role);
            }
            safe_wrappers_gen_rust::wrapper_info::CategorizationReason::ReceiverParameter {
                handle_type,
                parameter_name,
                is_mutable,
            } => {
                println!("     - Method on type: {}", handle_type);
                println!(
                    "     - Receiver param: {} (mut: {})",
                    parameter_name, is_mutable
                );
            }
            safe_wrappers_gen_rust::wrapper_info::CategorizationReason::Standalone { reason } => {
                println!("     - Standalone: {}", reason);
            }
            _ => println!("     - {:?}", method.categorization_reason),
        }

        if !method.detected_patterns.is_empty() {
            println!("\n   Detected Patterns:");
            for pattern in &method.detected_patterns {
                match pattern {
                    safe_wrappers_gen_rust::wrapper_info::DetectedPattern::ReturnsErrorCode {
                        error_type,
                        success_value,
                    } => {
                        println!(
                            "     - Returns error code: {} (success={})",
                            error_type, success_value
                        );
                    }
                    safe_wrappers_gen_rust::wrapper_info::DetectedPattern::StreamBased {
                        stream_param,
                        is_async,
                    } => {
                        println!(
                            "     - Stream-based: {} (async: {})",
                            stream_param, is_async
                        );
                    }
                    safe_wrappers_gen_rust::wrapper_info::DetectedPattern::WorkspaceQuery {
                        size_param,
                        ..
                    } => {
                        println!("     - Workspace query: {}", size_param);
                    }
                    _ => println!("     - {:?}", pattern),
                }
            }
        }

        if !method.transformations.is_empty() {
            println!("\n   Applied Transformations:");
            for trans in &method.transformations {
                match trans {
                    safe_wrappers_gen_rust::wrapper_info::Transformation::ErrorToResult {
                        from_type,
                        success_value,
                    } => {
                        println!(
                            "     - Error → Result<T, E> (from: {}, success: {})",
                            from_type, success_value
                        );
                    }
                    safe_wrappers_gen_rust::wrapper_info::Transformation::PointerToReference {
                        param_name,
                        is_mutable,
                    } => {
                        println!(
                            "     - Pointer → &{} (param: {})",
                            if *is_mutable { "mut T" } else { "T" },
                            param_name
                        );
                    }
                    safe_wrappers_gen_rust::wrapper_info::Transformation::OutputToReturn {
                        param_name,
                        moved_to_position,
                    } => {
                        println!(
                            "     - Output param → return value (param: {}, pos: {})",
                            param_name, moved_to_position
                        );
                    }
                    _ => println!("     - {:?}", trans),
                }
            }
        }

        println!();
    }

    // Show wrapper types
    println!(
        "\n=== Generated {} RAII wrapper types ===\n",
        wrapper_info.wrapper_types.len()
    );
    for (i, wtype) in wrapper_info.wrapper_types.iter().enumerate().take(3) {
        println!("{}. Type: {}", i + 1, wtype.name);
        println!("   FFI Handle: {}", wtype.ffi_handle_type);

        match &wtype.creation_reason {
            safe_wrappers_gen_rust::wrapper_info::TypeCreationReason::RaiiPattern {
                confidence,
                detected_pairs,
            } => {
                println!(
                    "   Creation Reason: RAII Pattern (confidence: {:.1}%)",
                    confidence * 100.0
                );
                for pair in detected_pairs {
                    println!("     - Lifecycle: {}", pair);
                }
            }
            _ => println!("   Creation Reason: {:?}", wtype.creation_reason),
        }

        match &wtype.lifecycle_pattern {
            safe_wrappers_gen_rust::wrapper_info::LifecyclePattern::Simple {
                create_fn,
                destroy_fn,
            } => {
                println!("   Lifecycle: {} → {}", create_fn, destroy_fn);
            }
            _ => println!("   Lifecycle: {:?}", wtype.lifecycle_pattern),
        }

        println!("   Memory Strategy: {:?}", wtype.memory_strategy);
        println!();
    }

    // Show global decisions
    println!("\n=== Global Analysis ===\n");
    println!(
        "Async Candidates: {}",
        wrapper_info.decisions.async_candidates.len()
    );
    for candidate in wrapper_info.decisions.async_candidates.iter().take(3) {
        println!(
            "  - {} ({:?}, confidence: {:.1}%)",
            candidate.function,
            candidate.pattern,
            candidate.confidence * 100.0
        );
    }

    println!(
        "\nMemory Pool Opportunities: {}",
        wrapper_info.decisions.memory_pool_opportunities.len()
    );
    for opp in &wrapper_info.decisions.memory_pool_opportunities {
        println!("  - {} functions could benefit", opp.functions.len());
        println!("    Reason: {}", opp.reason);
        println!("    Benefit: {}", opp.estimated_benefit);
    }

    println!("\n✓ WrapperInfo successfully tracks complete decision trail!");
    Ok(())
}
