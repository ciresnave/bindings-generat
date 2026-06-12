//! Diagnostic to show what happened to all FFI functions
//!
//! This shows the breakdown of how 534 FFI functions became 430 wrapper methods.

use c_header_analyzer::parse_ffi_bindings;
use ffi_analysis::analyzer::analyze_ffi;
use std::fs;

fn main() -> anyhow::Result<()> {
    println!("=== FFI Function Breakdown Analysis ===\n");

    // Read cudnn bindings
    let cudnn_content = fs::read_to_string(
        r"C:\Users\cires\OneDrive\Documents\projects\cudnn-sys-test\src\ffi_bindings.rs",
    )
    .expect("Failed to read cudnn bindings");

    let ffi_info = parse_ffi_bindings(&cudnn_content)?;
    let analysis = analyze_ffi(&ffi_info)?;

    let total_functions = ffi_info.functions.len();
    println!("Total FFI functions: {}\n", total_functions);

    // Track what happened to each function
    let mut lifecycle_creators = Vec::new();
    let mut lifecycle_destructors = Vec::new();
    let mut output_param_constructors = Vec::new();
    let mut regular_methods = Vec::new();

    for func in &ffi_info.functions {
        // Check if it's a lifecycle creator
        let is_creator = analysis
            .raii_patterns
            .lifecycle_pairs
            .iter()
            .any(|pair| pair.create_fn == func.name);

        if is_creator {
            lifecycle_creators.push(func.name.clone());
            continue;
        }

        // Check if it's a lifecycle destructor
        let is_destructor = analysis
            .raii_patterns
            .lifecycle_pairs
            .iter()
            .any(|pair| pair.destroy_fn == func.name);

        if is_destructor {
            lifecycle_destructors.push(func.name.clone());
            continue;
        }

        // Check if it's an output parameter function
        if is_output_parameter_function(func) {
            output_param_constructors.push(func.name.clone());
            continue;
        }

        // Otherwise it's a regular method
        regular_methods.push(func.name.clone());
    }

    println!("=== Breakdown ===\n");

    println!(
        "1. Lifecycle Creators (become `new()` constructors): {}",
        lifecycle_creators.len()
    );
    println!("   These are wrapped as RAII constructors");
    for (i, name) in lifecycle_creators.iter().take(5).enumerate() {
        println!("   {}. {}", i + 1, name);
    }
    if lifecycle_creators.len() > 5 {
        println!("   ... and {} more", lifecycle_creators.len() - 5);
    }

    println!(
        "\n2. Lifecycle Destructors (become Drop impls): {}",
        lifecycle_destructors.len()
    );
    println!("   These are NOT exposed as public methods - handled by Drop trait");
    for (i, name) in lifecycle_destructors.iter().take(5).enumerate() {
        println!("   {}. {}", i + 1, name);
    }
    if lifecycle_destructors.len() > 5 {
        println!("   ... and {} more", lifecycle_destructors.len() - 5);
    }

    println!(
        "\n3. Output Parameter Constructors (skipped): {}",
        output_param_constructors.len()
    );
    println!("   These have output params as first arg - treated as alternative constructors");
    for (i, name) in output_param_constructors.iter().take(5).enumerate() {
        println!("   {}. {}", i + 1, name);
    }
    if output_param_constructors.len() > 5 {
        println!("   ... and {} more", output_param_constructors.len() - 5);
    }

    println!(
        "\n4. Regular Methods/Functions (become wrapper methods): {}",
        regular_methods.len()
    );
    println!("   These become public API methods");
    for (i, name) in regular_methods.iter().take(5).enumerate() {
        println!("   {}. {}", i + 1, name);
    }
    if regular_methods.len() > 5 {
        println!("   ... and {} more", regular_methods.len() - 5);
    }

    println!("\n=== Summary ===\n");
    let accounted = lifecycle_creators.len()
        + lifecycle_destructors.len()
        + output_param_constructors.len()
        + regular_methods.len();

    println!("Total functions:          {}", total_functions);
    println!(
        "Lifecycle creators:       {} (→ new() methods)",
        lifecycle_creators.len()
    );
    println!(
        "Lifecycle destructors:    {} (→ Drop impls, not public)",
        lifecycle_destructors.len()
    );
    println!(
        "Output param constructors: {} (→ skipped/alternative constructors)",
        output_param_constructors.len()
    );
    println!(
        "Regular methods:          {} (→ public wrapper methods)",
        regular_methods.len()
    );
    println!("                          ---");
    println!("Accounted for:            {}", accounted);

    let public_api = lifecycle_creators.len() + regular_methods.len();
    println!("\nPublic API methods:       {}", public_api);
    println!(
        "Internal/not exposed:     {}",
        lifecycle_destructors.len() + output_param_constructors.len()
    );

    println!("\n=== Why Functions Are Not In Public API ===\n");
    println!(
        "• Destructors ({}): Automatically called by Drop trait",
        lifecycle_destructors.len()
    );
    println!("  Example: cudnnDestroyTensorDescriptor");
    println!("  Why: Rust's RAII handles cleanup - users never call destroy manually\n");

    println!(
        "• Output Parameter Constructors ({}): Alternative creation patterns",
        output_param_constructors.len()
    );
    println!("  Example: Functions where first param is *mut Handle");
    println!("  Why: Already have RAII constructors - these are C-style alternatives\n");

    Ok(())
}

// Copied from wrapper_info_builder_v2.rs
fn is_output_parameter_function(func: &c_header_analyzer::FfiFunction) -> bool {
    if let Some(first_param) = func.params.first() {
        if first_param.pointer_depth >= 1 {
            let first_is_mut = first_param.pointer_mut.first().copied().unwrap_or(false);
            if first_is_mut {
                return first_param.ty.contains("Handle")
                    || first_param.ty.ends_with("_t")
                    || first_param.ty.contains("Stream")
                    || first_param.ty.contains("Event");
            }
        }
    }
    false
}
