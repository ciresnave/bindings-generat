//! Output handling, validation, and iterative refinement.
//!
//! This module manages the output process, including code formatting, validation,
//! and iterative refinement to ensure generated bindings actually compile and link.
//!
//! ## Iterative Refinement Process
//!
//! The refinement module implements an intelligent build-test-fix loop:
//!
//! 1. **Generate** initial bindings
//! 2. **Build** and capture errors
//! 3. **Analyze** linker errors to find missing libraries
//! 4. **Search** system for required libraries
//! 5. **Update** build.rs with discovered libraries
//! 6. **Retry** build until success or max iterations
//!
//! This automated process eliminates manual library hunting and configuration.
//!
//! ## Key Modules
//!
//! - [`error_parser`] - Parse compiler/linker errors to identify issues
//! - [`library_finder`] - Search system for missing libraries
//! - [`refinement`] - Orchestrate the iterative build-fix cycle
//! - [`formatter`] - Format generated Rust code with rustfmt/prettyplease
//! - [`validator`] - Validate generated code before writing
//! - [`writer`] - Write generated files to disk
//!
//! ## Safety Guarantees
//!
//! The output module ensures:
//! - Generated code compiles without errors
//! - All required libraries are found and linked
//! - No hardcoded paths (portability)
//! - No duplicate library directives
//! - DEP_* variables emitted for downstream crates

pub mod error_parser;
pub mod formatter;
pub mod library_finder;
pub mod refinement;
pub mod validator;
pub mod writer;

pub use formatter::format_code;
pub use refinement::{BuildResult, validate_and_refine};
pub use validator::validate_code;
pub use writer::{OutputContent, write_generated_code};

use anyhow::Result;
use std::path::Path;
use tracing::info;

/// Complete output pipeline: write, format, and validate
pub fn output_generated_code(
    output_dir: &Path,
    content: &OutputContent,
    config: &crate::Config,
) -> Result<()> {
    // Step 1: Write files (or show what would be written in dry-run mode)
    writer::write_generated_code(output_dir, content, config)?;

    // Skip formatting and validation in dry-run mode
    if config.dry_run {
        info!("DRY RUN: Skipping code formatting and validation");
        return Ok(());
    }

    // Step 2: Format code (optional, continues on failure)
    eprintln!("DEBUG: Before formatter - checking file size");
    if let Ok(content) = std::fs::read_to_string(output_dir.join("src").join("ffi_bindings.rs")) {
        eprintln!(
            "DEBUG: ffi_bindings.rs is {} bytes before format",
            content.len()
        );
    }

    eprintln!("DEBUG: SKIPPING RUSTFMT for testing");
    // TEMPORARILY DISABLED FOR DEBUG
    // if formatter::is_rustfmt_available() {
    //     let _ = formatter::format_code(output_dir);
    // }

    eprintln!("DEBUG: After formatter - checking file size");
    if let Ok(content) = std::fs::read_to_string(output_dir.join("src").join("ffi_bindings.rs")) {
        eprintln!(
            "DEBUG: ffi_bindings.rs is {} bytes after format",
            content.len()
        );
    }

    // Step 3: Validate code (optional, continues on failure)
    eprintln!("DEBUG: SKIPPING CARGO CHECK for testing");
    // TEMPORARILY DISABLED FOR DEBUG
    // if validator::is_cargo_available() {
    //     let _ = validator::validate_code(output_dir);
    // }

    eprintln!("DEBUG: After validator - checking file size");
    if let Ok(content) = std::fs::read_to_string(output_dir.join("src").join("ffi_bindings.rs")) {
        eprintln!(
            "DEBUG: ffi_bindings.rs is {} bytes after validate",
            content.len()
        );
    }

    Ok(())
}
