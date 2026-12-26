use anyhow::{Context, Result};
use std::path::Path;
use std::process::Command;
use tracing::{debug, info, warn};

/// Validate generated code with cargo check
pub fn validate_code(output_dir: &Path) -> Result<bool> {
    let cargo_toml = output_dir.join("Cargo.toml");
    if !cargo_toml.exists() {
        warn!("Cargo.toml not found, skipping validation");
        return Ok(false);
    }

    debug!("Running cargo check in {}", output_dir.display());

    let output = Command::new("cargo")
        .arg("check")
        .arg("--manifest-path")
        .arg(&cargo_toml)
        .arg("--quiet")
        .output()
        .context("Failed to run cargo check")?;

    if output.status.success() {
        info!("✓ Generated code compiles successfully");
        Ok(true)
    } else {
        warn!("Generated code has compilation errors");

        if !output.stderr.is_empty() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            eprintln!("\n⚠️  Compilation errors:\n{}", stderr);
            warn!("cargo check stderr:\n{}", stderr);
        }
        if !output.stdout.is_empty() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            debug!("cargo check stdout: {}", stdout);
        }

        Ok(false)
    }
}

/// Check if cargo is available
pub fn is_cargo_available() -> bool {
    Command::new("cargo")
        .arg("--version")
        .output()
        .map(|output| output.status.success())
        .unwrap_or(false)
}

/// Run `cargo test` on the generated crate. Returns Ok(true) if tests passed.
pub fn run_tests(output_dir: &Path, all_features: bool) -> Result<bool> {
    let cargo_toml = output_dir.join("Cargo.toml");
    if !cargo_toml.exists() {
        warn!("Cargo.toml not found, skipping test run");
        return Ok(false);
    }

    debug!("Running cargo test in {}", output_dir.display());

    let mut cmd = Command::new("cargo");
    cmd.arg("test").arg("--manifest-path").arg(&cargo_toml);
    if all_features {
        cmd.arg("--all-features");
    }

    let output = cmd.output().context("Failed to run cargo test")?;

    let success = output.status.success();

    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();

    if success {
        info!("✓ Tests passed for generated crate");
        debug!("cargo test stdout: {}", stdout);
        Ok(true)
    } else {
        warn!("Tests failed for generated crate");

        if !stdout.is_empty() {
            eprintln!("\n⚠️  Test output:\n{}", stdout);
            warn!("cargo test stdout:\n{}", stdout);
        }
        if !stderr.is_empty() {
            eprintln!("\n⚠️  Test errors:\n{}", stderr);
            warn!("cargo test stderr:\n{}", stderr);
        }

        // Try to extract failing test names from stdout
        let mut failed_tests: Vec<String> = Vec::new();
        for line in stdout.lines() {
            // match common pattern: "test <name> ... FAILED"
            if line.starts_with("test ")
                && line.contains("...")
                && line.contains("FAILED")
                && let Some(name) = line.split_whitespace().nth(1)
            {
                failed_tests.push(name.to_string());
            }
            // also match indented lines printed under "failures:" section
            if line.trim_start().starts_with("test ")
                && line.contains(" ... ")
                && line.contains("FAILED")
            {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2 {
                    failed_tests.push(parts[1].to_string());
                }
            }
        }

        if !failed_tests.is_empty() {
            eprintln!("\nFailing tests ({}):", failed_tests.len());
            for t in failed_tests.iter().take(20) {
                eprintln!("  • {}", t);
            }
        }

        Ok(false)
    }
}
