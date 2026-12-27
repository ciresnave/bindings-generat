use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};
use tracing::{debug, error, info, warn};

/// Generate raw FFI bindings using c_header_analyzer with timeout monitoring
pub fn generate_bindings(
    headers: &[PathBuf],
    _lib_name: &str,
    source_path: &Path,
    bindgen_timeout_secs: u64,
    include_dirs: &[PathBuf],
    lib_paths: &[PathBuf],
) -> Result<String> {
    // Get timeout from config (default 5 minutes for large headers like CUDA)
    let bindgen_timeout = Duration::from_secs(bindgen_timeout_secs);

    if headers.is_empty() {
        anyhow::bail!("No header files provided for bindgen");
    }

    let start_time = Instant::now();

    info!(
        "Running c_header_analyzer on {} header(s)...",
        headers.len()
    );

    // Build clang args from config
    let mut clang_args = Vec::new();

    // Add include paths
    let include_dir = source_path.join("include");
    if include_dir.exists() {
        debug!("Adding include directory: {}", include_dir.display());
        clang_args.push(format!("-I{}", include_dir.display()));
    }

    // Add the source directory itself
    clang_args.push(format!("-I{}", source_path.display()));

    // Add user-specified include directories for dependencies
    for include_path in include_dirs {
        if include_path.exists() {
            debug!("Adding user include directory: {}", include_path.display());
            clang_args.push(format!("-I{}", include_path.display()));
        } else {
            debug!(
                "Warning: include directory does not exist: {}",
                include_path.display()
            );
        }
    }

    // Add library search paths as clang args (for header resolution)
    for lib_path in lib_paths {
        if lib_path.exists() {
            debug!("Adding library search path: {}", lib_path.display());
            clang_args.push(format!("-L{}", lib_path.display()));
        } else {
            debug!(
                "Warning: library path does not exist: {}",
                lib_path.display()
            );
        }
    }

    // Add performance and warning suppression flags
    clang_args.push("-w".to_string());
    clang_args.push("-Wno-everything".to_string());
    clang_args.push("-fsyntax-only".to_string());
    clang_args.push("-fno-diagnostics-show-option".to_string());
    clang_args.push("-fparse-all-comments".to_string());

    // Create a watchdog thread to monitor for hangs
    // Dropping `done_tx` wakes the watchdog at once, on success and on early return
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let watchdog_start = Instant::now();
    let timeout_clone = bindgen_timeout;

    let watchdog = std::thread::spawn(move || {
        let mut last_warning = Duration::ZERO;
        // Check every 30 seconds until bindgen is done
        while let Err(RecvTimeoutError::Timeout) = done_rx.recv_timeout(Duration::from_secs(30)) {
            let elapsed = watchdog_start.elapsed();

            // Warn every minute after 2 minutes
            if elapsed > Duration::from_secs(120)
                && elapsed - last_warning > Duration::from_secs(60)
            {
                warn!(
                    "Bindgen still processing after {:.1} minutes (timeout at {} minutes)...",
                    elapsed.as_secs_f64() / 60.0,
                    timeout_clone.as_secs() / 60
                );
                last_warning = elapsed;
            }

            // Check for timeout
            if elapsed > timeout_clone {
                error!(
                    "TIMEOUT: Bindgen exceeded {} minute timeout. This likely indicates:\n\
                     1. Headers are extremely complex (thousands of types/functions)\n\
                     2. Bindgen encountered infinite recursion in type resolution\n\
                     3. System is low on resources\n\
                     \n\
                     Consider: simplifying headers, adding --opaque-type flags, or increasing timeout.",
                    timeout_clone.as_secs() / 60
                );
                std::process::exit(1); // Force exit on timeout
            }
        }
    });

    // Call c_header_analyzer to generate bindings and get the raw string
    let (bindings_str, _ffi_info) =
        c_header_analyzer::analyze_headers_with_raw(headers, &clang_args)
            .context("Failed to generate bindings with c_header_analyzer")?;

    // Stop watchdog
    drop(done_tx);
    let _ = watchdog.join();

    let elapsed = start_time.elapsed();

    info!("bindgen completed in {:.2} seconds", elapsed.as_secs_f64());
    info!(
        "Successfully generated {} bytes of FFI bindings",
        bindings_str.len()
    );

    Ok(bindings_str)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_header_does_not_wait_for_the_watchdog() {
        let dir = tempfile::tempdir().unwrap();
        let header = dir.path().join("tiny.h");
        std::fs::write(&header, "int tiny_add(int a, int b);\n").unwrap();

        let start = Instant::now();
        let bindings = generate_bindings(&[header], "tiny", dir.path(), 300, &[], &[]).unwrap();

        assert!(bindings.contains("tiny_add"));
        assert!(start.elapsed() < Duration::from_secs(25));
    }
}
