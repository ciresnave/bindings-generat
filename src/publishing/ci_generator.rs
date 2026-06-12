//! CI/CD workflow generation for published crates

use anyhow::Result;
use std::path::Path;

/// Generate a GitHub Actions CI workflow for a generated crate
pub fn generate_ci_workflow(_crate_name: &str, has_tests: bool) -> String {
    // Note: crate_name could be used for crate-specific configuration in the future
    let test_job = if has_tests {
        format!(
            r#"
  test:
    name: Test
    runs-on: ${{{{ matrix.os }}}}
    timeout-minutes: 15
    strategy:
      matrix:
        os: [ubuntu-latest, windows-latest, macos-latest]
        rust: [stable]
    steps:
      - uses: actions/checkout@v4
      
      - name: Install Rust
        uses: dtolnay/rust-toolchain@master
        with:
          toolchain: ${{{{ matrix.rust }}}}
      
      - name: Cache cargo registry
        uses: actions/cache@v4
        with:
          path: ~/.cargo/registry
          key: ${{{{ runner.os }}}}-cargo-registry-${{{{ hashFiles('**/Cargo.lock') }}}}
      
      - name: Cache cargo index
        uses: actions/cache@v4
        with:
          path: ~/.cargo/git
          key: ${{{{ runner.os }}}}-cargo-git-${{{{ hashFiles('**/Cargo.lock') }}}}
      
      - name: Cache cargo build
        uses: actions/cache@v4
        with:
          path: target
          key: ${{{{ runner.os }}}}-cargo-build-target-${{{{ hashFiles('**/Cargo.lock') }}}}
      
      - name: Install system dependencies (Ubuntu)
        if: runner.os == 'Linux'
        run: |
          sudo apt-get update
          sudo apt-get install -y libclang-dev llvm-dev
      
      - name: Run tests
        timeout-minutes: 10
        run: cargo test --verbose --all-features
"#
        )
    } else {
        String::new()
    };

    format!(
        r#"name: CI

on:
  push:
    branches: [ main, master ]
  pull_request:
    branches: [ main, master ]

env:
  CARGO_TERM_COLOR: always

jobs:{test_job}
  clippy:
    name: Clippy
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      
      - name: Install Rust
        uses: dtolnay/rust-toolchain@stable
        with:
          components: clippy
      
      - name: Install system dependencies
        run: |
          sudo apt-get update
          sudo apt-get install -y libclang-dev llvm-dev
      
      - name: Run clippy
        run: cargo clippy --all-targets --all-features -- -D warnings

  fmt:
    name: Format
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      
      - name: Install Rust
        uses: dtolnay/rust-toolchain@stable
        with:
          components: rustfmt
      
      - name: Check formatting
        run: cargo fmt --all -- --check

  build:
    name: Build
    runs-on: ${{{{ matrix.os }}}}
    strategy:
      matrix:
        os: [ubuntu-latest, windows-latest, macos-latest]
    steps:
      - uses: actions/checkout@v4
      
      - name: Install Rust
        uses: dtolnay/rust-toolchain@stable
      
      - name: Install system dependencies (Ubuntu)
        if: runner.os == 'Linux'
        run: |
          sudo apt-get update
          sudo apt-get install -y libclang-dev llvm-dev
      
      - name: Build
        run: cargo build --release --verbose
"#,
        test_job = test_job
    )
}

/// Write CI workflow file to the crate's .github/workflows directory
pub fn write_ci_workflow(crate_dir: &Path, crate_name: &str, has_tests: bool) -> Result<()> {
    let workflows_dir = crate_dir.join(".github").join("workflows");
    std::fs::create_dir_all(&workflows_dir)?;

    let ci_path = workflows_dir.join("ci.yml");
    let ci_content = generate_ci_workflow(crate_name, has_tests);

    std::fs::write(&ci_path, ci_content)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_ci_workflow() {
        let workflow = generate_ci_workflow("test-crate", true);

        // Should contain essential elements
        assert!(workflow.contains("name: CI"));
        assert!(workflow.contains("jobs:"));
        assert!(workflow.contains("test:"));
        assert!(workflow.contains("clippy:"));
        assert!(workflow.contains("fmt:"));
        assert!(workflow.contains("build:"));

        // Should have test job
        assert!(workflow.contains("Run tests"));
        assert!(workflow.contains("cargo test"));
    }

    #[test]
    fn test_generate_ci_workflow_without_tests() {
        let workflow = generate_ci_workflow("test-crate", false);

        // Should not contain test job
        assert!(!workflow.contains("test:"));
        assert!(!workflow.contains("Run tests"));

        // But should still have other jobs
        assert!(workflow.contains("clippy:"));
        assert!(workflow.contains("fmt:"));
        assert!(workflow.contains("build:"));
    }
}
