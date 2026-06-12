//! Fragment-based code generation system.
//!
//! This module provides infrastructure for generating code as discrete fragments
//! written to files, rather than building large strings in memory. Fragments are
//! assembled into final code files based on index files that specify ordering.
//!
//! # Architecture
//!
//! - **Fragments**: Complete Rust code units (modules, structs + impls) written as files
//! - **Index Files**: Plain text files specifying module order and visibility
//! - **Assembly**: Reading index files and concatenating fragments in order
//!
//! # Benefits
//!
//! - Natural deduplication (filesystem check)
//! - Debuggable (inspect fragments directory)
//! - Memory efficient (stream to disk)
//! - Order independent (assembly phase handles ordering)
//!
//! # Example
//!
//! ```no_run
//! use std::path::PathBuf;
//! use safe_wrappers_gen_rust::generator::fragments::{FragmentWriter, FragmentAssembler};
//!
//! # fn example() -> anyhow::Result<()> {
//! // Write fragments
//! let fragments_dir = PathBuf::from("fragments");
//! let writer = FragmentWriter::new(fragments_dir.clone());
//!
//! writer.write_fragment("context.rs", "pub struct Context { ... }")?;
//! writer.append_to_index("lib.rs.index", "mod context;")?;
//!
//! // Assemble final crate
//! let assembler = FragmentAssembler::new(fragments_dir);
//! assembler.assemble_crate(&PathBuf::from("output"))?;
//! # Ok(())
//! # }
//! ```

use anyhow::{Context as AnyhowContext, Result, bail};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Writes code fragments to disk and manages index files.
///
/// # Example
///
/// ```no_run
/// use std::path::PathBuf;
/// use safe_wrappers_gen_rust::generator::fragments::FragmentWriter;
///
/// # fn example() -> anyhow::Result<()> {
/// let writer = FragmentWriter::new(PathBuf::from("fragments"));
///
/// // Write a fragment (creates parent directories if needed)
/// writer.write_fragment("handles/tensor.rs", "pub struct Tensor { ... }")?;
///
/// // Add to index for assembly
/// writer.append_to_index("lib.rs.index", "mod handles;")?;
///
/// // Check before writing to deduplicate
/// if !writer.fragment_exists("tests/lifecycle_tests.rs") {
///     writer.write_fragment("tests/lifecycle_tests.rs", "...")?;
/// }
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct FragmentWriter {
    base_dir: PathBuf,
}

impl FragmentWriter {
    /// Create a new fragment writer with the specified base directory.
    ///
    /// The base directory will be created if it doesn't exist when the first
    /// fragment is written.
    pub fn new(base_dir: PathBuf) -> Self {
        Self { base_dir }
    }

    /// Write a code fragment to the specified path.
    ///
    /// # Arguments
    ///
    /// * `path` - Relative path from base directory (e.g., "handles/tensor.rs")
    /// * `content` - The code content to write
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Parent directories cannot be created
    /// - File cannot be written
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use safe_wrappers_gen_rust::generator::fragments::FragmentWriter;
    /// # use std::path::PathBuf;
    /// # fn example() -> anyhow::Result<()> {
    /// let writer = FragmentWriter::new(PathBuf::from("fragments"));
    /// writer.write_fragment("context.rs", "pub struct Context { ... }")?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn write_fragment(&self, path: &str, content: &str) -> Result<()> {
        let full_path = self.base_dir.join(path);

        // Create parent directories
        if let Some(parent) = full_path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create parent directories for {}", path))?;
        }

        fs::write(&full_path, content)
            .with_context(|| format!("Failed to write fragment to {}", path))?;

        Ok(())
    }

    /// Append a line to an index file.
    ///
    /// Index files specify the order of modules and visibility declarations
    /// for assembly. Lines are typically module declarations or pub use statements.
    ///
    /// # Arguments
    ///
    /// * `index_name` - Name of the index file (e.g., "lib.rs.index", "tests.rs.index")
    /// * `line` - The line to append (e.g., "mod context;", "pub use context::Context;")
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be opened or written to.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use safe_wrappers_gen_rust::generator::fragments::FragmentWriter;
    /// # use std::path::PathBuf;
    /// # fn example() -> anyhow::Result<()> {
    /// let writer = FragmentWriter::new(PathBuf::from("fragments"));
    /// writer.append_to_index("lib.rs.index", "mod context;")?;
    /// writer.append_to_index("lib.rs.index", "pub use context::Context;")?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn append_to_index(&self, index_name: &str, line: &str) -> Result<()> {
        let index_path = self.base_dir.join(index_name);

        // Create base directory if it doesn't exist
        if let Some(parent) = index_path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create directory for index {}", index_name))?;
        }

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&index_path)
            .with_context(|| format!("Failed to open index file {}", index_name))?;

        writeln!(file, "{}", line)
            .with_context(|| format!("Failed to write to index file {}", index_name))?;

        Ok(())
    }

    /// Check if a fragment file already exists.
    ///
    /// This is used for deduplication - generators can check if a fragment
    /// exists before writing to avoid duplicates.
    ///
    /// # Arguments
    ///
    /// * `path` - Relative path to check (e.g., "tests/cudagraph_tests.rs")
    ///
    /// # Returns
    ///
    /// `true` if the fragment file exists, `false` otherwise.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use safe_wrappers_gen_rust::generator::fragments::FragmentWriter;
    /// # use std::path::PathBuf;
    /// # fn example() -> anyhow::Result<()> {
    /// let writer = FragmentWriter::new(PathBuf::from("fragments"));
    ///
    /// // Only write if doesn't exist (deduplication)
    /// if !writer.fragment_exists("tests/cudagraph_tests.rs") {
    ///     writer.write_fragment("tests/cudagraph_tests.rs", "...")?;
    ///     writer.append_to_index("tests.rs.index", "mod cudagraph_tests;")?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn fragment_exists(&self, path: &str) -> bool {
        self.base_dir.join(path).exists()
    }

    /// Get the base directory path.
    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }
}

/// Assembles fragments into final code files based on index files.
///
/// # Example
///
/// ```no_run
/// use std::path::PathBuf;
/// use safe_wrappers_gen_rust::generator::fragments::FragmentAssembler;
///
/// # fn example() -> anyhow::Result<()> {
/// let assembler = FragmentAssembler::new(PathBuf::from("fragments"));
///
/// // Assemble lib.rs from lib.rs.index
/// let lib_content = assembler.assemble_file("lib.rs.index")?;
///
/// // Or assemble entire crate
/// assembler.assemble_crate(&PathBuf::from("output"))?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct FragmentAssembler {
    fragments_dir: PathBuf,
}

impl FragmentAssembler {
    /// Create a new fragment assembler with the specified fragments directory.
    pub fn new(fragments_dir: PathBuf) -> Self {
        Self { fragments_dir }
    }

    /// Assemble a single file from its index file.
    ///
    /// Reads the index file and concatenates fragments in the order specified.
    /// For module declarations (`mod foo;`), attempts to inline the fragment
    /// content if the file exists.
    ///
    /// # Arguments
    ///
    /// * `index_name` - Name of the index file (e.g., "lib.rs.index")
    ///
    /// # Returns
    ///
    /// The assembled file content as a String.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Index file doesn't exist
    /// - Index file cannot be read
    /// - Referenced fragment files cannot be read
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use safe_wrappers_gen_rust::generator::fragments::FragmentAssembler;
    /// # use std::path::PathBuf;
    /// # fn example() -> anyhow::Result<()> {
    /// let assembler = FragmentAssembler::new(PathBuf::from("fragments"));
    /// let lib_rs = assembler.assemble_file("lib.rs.index")?;
    /// println!("{}", lib_rs);
    /// # Ok(())
    /// # }
    /// ```
    pub fn assemble_file(&self, index_name: &str) -> Result<String> {
        let index_path = self.fragments_dir.join(index_name);

        if !index_path.exists() {
            bail!("Index file not found: {}", index_name);
        }

        let mut output = String::new();

        let index_content = fs::read_to_string(&index_path)
            .with_context(|| format!("Failed to read index file {}", index_name))?;

        for line in index_content.lines() {
            let line = line.trim();

            // Skip empty lines and comments
            if line.is_empty() || line.starts_with("//") {
                continue;
            }

            // Check if it's a bare fragment filename (e.g., "functional_tests_header.rs")
            if line.ends_with(".rs") && !line.contains(' ') {
                let full_fragment_path = self.fragments_dir.join(line);

                if full_fragment_path.exists() {
                    // Read and inline fragment content
                    let content = fs::read_to_string(&full_fragment_path)
                        .with_context(|| format!("Failed to read fragment {}", line))?;

                    output.push_str(&content);
                    if !content.ends_with('\n') {
                        output.push('\n');
                    }
                } else {
                    bail!("Fragment file not found: {}", line);
                }
            }
            // Check if it's a module declaration
            else if line.starts_with("mod ") && line.ends_with(';') {
                // Extract module name: "mod context;" -> "context"
                let mod_name = line
                    .strip_prefix("mod ")
                    .unwrap()
                    .strip_suffix(';')
                    .unwrap()
                    .trim();

                // Check if fragment file exists
                let fragment_path = format!("{}.rs", mod_name);
                let full_fragment_path = self.fragments_dir.join(&fragment_path);

                if full_fragment_path.exists() {
                    // Read and inline fragment content
                    let content = fs::read_to_string(&full_fragment_path)
                        .with_context(|| format!("Failed to read fragment {}", fragment_path))?;

                    output.push_str(&format!("// Module: {}\n", mod_name));
                    output.push_str(&content);
                    if !content.ends_with('\n') {
                        output.push('\n');
                    }
                    output.push('\n');
                } else {
                    // Fragment might be a directory with its own index - keep mod declaration
                    output.push_str(line);
                    output.push('\n');
                }
            } else {
                // pub use, extern crate, etc. - keep as-is
                output.push_str(line);
                output.push('\n');
            }
        }

        Ok(output)
    }

    /// Assemble the entire crate into the output directory.
    ///
    /// Assembles `lib.rs` from `lib.rs.index` and optionally `tests/` from
    /// `tests.rs.index` if it exists.
    ///
    /// # Arguments
    ///
    /// * `output_dir` - Directory where the assembled crate will be written
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Output directory cannot be created
    /// - Assembly fails
    /// - Files cannot be written
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use safe_wrappers_gen_rust::generator::fragments::FragmentAssembler;
    /// # use std::path::PathBuf;
    /// # fn example() -> anyhow::Result<()> {
    /// let assembler = FragmentAssembler::new(PathBuf::from("fragments"));
    /// assembler.assemble_crate(&PathBuf::from("output"))?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn assemble_crate(&self, output_dir: &Path) -> Result<()> {
        // Create output directory
        fs::create_dir_all(output_dir)
            .with_context(|| format!("Failed to create output directory {:?}", output_dir))?;

        // Assemble lib.rs
        let lib_content = self
            .assemble_file("lib.rs.index")
            .context("Failed to assemble lib.rs")?;
        fs::write(output_dir.join("lib.rs"), lib_content).context("Failed to write lib.rs")?;

        // Assemble tests if they exist
        let tests_index_path = self.fragments_dir.join("tests.rs.index");
        if tests_index_path.exists() {
            let tests_dir = output_dir.join("tests");
            fs::create_dir_all(&tests_dir).context("Failed to create tests directory")?;

            let tests_content = self
                .assemble_file("tests.rs.index")
                .context("Failed to assemble tests")?;
            fs::write(tests_dir.join("integration.rs"), tests_content)
                .context("Failed to write tests/integration.rs")?;
        }

        Ok(())
    }

    /// Get the fragments directory path.
    pub fn fragments_dir(&self) -> &Path {
        &self.fragments_dir
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_write_and_read_fragment() -> Result<()> {
        let temp_dir = TempDir::new()?;
        let writer = FragmentWriter::new(temp_dir.path().to_path_buf());

        // Write a fragment
        let content = "pub struct Context { handle: *mut u8 }";
        writer.write_fragment("context.rs", content)?;

        // Verify it was written
        assert!(writer.fragment_exists("context.rs"));

        // Read it back
        let read_content = fs::read_to_string(temp_dir.path().join("context.rs"))?;
        assert_eq!(read_content, content);

        Ok(())
    }

    #[test]
    fn test_write_fragment_creates_directories() -> Result<()> {
        let temp_dir = TempDir::new()?;
        let writer = FragmentWriter::new(temp_dir.path().to_path_buf());

        // Write fragment in nested directory
        writer.write_fragment("handles/tensor.rs", "pub struct Tensor {}")?;

        assert!(writer.fragment_exists("handles/tensor.rs"));
        assert!(temp_dir.path().join("handles").is_dir());

        Ok(())
    }

    #[test]
    fn test_append_to_index() -> Result<()> {
        let temp_dir = TempDir::new()?;
        let writer = FragmentWriter::new(temp_dir.path().to_path_buf());

        // Append multiple lines
        writer.append_to_index("lib.rs.index", "mod context;")?;
        writer.append_to_index("lib.rs.index", "mod errors;")?;
        writer.append_to_index("lib.rs.index", "pub use context::Context;")?;

        // Read index file
        let index_content = fs::read_to_string(temp_dir.path().join("lib.rs.index"))?;
        assert!(index_content.contains("mod context;"));
        assert!(index_content.contains("mod errors;"));
        assert!(index_content.contains("pub use context::Context;"));

        Ok(())
    }

    #[test]
    fn test_fragment_exists() -> Result<()> {
        let temp_dir = TempDir::new()?;
        let writer = FragmentWriter::new(temp_dir.path().to_path_buf());

        assert!(!writer.fragment_exists("missing.rs"));

        writer.write_fragment("exists.rs", "content")?;
        assert!(writer.fragment_exists("exists.rs"));

        Ok(())
    }

    #[test]
    fn test_assemble_simple_file() -> Result<()> {
        let temp_dir = TempDir::new()?;
        let writer = FragmentWriter::new(temp_dir.path().to_path_buf());

        // Write fragments
        writer.write_fragment("context.rs", "pub struct Context {}\n")?;
        writer.write_fragment("errors.rs", "pub enum Error { Unknown }\n")?;

        // Write index
        writer.append_to_index("lib.rs.index", "mod context;")?;
        writer.append_to_index("lib.rs.index", "mod errors;")?;
        writer.append_to_index("lib.rs.index", "pub use context::Context;")?;

        // Assemble
        let assembler = FragmentAssembler::new(temp_dir.path().to_path_buf());
        let result = assembler.assemble_file("lib.rs.index")?;

        assert!(result.contains("pub struct Context {}"));
        assert!(result.contains("pub enum Error { Unknown }"));
        assert!(result.contains("pub use context::Context;"));

        Ok(())
    }

    #[test]
    fn test_assemble_with_comments_and_empty_lines() -> Result<()> {
        let temp_dir = TempDir::new()?;
        let writer = FragmentWriter::new(temp_dir.path().to_path_buf());

        writer.write_fragment("context.rs", "pub struct Context {}\n")?;

        // Write index with comments and empty lines
        fs::write(
            temp_dir.path().join("lib.rs.index"),
            "// Generated modules\n\nmod context;\n\n// Re-exports\npub use context::Context;\n",
        )?;

        let assembler = FragmentAssembler::new(temp_dir.path().to_path_buf());
        let result = assembler.assemble_file("lib.rs.index")?;

        assert!(result.contains("pub struct Context {}"));
        assert!(result.contains("pub use context::Context;"));
        assert!(!result.contains("// Generated modules")); // Comments filtered out

        Ok(())
    }

    #[test]
    fn test_assemble_crate() -> Result<()> {
        let temp_dir = TempDir::new()?;
        let output_dir = TempDir::new()?;

        let writer = FragmentWriter::new(temp_dir.path().to_path_buf());

        // Write lib fragments
        writer.write_fragment("context.rs", "pub struct Context {}\n")?;
        writer.append_to_index("lib.rs.index", "mod context;")?;
        writer.append_to_index("lib.rs.index", "pub use context::Context;")?;

        // Write test fragments (fragment named basic.rs, will be assembled via tests.rs.index)
        writer.write_fragment("basic.rs", "#[test] fn test() {}\n")?;
        writer.append_to_index("tests.rs.index", "mod basic;")?;

        // Assemble crate
        let assembler = FragmentAssembler::new(temp_dir.path().to_path_buf());
        assembler.assemble_crate(output_dir.path())?;

        // Verify lib.rs
        let lib_content = fs::read_to_string(output_dir.path().join("lib.rs"))?;
        assert!(lib_content.contains("pub struct Context {}"));

        // Verify tests/integration.rs
        let tests_content = fs::read_to_string(output_dir.path().join("tests/integration.rs"))?;
        // Content is inlined with module comment
        assert!(tests_content.contains("fn test() {}"));

        Ok(())
    }

    #[test]
    fn test_deduplication_pattern() -> Result<()> {
        let temp_dir = TempDir::new()?;
        let writer = FragmentWriter::new(temp_dir.path().to_path_buf());

        // Simulate multiple generators trying to create same test
        let test_path = "tests/cudagraph_tests.rs";
        let test_content = "#[test] fn test_cudagraph() {}\n";

        // Generator 1
        if !writer.fragment_exists(test_path) {
            writer.write_fragment(test_path, test_content)?;
            writer.append_to_index("tests.rs.index", "mod cudagraph_tests;")?;
        }

        // Generator 2 (tries same test)
        if !writer.fragment_exists(test_path) {
            writer.write_fragment(test_path, "SHOULD NOT WRITE THIS")?;
            writer.append_to_index("tests.rs.index", "mod cudagraph_tests;")?;
        }

        // Verify only one was written
        let content = fs::read_to_string(temp_dir.path().join(test_path))?;
        assert_eq!(content, test_content);
        assert!(!content.contains("SHOULD NOT WRITE THIS"));

        // Verify index only has one entry (second generator skipped because file exists)
        let index = fs::read_to_string(temp_dir.path().join("tests.rs.index"))?;
        assert_eq!(index.matches("mod cudagraph_tests;").count(), 1);

        Ok(())
    }
}
