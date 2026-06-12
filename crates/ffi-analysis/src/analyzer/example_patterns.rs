//! Example pattern analysis from test files and documentation
//!
//! This module analyzes test code and examples to extract
//! common usage patterns and idiomatic API usage.

use c_header_analyzer::FfiInfo;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use tracing::{debug, info, warn};
use walkdir::WalkDir;

impl Default for UsagePatterns {
    fn default() -> Self {
        Self {
            sequences: Vec::new(),
            examples: HashMap::new(),
            best_practices: Vec::new(),
        }
    }
}

/// Extracted usage patterns
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsagePatterns {
    /// Common API sequences
    pub sequences: Vec<PatternSequence>,
    /// Function usage examples
    pub examples: HashMap<String, Vec<CodeExample>>,
    /// Best practices extracted from examples
    pub best_practices: Vec<BestPractice>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatternSequence {
    /// Description of what this sequence does
    pub description: String,
    /// Ordered list of function calls
    pub functions: Vec<String>,
    /// How often this pattern appears
    pub frequency: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeExample {
    /// Example code snippet
    pub code: String,
    /// What the example demonstrates
    pub description: String,
    /// Source of the example (test file, doc, etc.)
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BestPractice {
    /// The practice description
    pub description: String,
    /// Example demonstrating the practice
    pub example: Option<String>,
    /// Why this is important
    pub rationale: Option<String>,
}

/// Analyzes examples and test code for patterns
pub struct ExampleAnalyzer;

impl Default for ExampleAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

impl ExampleAnalyzer {
    pub fn new() -> Self {
        Self
    }

    /// Analyze test files for usage patterns
    pub fn analyze(&self, ffi_info: &FfiInfo, test_dir: Option<&Path>) -> UsagePatterns {
        let mut sequences = Vec::new();
        let mut examples: HashMap<String, Vec<CodeExample>> = HashMap::new();
        let mut best_practices = Vec::new();

        // Extract patterns from function documentation
        for func in &ffi_info.functions {
            if let Some(doc) = &func.docs
                && let Some(example) = self.extract_example_from_doc(doc, &func.name)
            {
                examples.entry(func.name.clone()).or_default().push(example);
            }
        }

        // If test directory provided, analyze test files
        if let Some(test_path) = test_dir {
            let test_patterns = self.analyze_test_directory(test_path, ffi_info);
            sequences.extend(test_patterns.sequences);
            for (func, ex) in test_patterns.examples {
                examples.entry(func).or_default().extend(ex);
            }
        }

        // Extract best practices
        best_practices.extend(self.extract_best_practices(ffi_info));

        info!(
            "Example analysis: {} sequences, {} function examples, {} best practices",
            sequences.len(),
            examples.len(),
            best_practices.len()
        );

        UsagePatterns {
            sequences,
            examples,
            best_practices,
        }
    }

    /// Extract example from function documentation
    fn extract_example_from_doc(&self, doc: &str, func_name: &str) -> Option<CodeExample> {
        // Look for code blocks in documentation
        let code_block_re = Regex::new(r"```(?:c|cpp)?\s*\n(.*?)\n```").ok()?;

        for cap in code_block_re.captures_iter(doc) {
            if let Some(code) = cap.get(1) {
                let code_text = code.as_str();
                // Only include if it mentions the function
                if code_text.contains(func_name) {
                    return Some(CodeExample {
                        code: code_text.to_string(),
                        description: format!("Example usage of {}", func_name),
                        source: "documentation".to_string(),
                    });
                }
            }
        }

        // Look for @example tags
        if doc.contains("@example") || doc.contains("Example:") {
            let lines: Vec<&str> = doc.lines().collect();
            let mut in_example = false;
            let mut example_lines = Vec::new();

            for line in lines {
                if line.contains("@example") || line.contains("Example:") {
                    in_example = true;
                    continue;
                }
                if in_example {
                    if line.trim().is_empty() && !example_lines.is_empty() {
                        break;
                    }
                    example_lines.push(line.trim());
                }
            }

            if !example_lines.is_empty() {
                return Some(CodeExample {
                    code: example_lines.join("\n"),
                    description: format!("Example from {} documentation", func_name),
                    source: "documentation".to_string(),
                });
            }
        }

        None
    }

    /// Analyze test directory for real usage patterns
    fn analyze_test_directory(&self, test_path: &Path, ffi_info: &FfiInfo) -> UsagePatterns {
        info!("Analyzing test directory: {}", test_path.display());

        if !test_path.exists() {
            debug!("Test directory does not exist, returning empty patterns");
            return UsagePatterns::default();
        }

        let mut patterns = UsagePatterns {
            sequences: Vec::new(),
            examples: HashMap::new(),
            best_practices: Vec::new(),
        };

        // Find all test files
        let test_files = self.find_test_files(test_path);
        debug!("Found {} test files", test_files.len());

        // Process each test file
        for file_path in test_files {
            match fs::read_to_string(&file_path) {
                Ok(content) => {
                    self.process_test_file(&file_path, &content, ffi_info, &mut patterns);
                }
                Err(e) => {
                    warn!("Failed to read test file {:?}: {}", file_path, e);
                }
            }
        }

        // Detect common sequences across files
        self.detect_call_sequences(&mut patterns);

        patterns
    }

    /// Find all test files in directory (supports glob patterns)
    fn find_test_files(&self, test_path: &Path) -> Vec<PathBuf> {
        let test_extensions = [".c", ".cpp", ".cc", ".rs", ".h", ".hpp", ".cxx"];
        let mut files = Vec::new();

        for entry in WalkDir::new(test_path).into_iter().filter_map(Result::ok) {
            let path = entry.path();
            if path.is_file() {
                if let Some(ext) = path.extension() {
                    let ext_str = format!(".{}", ext.to_string_lossy());
                    if test_extensions.contains(&ext_str.as_str()) {
                        files.push(path.to_path_buf());
                    }
                }
            }
        }

        files
    }

    /// Process a single test file
    fn process_test_file(
        &self,
        file_path: &Path,
        content: &str,
        ffi_info: &FfiInfo,
        patterns: &mut UsagePatterns,
    ) {
        let lines: Vec<&str> = content.lines().collect();

        // Extract inline documentation from comments
        let inline_docs = self.extract_inline_docs(&lines);

        // Extract function usage examples
        for func in &ffi_info.functions {
            for (line_num, line) in lines.iter().enumerate() {
                if self.contains_function_call(line, &func.name) {
                    // Extract context window
                    let example_code = self.extract_context_window(&lines, line_num, 5, 5);

                    // Get any inline documentation near this call
                    let doc_context = inline_docs
                        .iter()
                        .filter(|(doc_line, _)| (*doc_line as i32 - line_num as i32).abs() <= 3)
                        .map(|(_, doc)| doc.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");

                    let description = if !doc_context.is_empty() {
                        format!("Usage in {}: {}", file_path.display(), doc_context)
                    } else {
                        format!("Usage in {}", file_path.display())
                    };

                    patterns
                        .examples
                        .entry(func.name.clone())
                        .or_default()
                        .push(CodeExample {
                            code: example_code,
                            description,
                            source: file_path.to_string_lossy().to_string(),
                        });
                }
            }
        }

        // Extract call sequences from this file
        let sequence = self.extract_call_sequence(&lines, ffi_info);
        if sequence.len() >= 2 {
            // Store for later aggregation
            patterns.sequences.push(PatternSequence {
                description: format!("Sequence from {}", file_path.display()),
                functions: sequence,
                frequency: 1,
            });
        }
    }

    /// Extract inline documentation from comments
    fn extract_inline_docs(&self, lines: &[&str]) -> Vec<(usize, String)> {
        let mut docs = Vec::new();
        let comment_patterns = [
            Regex::new(r"//\s*(.+)").unwrap(),         // C++ style
            Regex::new(r"/\*\s*(.+?)\s*\*/").unwrap(), // C style single-line
            Regex::new(r"#\s*(.+)").unwrap(),          // Python/shell style
        ];

        for (line_num, line) in lines.iter().enumerate() {
            for pattern in &comment_patterns {
                if let Some(captures) = pattern.captures(line) {
                    if let Some(comment) = captures.get(1) {
                        let comment_text = comment.as_str().trim();
                        if !comment_text.is_empty() {
                            docs.push((line_num, comment_text.to_string()));
                        }
                    }
                }
            }
        }

        docs
    }

    /// Check if line contains a function call
    fn contains_function_call(&self, line: &str, func_name: &str) -> bool {
        // Handle different call patterns:
        // - C: func_name(...)
        // - Rust FFI: unsafe { func_name(...) }
        // - Wrapped: wrapper::func_name(...)

        if !line.contains(func_name) {
            return false;
        }

        // Check for function call pattern (name followed by '(')
        let patterns = [
            format!(r"\b{}\s*\(", regex::escape(func_name)),
            format!(r"::{}\s*\(", regex::escape(func_name)),
        ];

        for pattern_str in &patterns {
            if let Ok(pattern) = Regex::new(pattern_str) {
                if pattern.is_match(line) {
                    return true;
                }
            }
        }

        false
    }

    /// Extract context window around a line
    fn extract_context_window(
        &self,
        lines: &[&str],
        center: usize,
        before: usize,
        after: usize,
    ) -> String {
        let start = center.saturating_sub(before);
        let end = (center + after + 1).min(lines.len());
        lines[start..end].join("\n")
    }

    /// Extract sequential function calls from lines
    fn extract_call_sequence(&self, lines: &[&str], ffi_info: &FfiInfo) -> Vec<String> {
        let mut sequence = Vec::new();
        let func_names: HashSet<&str> =
            ffi_info.functions.iter().map(|f| f.name.as_str()).collect();

        for line in lines {
            for func_name in &func_names {
                if self.contains_function_call(line, func_name) {
                    // Avoid duplicate consecutive calls
                    if sequence.last() != Some(&func_name.to_string()) {
                        sequence.push(func_name.to_string());
                    }
                }
            }
        }

        sequence
    }

    /// Detect and consolidate common call sequences
    fn detect_call_sequences(&self, patterns: &mut UsagePatterns) {
        // Group sequences by their function list
        let mut sequence_map: HashMap<Vec<String>, usize> = HashMap::new();

        for seq in &patterns.sequences {
            *sequence_map.entry(seq.functions.clone()).or_insert(0) += 1;
        }

        // Rebuild sequences with frequency counts
        patterns.sequences = sequence_map
            .into_iter()
            .map(|(functions, frequency)| {
                let description = if frequency > 1 {
                    format!("Common pattern (appears {} times)", frequency)
                } else {
                    "Pattern".to_string()
                };
                PatternSequence {
                    description,
                    functions,
                    frequency,
                }
            })
            .collect();

        // Sort by frequency (most common first)
        patterns
            .sequences
            .sort_by(|a, b| b.frequency.cmp(&a.frequency));
    }

    /// Extract best practices from FFI
    fn extract_best_practices(&self, ffi_info: &FfiInfo) -> Vec<BestPractice> {
        let mut practices = Vec::new();

        // Check for RAII patterns
        let has_create = ffi_info
            .functions
            .iter()
            .any(|f| f.name.to_lowercase().contains("create"));
        let has_destroy = ffi_info
            .functions
            .iter()
            .any(|f| f.name.to_lowercase().contains("destroy"));

        if has_create && has_destroy {
            practices.push(BestPractice {
                description: "Always pair create/destroy calls".to_string(),
                example: Some("Use RAII wrappers to ensure proper cleanup".to_string()),
                rationale: Some("Prevents resource leaks".to_string()),
            });
        }

        // Check for error handling
        let has_status_return = ffi_info
            .functions
            .iter()
            .any(|f| f.return_type.to_lowercase().contains("status"));

        if has_status_return {
            practices.push(BestPractice {
                description: "Always check return status codes".to_string(),
                example: Some("Use Result<T, Error> in Rust wrappers".to_string()),
                rationale: Some("Ensures errors are not silently ignored".to_string()),
            });
        }

        // Check for thread safety
        if ffi_info
            .functions
            .iter()
            .any(|f| f.name.to_lowercase().contains("thread"))
        {
            practices.push(BestPractice {
                description: "Consider thread safety requirements".to_string(),
                example: Some("Use appropriate synchronization primitives".to_string()),
                rationale: Some("Prevents race conditions and data races".to_string()),
            });
        }

        practices
    }
}

/// Generate documentation from usage patterns
pub fn generate_pattern_docs(patterns: &UsagePatterns) -> String {
    let mut output = String::new();

    if !patterns.sequences.is_empty() {
        output.push_str("# Common Usage Patterns\n\n");
        for seq in &patterns.sequences {
            output.push_str(&format!("## {}\n\n", seq.description));
            output.push_str("```rust\n");
            for func in &seq.functions {
                output.push_str(&format!("{}();\n", func));
            }
            output.push_str("```\n\n");
        }
    }

    if !patterns.best_practices.is_empty() {
        output.push_str("# Best Practices\n\n");
        for practice in &patterns.best_practices {
            output.push_str(&format!("- **{}**", practice.description));
            if let Some(rationale) = &practice.rationale {
                output.push_str(&format!(": {}", rationale));
            }
            output.push('\n');
        }
        output.push('\n');
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use c_header_analyzer::FfiFunction;

    #[test]
    fn test_example_extraction_from_doc() {
        let doc = r#"
        Creates a new handle.
        
        Example:
        ```c
        Handle h;
        createHandle(&h);
        ```
        "#;

        let analyzer = ExampleAnalyzer::new();
        let example = analyzer.extract_example_from_doc(doc, "createHandle");

        assert!(example.is_some());
        let ex = example.unwrap();
        assert!(ex.code.contains("createHandle"));
    }

    #[test]
    fn test_best_practice_extraction() {
        let mut ffi_info = FfiInfo::default();

        ffi_info.functions.push(FfiFunction {
            name: "createResource".to_string(),
            source_file: None,
            source_library: Some("test".to_string()),
            params: vec![],
            return_type: "int".to_string(),
            return_spec: None,
            parsed_from: String::new(),
            docs: None,
        });

        ffi_info.functions.push(FfiFunction {
            name: "destroyResource".to_string(),
            source_file: None,
            source_library: Some("test".to_string()),
            params: vec![],
            return_type: "int".to_string(),
            return_spec: None,
            parsed_from: String::new(),
            docs: None,
        });

        let analyzer = ExampleAnalyzer::new();
        let practices = analyzer.extract_best_practices(&ffi_info);

        assert!(!practices.is_empty());
        assert!(
            practices
                .iter()
                .any(|p| p.description.contains("create/destroy"))
        );
    }

    #[test]
    fn test_pattern_doc_generation() {
        let patterns = UsagePatterns {
            sequences: vec![],
            examples: HashMap::new(),
            best_practices: vec![BestPractice {
                description: "Test practice".to_string(),
                example: None,
                rationale: Some("Test rationale".to_string()),
            }],
        };

        let docs = generate_pattern_docs(&patterns);
        assert!(docs.contains("Best Practices"));
        assert!(docs.contains("Test practice"));
    }

    #[test]
    fn test_empty_analysis() {
        let ffi_info = FfiInfo::default();
        let analyzer = ExampleAnalyzer::new();
        let patterns = analyzer.analyze(&ffi_info, None);

        assert!(patterns.sequences.is_empty());
        assert!(patterns.examples.is_empty());
    }
}
