# Implementation Specifications for Remaining TODOs

## Overview
This document provides detailed specifications for implementing the remaining incomplete code that's currently hidden behind underscore prefixes or TODO comments.

---

## 1. Test File Parsing (`example_patterns.rs`)

### Location
`crates/ffi-analysis/src/analyzer/example_patterns.rs:162-168`

### Current Code
```rust
fn analyze_test_directory(&self, _test_path: &Path, _ffi_info: &FfiInfo) -> UsagePatterns {
    // TODO: Actually parse test files
    debug!("Test directory analysis not yet implemented");
    UsagePatterns {
        sequences: Vec::new(),
        examples: HashMap::new(),
        best_practices: Vec::new(),
    }
}
```

### Proposed Implementation

**Goal**: Parse actual test files (`.c`, `.cpp`, `.rs`) to extract real-world usage examples of FFI functions.

**Algorithm**:
1. Recursively walk `test_path` directory
2. Filter for test files (extensions: `.c`, `.cpp`, `.cc`, `.rs`, `.h`, `.hpp`)
3. Read each file's content
4. For each function in `ffi_info.functions`:
   - Search for function calls in test code
   - Extract surrounding context (5-10 lines before/after)
   - Identify setup code, assertions, cleanup
5. Detect call sequences (e.g., `create() -> configure() -> execute() -> destroy()`)
6. Build `UsagePatterns` with extracted examples

**Pseudocode**:
```rust
fn analyze_test_directory(&self, test_path: &Path, ffi_info: &FfiInfo) -> UsagePatterns {
    let mut patterns = UsagePatterns::default();
    
    // 1. Find all test files
    let test_files = walk_dir(test_path, &[".c", ".cpp", ".rs", ".cc", ".h", ".hpp"]);
    
    for file_path in test_files {
        let content = fs::read_to_string(&file_path)?;
        let lines: Vec<&str> = content.lines().collect();
        
        // 2. Extract function usage examples
        for func in &ffi_info.functions {
            for (line_num, line) in lines.iter().enumerate() {
                if contains_function_call(line, &func.name) {
                    // Extract context
                    let example = extract_context_window(
                        &lines,
                        line_num,
                        5 /* lines before */,
                        5 /* lines after */
                    );
                    
                    patterns.examples
                        .entry(func.name.clone())
                        .or_default()
                        .push(CodeExample {
                            code: example,
                            description: format!("Usage in {}", file_path.display()),
                            source: file_path.to_string_lossy().to_string(),
                        });
                }
            }
        }
        
        // 3. Detect call sequences
        let sequence = extract_call_sequence(&lines, ffi_info);
        if sequence.len() >= 2 {
            patterns.sequences.push(sequence);
        }
    }
    
    patterns
}

// Helper: Check if line contains function call
fn contains_function_call(line: &str, func_name: &str) -> bool {
    // Handle different call patterns:
    // - C: func_name(...)
    // - Rust FFI: unsafe { func_name(...) }
    // - Wrapped: wrapper::func_name(...)
    
    line.contains(func_name) && line.contains('(')
}

// Helper: Extract context window around line
fn extract_context_window(
    lines: &[&str],
    center: usize,
    before: usize,
    after: usize
) -> String {
    let start = center.saturating_sub(before);
    let end = (center + after + 1).min(lines.len());
    lines[start..end].join("\n")
}

// Helper: Extract sequential function calls
fn extract_call_sequence(lines: &[&str], ffi_info: &FfiInfo) -> Vec<String> {
    let mut sequence = Vec::new();
    let func_names: HashSet<&str> = ffi_info.functions.iter()
        .map(|f| f.name.as_str())
        .collect();
    
    for line in lines {
        for func_name in &func_names {
            if contains_function_call(line, func_name) {
                sequence.push(func_name.to_string());
            }
        }
    }
    
    sequence
}
```

**Edge Cases to Handle**:
- Empty or non-existent test directory (return empty patterns)
- Binary files or malformed UTF-8 (skip with warning)
- Functions called via macros or indirect calls (might miss these)
- Multi-line function calls (need to track parenthesis balance)

**Testing Strategy**:
1. Create mock test directory with sample `.c` and `.rs` files
2. Verify examples are extracted correctly
3. Verify call sequences are detected
4. Test with empty directory, non-existent path

---

## 2. Custom Search Paths (`runtime_loading.rs`)

### Location
`src/discovery/runtime_loading.rs:300-330` (in generated code template)

### Current Code
```rust
fn find_library(library: &str, _custom_paths: Option<&[&str]>) -> Result<Library> {
    // Environment variable override
    let env_var_name = format!("BINDINGS_GENERAT_{}", 
        library.to_uppercase().replace('.', "_"));
    
    match () {
        library if std::env::var(env_var_name).is_ok() => {
            libloading::Library::new(std::env::var(env_var_name).unwrap())
        }
        library => libloading::Library::new(library)  // ← Ignores custom_paths!
    }
}
```

### Proposed Implementation

**Goal**: Use `custom_paths` parameter to search for library in user-specified directories before falling back to system search.

**Algorithm**:
1. Check environment variable override (highest priority)
2. Try each custom path in order (if provided)
3. Try standard system library paths
4. Fall back to system's default library search

**Pseudocode**:
```rust
fn find_library(library: &str, custom_paths: Option<&[&str]>) -> Result<Library> {
    let env_var_name = format!("BINDINGS_GENERAT_{}", 
        library.to_uppercase().replace('.', "_"));
    
    // 1. Environment variable override (highest priority)
    if let Ok(path) = std::env::var(&env_var_name) {
        return Library::new(path)
            .with_context(|| format!("Failed to load library from {}", path));
    }
    
    // 2. Try custom paths
    if let Some(paths) = custom_paths {
        for custom_dir in paths {
            let lib_path = Path::new(custom_dir).join(library);
            if lib_path.exists() {
                if let Ok(lib) = Library::new(&lib_path) {
                    return Ok(lib);
                }
            }
            
            // Also try with platform-specific extension
            #[cfg(target_os = "windows")]
            let lib_path_ext = Path::new(custom_dir).join(format!("{}.dll", library));
            #[cfg(target_os = "linux")]
            let lib_path_ext = Path::new(custom_dir).join(format!("lib{}.so", library));
            #[cfg(target_os = "macos")]
            let lib_path_ext = Path::new(custom_dir).join(format!("lib{}.dylib", library));
            
            if lib_path_ext.exists() {
                if let Ok(lib) = Library::new(&lib_path_ext) {
                    return Ok(lib);
                }
            }
        }
    }
    
    // 3. Try standard system paths
    let system_paths = get_system_library_paths();
    for sys_dir in &system_paths {
        let lib_path = Path::new(sys_dir).join(library);
        if lib_path.exists() {
            if let Ok(lib) = Library::new(&lib_path) {
                return Ok(lib);
            }
        }
    }
    
    // 4. Fall back to system's default search
    Library::new(library)
        .with_context(|| format!("Failed to load library: {}", library))
}

fn get_system_library_paths() -> Vec<&'static str> {
    #[cfg(target_os = "linux")]
    return vec!["/usr/lib", "/usr/local/lib", "/lib", "/lib64"];
    
    #[cfg(target_os = "windows")]
    return vec!["C:\\Windows\\System32", "C:\\Windows\\SysWOW64"];
    
    #[cfg(target_os = "macos")]
    return vec!["/usr/lib", "/usr/local/lib", "/opt/homebrew/lib"];
    
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    return vec![];
}
```

**Code Generation Update**:
The `generate_loader()` method needs to inject this logic into the generated `loader.rs` file.

**Changes Required**:
1. Update the `find_library` function template in `generate_library_search_function()`
2. Add `get_system_library_paths()` helper to generated code
3. Ensure `custom_paths` parameter is properly threaded through from `RuntimeLoadingConfig`

**Testing Strategy**:
1. Test with custom_paths pointing to temporary test directory
2. Verify fallback to system paths works
3. Test environment variable override
4. Test with non-existent custom paths (should not fail, just continue)

---

## 3. Changelog Entries Usage

### Locations
- `crates/ffi-analysis/src/analyzer/mod.rs:211-218`
- `crates/ffi-analysis/src/enrichment/context.rs:758-763`

### Current State
```rust
// In AnalysisResult
pub changelog_entries: Vec<serde_json::Value>, // ← Populated but never read

// In EnhancedContext  
pub changelog_entries: Vec<serde_json::Value>, // ← Same issue
```

These fields are populated in `src/lib.rs` during enrichment but never actually consumed.

### Proposed Implementation

**Goal**: Use changelog data to generate version-based features:
1. Deprecation warnings for old APIs
2. API availability documentation ("Available since v1.2.0")
3. Migration guides for breaking changes

**Data Structure Analysis**:
Currently `Vec<serde_json::Value>` is too generic. Need to define proper structure:

```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChangelogEntry {
    pub version: String,
    pub date: Option<String>,
    pub changes: Vec<Change>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Change {
    pub change_type: ChangeType,
    pub description: String,
    pub affected_apis: Vec<String>, // Function/type names
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ChangeType {
    Added,
    Deprecated,
    Removed,
    Changed,
    Fixed,
    Security,
}
```

**Implementation Plan**:

#### Phase 1: Parse Changelog Entries
```rust
// In analyzer/mod.rs or new changelog_analyzer.rs
pub fn analyze_changelog(
    changelog_entries: &[serde_json::Value]
) -> ChangelogAnalysis {
    let mut analysis = ChangelogAnalysis::default();
    
    for entry in changelog_entries {
        if let Some(parsed) = parse_changelog_entry(entry) {
            // Extract deprecations
            for change in &parsed.changes {
                if matches!(change.change_type, ChangeType::Deprecated) {
                    for api in &change.affected_apis {
                        analysis.deprecations.insert(
                            api.clone(),
                            DeprecationInfo {
                                deprecated_in: parsed.version.clone(),
                                reason: change.description.clone(),
                                alternative: extract_alternative(&change.description),
                            }
                        );
                    }
                }
                
                // Extract availability
                if matches!(change.change_type, ChangeType::Added) {
                    for api in &change.affected_apis {
                        analysis.availability.insert(
                            api.clone(),
                            parsed.version.clone()
                        );
                    }
                }
                
                // Extract breaking changes
                if is_breaking_change(change) {
                    analysis.breaking_changes.push(BreakingChange {
                        version: parsed.version.clone(),
                        api: change.affected_apis.clone(),
                        description: change.description.clone(),
                    });
                }
            }
        }
    }
    
    analysis
}
```

#### Phase 2: Use in Code Generation
```rust
// In wrapper generation
pub fn generate_wrapper_with_version_info(
    func: &FfiFunction,
    changelog_analysis: &ChangelogAnalysis,
) -> String {
    let mut output = String::new();
    
    // Add deprecation warning
    if let Some(deprecation) = changelog_analysis.deprecations.get(&func.name) {
        output.push_str(&format!(
            "#[deprecated(since = \"{}\", note = \"{}\")]\n",
            deprecation.deprecated_in,
            deprecation.reason
        ));
    }
    
    // Add availability doc
    if let Some(since_version) = changelog_analysis.availability.get(&func.name) {
        output.push_str(&format!(
            "/// Available since version {}\n",
            since_version
        ));
    }
    
    // Add migration notes for breaking changes
    for breaking in &changelog_analysis.breaking_changes {
        if breaking.api.contains(&func.name) {
            output.push_str(&format!(
                "/// **Breaking change in {}**: {}\n",
                breaking.version,
                breaking.description
            ));
        }
    }
    
    // ... rest of wrapper generation
    
    output
}
```

#### Phase 3: Generate Migration Guide
```rust
pub fn generate_migration_guide(
    old_version: &str,
    new_version: &str,
    changelog_analysis: &ChangelogAnalysis,
) -> String {
    let mut guide = format!(
        "# Migration Guide: {} → {}\n\n",
        old_version, new_version
    );
    
    // List deprecations
    guide.push_str("## Deprecated APIs\n\n");
    for (api, info) in &changelog_analysis.deprecations {
        guide.push_str(&format!(
            "- `{}`: {} Use `{}` instead.\n",
            api,
            info.reason,
            info.alternative.as_deref().unwrap_or("(see docs)")
        ));
    }
    
    // List breaking changes
    guide.push_str("\n## Breaking Changes\n\n");
    for breaking in &changelog_analysis.breaking_changes {
        guide.push_str(&format!(
            "### Version {}\n{}\nAffected APIs: {}\n\n",
            breaking.version,
            breaking.description,
            breaking.api.join(", ")
        ));
    }
    
    guide
}
```

**Data Flow**:
1. Main crate parses CHANGELOG files → `Vec<ChangelogEntry>`
2. Transfer to `AnalysisResult.changelog_entries` during enrichment
3. New `ChangelogAnalyzer` processes entries → `ChangelogAnalysis`
4. Wrapper generator uses `ChangelogAnalysis` to add attributes and docs
5. Documentation generator creates migration guides

**Integration Points**:
- `src/lib.rs`: Already populates changelog_entries ✓
- `crates/ffi-analysis/src/analyzer/mod.rs`: Add `changelog_analysis` field to `AnalysisResult`
- `crates/safe-wrappers-gen-rust/`: Use changelog data in wrapper generation
- `crates/ffi-bindings-gen-rust/`: Use changelog data in documentation

---

## Implementation Order Recommendation

1. **Test File Parsing** (Medium complexity, high value)
   - Provides real examples for documentation
   - Relatively self-contained
   - Estimated: 2-3 hours

2. **Custom Search Paths** (Low complexity, medium value)
   - Improves library discovery
   - Straightforward implementation
   - Estimated: 1-2 hours

3. **Changelog Entries** (High complexity, high value)
   - Requires new data structures
   - Requires new analyzer module
   - Requires updates to multiple generators
   - Estimated: 4-6 hours

---

## Questions for Review

1. **Test File Parsing**: Should we also parse inline documentation in test comments for additional context?

2. **Custom Search Paths**: Should we also support glob patterns in custom paths (e.g., `/opt/*/lib`)?

3. **Changelog Entries**: 
   - Should we support multiple changelog formats (Keep a Changelog, conventional commits, etc.)?
   - Should we auto-generate changelog entries from git history if no CHANGELOG file exists?
   - How should we handle semantic versioning comparisons (e.g., "deprecated in 2.0, removed in 3.0")?

4. **Priority**: Do you agree with the recommended implementation order, or would you prefer a different sequence?

---

## Next Steps

Once these specifications are approved:
1. I'll implement each feature with full error handling and tests
2. Update all call sites to remove underscore prefixes
3. Add comprehensive documentation
4. Verify zero warnings in cargo build
5. Run full test suite

Please review and provide feedback on any aspect of these specifications.
