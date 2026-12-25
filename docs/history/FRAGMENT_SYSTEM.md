# Fragment-Based Generation System

## Overview

This document describes the technical design of bindings-generat's fragment-based code generation system, which replaces the current "stream-based" approach where generators append strings directly to output buffers.

---

## The Problem with Stream-Based Generation

### Current Implementation (as of December 2025)

```rust
// Current approach: String appending
let mut lib_rs = String::new();
let mut tests = String::new();

// Generator 1 appends
lib_rs.push_str("mod context;\n");

// Generator 2 appends
lib_rs.push_str("mod handles;\n");

// Generator 3 appends... but what if it needs to insert BETWEEN 1 and 2?
// Or what if Generator 2 and Generator 3 both try to create "mod cudagraph_tests"?
```

### Issues

1. **Order Dependencies:** Generators must run in specific order
2. **No Deduplication:** Same module/test created twice → compilation error
3. **Memory Pressure:** Entire crate built in RAM (problematic for 2000+ function libraries)
4. **Poor Debuggability:** Can't inspect intermediate state, just final strings
5. **Hard to Parallelize:** Concurrent string appending requires coordination

---

## Solution: File-Based Fragments

### Core Concept

Instead of building code as strings in memory, **write fragments as files to disk** and use **index files** to describe assembly order.

```
fragments/                    # Temporary directory during generation
  lib.rs.index               # Describes module order for lib.rs
  context.rs                 # Fragment: Context struct + impl
  errors.rs                  # Fragment: Error enum
  handles/                   # Subdirectory for handle types
    tensor_descriptor.rs
    graph.rs
    graph.index              # If graph has submodules
  ops/                       # Operation families
    conv.rs
    pool.rs
  tests/                     # Test modules
    lifecycle_tests.rs
    method_tests.rs
    cudagraph_tests.rs       # Only one, even if generated multiple times
```

**Assembly phase** reads index files and concatenates fragments to produce final crate.

---

## Fragment Types

### 1. Code Fragment

A complete Rust file that can stand alone:

```rust
// fragments/context.rs
use crate::ffi;
use std::ptr::NonNull;

pub struct Context {
    handle: NonNull<ffi::cudnnHandle_t>,
}

impl Context {
    pub fn new() -> Result<Self, crate::Error> {
        // ...
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // ...
    }
}
```

**Properties:**

- Valid Rust syntax (can be parsed independently)
- Contains complete logical units (full struct + impl, full module)
- Includes necessary imports

### 2. Index Fragment

Describes assembly order for a parent file:

```
// lib.rs.index
mod errors;
mod context;
mod handles;
mod ops;

pub use errors::Error;
pub use context::Context;
```

**Format:** Plain text, one declaration per line

**Purpose:** Defines order and visibility of modules

---

## Fragment Generation API

### Writing Fragments

```rust
pub struct FragmentWriter {
    base_dir: PathBuf,
}

impl FragmentWriter {
    /// Create new fragment writer with base directory
    pub fn new(base_dir: PathBuf) -> Self {
        Self { base_dir }
    }
    
    /// Write a code fragment
    pub fn write_fragment(
        &self,
        path: &str,  // Relative path: "handles/tensor.rs"
        content: &str,
    ) -> Result<()> {
        let full_path = self.base_dir.join(path);
        
        // Create parent directories
        if let Some(parent) = full_path.parent() {
            fs::create_dir_all(parent)?;
        }
        
        fs::write(full_path, content)?;
        Ok(())
    }
    
    /// Append to an index file
    pub fn append_to_index(
        &self,
        index_name: &str,  // "lib.rs.index"
        line: &str,        // "mod context;"
    ) -> Result<()> {
        let index_path = self.base_dir.join(index_name);
        
        // Append line (or create if doesn't exist)
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(index_path)?;
        
        writeln!(file, "{}", line)?;
        Ok(())
    }
    
    /// Check if fragment exists (for deduplication)
    pub fn fragment_exists(&self, path: &str) -> bool {
        self.base_dir.join(path).exists()
    }
}
```

### Deduplicate Pattern

```rust
// Generator checks before writing
if !writer.fragment_exists("tests/cudagraph_tests.rs") {
    writer.write_fragment(
        "tests/cudagraph_tests.rs",
        &generate_cudagraph_tests(),
    )?;
    
    writer.append_to_index(
        "tests.rs.index",
        "mod cudagraph_tests;",
    )?;
}
```

---

## Assembly Phase

### Reading Fragments

```rust
pub struct FragmentAssembler {
    fragments_dir: PathBuf,
}

impl FragmentAssembler {
    pub fn assemble_file(
        &self,
        index_name: &str,  // "lib.rs.index"
    ) -> Result<String> {
        let index_path = self.fragments_dir.join(index_name);
        
        if !index_path.exists() {
            bail!("Index file not found: {}", index_name);
        }
        
        let mut output = String::new();
        
        for line in read_lines(&index_path)? {
            let line = line?;
            
            // Index lines are either module declarations or uses
            if line.starts_with("mod ") {
                // Extract module name: "mod context;" -> "context"
                let mod_name = line
                    .strip_prefix("mod ")
                    .unwrap()
                    .trim_end_matches(';')
                    .trim();
                
                // Check if fragment file exists
                let fragment_path = format!("{}.rs", mod_name);
                if self.fragments_dir.join(&fragment_path).exists() {
                    // Read and include fragment content
                    let content = fs::read_to_string(
                        self.fragments_dir.join(&fragment_path)
                    )?;
                    output.push_str(&format!("// {}\n", mod_name));
                    output.push_str(&content);
                    output.push_str("\n\n");
                } else {
                    // Just keep the mod declaration (fragment might be a directory with its own index)
                    output.push_str(&line);
                    output.push('\n');
                }
            } else {
                // pub use, extern crate, etc. - keep as-is
                output.push_str(&line);
                output.push('\n');
            }
        }
        
        Ok(output)
    }
    
    pub fn assemble_crate(&self, output_dir: &Path) -> Result<()> {
        // Assemble main lib.rs
        let lib_content = self.assemble_file("lib.rs.index")?;
        fs::write(output_dir.join("lib.rs"), lib_content)?;
        
        // Assemble tests if they exist
        if self.fragments_dir.join("tests.rs.index").exists() {
            let tests_content = self.assemble_file("tests.rs.index")?;
            fs::create_dir_all(output_dir.join("tests"))?;
            fs::write(output_dir.join("tests/integration.rs"), tests_content)?;
        }
        
        Ok(())
    }
}
```

---

## Generator Integration

### Updated Generation Flow

```rust
pub fn generate_safe_wrappers(
    analysis: &AnalysisResults,
    config: &Config,
) -> Result<()> {
    // 1. Create temporary fragments directory
    let fragments_dir = tempdir()?;
    let writer = FragmentWriter::new(fragments_dir.path().to_path_buf());
    
    // 2. Generate layout based on characteristics
    let characteristics = characterize_library(analysis);
    let layout = Doctrine::universal()
        .apply_to(characteristics)
        .with_user_overrides(&config.overrides);
    
    // 3. Each generator writes fragments independently
    generate_error_fragments(&layout, &writer)?;
    generate_context_fragments(&layout, &writer)?;
    generate_handle_fragments(&layout, &writer)?;
    generate_method_fragments(&layout, &writer)?;
    generate_test_fragments(&layout, &writer)?;
    
    // 4. Assemble final crate
    let assembler = FragmentAssembler::new(fragments_dir.path().to_path_buf());
    assembler.assemble_crate(&config.output_dir)?;
    
    // 5. Format with rustfmt
    format_crate(&config.output_dir)?;
    
    Ok(())
}
```

### Example Generator (Functional Tests)

```rust
pub fn generate_test_fragments(
    layout: &GeneratedLayout,
    writer: &FragmentWriter,
) -> Result<()> {
    // Generate tests for each wrapper type
    for wrapper in &layout.wrappers {
        let test_file = format!("tests/{}_tests.rs", wrapper.name);
        
        // Deduplication: only write if doesn't exist
        if !writer.fragment_exists(&test_file) {
            let test_content = generate_test_module(wrapper)?;
            writer.write_fragment(&test_file, &test_content)?;
            
            // Add to index
            writer.append_to_index(
                "tests.rs.index",
                &format!("mod {}_tests;", wrapper.name),
            )?;
        }
    }
    
    Ok(())
}
```

---

## Benefits

### 1. Natural Deduplication

```rust
// Generator A tries to create cudagraph_tests.rs
if !writer.fragment_exists("tests/cudagraph_tests.rs") {
    writer.write_fragment(...);  // ✓ Created
}

// Generator B later tries to create same file
if !writer.fragment_exists("tests/cudagraph_tests.rs") {
    writer.write_fragment(...);  // ✗ Skipped (already exists)
}
```

**Result:** No duplicate modules, no coordination needed between generators.

### 2. Debuggability

```bash
# Generation failed? Inspect fragments directory:
$ ls fragments/
lib.rs.index  context.rs  handles/  tests/

$ cat fragments/tests/cudagraph_tests.rs
# See exactly what was generated for this test module
```

### 3. Memory Efficiency

For huge libraries (cuDNN: 2000+ functions):

- **Old way:** Build 200KB string in memory
- **New way:** Stream 10KB chunks to disk, only index in memory (~1KB)

### 4. Order Independence

```rust
// These can run in ANY order:
generate_context_fragments(&layout, &writer)?;  // Writes context.rs, updates lib.rs.index
generate_handle_fragments(&layout, &writer)?;   // Writes handles/, updates lib.rs.index
generate_test_fragments(&layout, &writer)?;     // Writes tests/, updates tests.rs.index

// Assembly phase reads lib.rs.index and orders them correctly
```

### 5. Parallel Generation (Future)

```rust
// Each generator writes to different files - no conflicts
rayon::scope(|s| {
    s.spawn(|_| generate_context_fragments(&layout, &writer));
    s.spawn(|_| generate_handle_fragments(&layout, &writer));
    s.spawn(|_| generate_test_fragments(&layout, &writer));
});
```

---

## Migration Strategy

### Phase 1: Infrastructure (Week 1)

- Create `FragmentWriter` and `FragmentAssembler` utilities
- Add tests for fragment writing/reading
- Document API

### Phase 2: Convert One Generator (Week 2)

- Start with `functional_tests.rs` (current duplicate issue)
- Convert to fragment-based approach
- Validate output matches current behavior
- Fix duplicate test modules issue

### Phase 3: Migrate Remaining Generators (Weeks 3-4)

- Convert generators one at a time:
  - `wrappers.rs`
  - `errors.rs`
  - `methods.rs`
  - `builders.rs`
  - `runtime_tests.rs`
- Each conversion removes coordination complexity

### Phase 4: Remove Legacy (Week 5)

- Delete old `GeneratedCode` struct with String fields
- Remove string appending code
- Simplify generation pipeline
- Update documentation

---

## Implementation Checklist

- [ ] Create `src/generator/fragments/` module
- [ ] Implement `FragmentWriter`
- [ ] Implement `FragmentAssembler`
- [ ] Add unit tests for fragment system
- [ ] Convert `functional_tests.rs` to fragments
- [ ] Verify duplicate issue resolved
- [ ] Convert remaining generators
- [ ] Update integration tests
- [ ] Remove legacy code
- [ ] Update documentation
