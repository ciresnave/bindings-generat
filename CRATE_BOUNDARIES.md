# Crate Boundaries and API Contracts

This document defines the API boundaries between the three generator crates.

## Pipeline Overview

```
C Headers → c_header_analyzer → FfiInfo
                                   ↓
                         ┌─────────┴─────────┐
                         ▼                   ▼
                   ffi-analysis      ffi-bindings-gen-rust
                         │                   │
                   AnalysisResult      Unsafe FFI Code
                         │                   │
                         └─────────┬─────────┘
                                   ▼
                         safe-wrappers-gen-rust
                                   │
                            Safe Rust Code
```

## Boundary 1: c_header_analyzer → ffi-analysis

**Contract**: `FfiInfo` struct (language-agnostic)

```rust
// Defined in: c_header_analyzer
pub struct FfiInfo {
    pub functions: Vec<FfiFunction>,
    pub types: Vec<FfiType>,
    pub enums: Vec<FfiEnum>,
    pub constants: Vec<FfiConstant>,
}
```

**What crosses**: Raw FFI surface (functions, types, enums, constants)
**Language-agnostic**: Yes
**Stability**: Stable interface

## Boundary 2: ffi-analysis → safe-wrappers-gen-rust

**Contract**: `AnalysisResult` struct (language-agnostic patterns)

```rust
// Defined in: ffi-analysis
pub struct AnalysisResult {
    // Core patterns
    pub raii_patterns: RaiiPatterns,
    pub error_patterns: ErrorPatterns,
    
    // Advanced analysis
    pub parameter_analysis: Option<LlmParameterAnalysis>,
    pub smart_errors: Option<SmartErrorAnalysis>,
    pub enhanced_docs: Option<EnhancedDocumentation>,
    pub builder_typestates: Option<BuilderTypestateAnalysis>,
    
    // Context
    pub function_contexts: HashMap<String, FunctionContext>,
}
```

**What crosses**: Detected patterns, semantic analysis, enriched context
**Language-agnostic**: Yes (RAII/errors/patterns are universal)
**Stability**: Evolving (new analyses can be added)

## Boundary 3: ffi-bindings-gen-rust → OUTPUT

**Contract**: Rust source code (String)

```rust
// Defined in: ffi-bindings-gen-rust
pub fn generate_ffi_bindings(
    ffi_info: &FfiInfo,
    enriched_context: Option<&EnhancedContext>,
) -> Result<String>
```

**What crosses**: Unsafe Rust FFI code
**Language-specific**: Yes (Rust only)
**Stability**: Output format stable, implementation can evolve

## Boundary 4: safe-wrappers-gen-rust → OUTPUT

**Contract**: `GeneratedCode` struct

```rust
// Defined in: safe-wrappers-gen-rust
pub struct GeneratedCode {
    pub lib_rs: String,
    pub ffi_bindings: String,
    pub tests: String,
    pub runtime_tests: String,
    pub readme: String,
    pub examples: Vec<(String, String)>,
}

pub fn generate_safe_wrappers(
    ffi_info: &FfiInfo,
    analysis: &AnalysisResult,
) -> Result<GeneratedCode>
```

**What crosses**: Safe, idiomatic Rust code
**Language-specific**: Yes (Rust idioms)
**Stability**: Output format evolving, API stable

## Coupling Strategy

### Loose Coupling (Default)
- Pass immutable data structures across boundaries
- Each crate is independently testable
- Clear ownership and versioning

### Tight Coupling (Where Beneficial)
- `safe-wrappers-gen-rust` may import types from `ffi-bindings-gen-rust`
- `ffi-bindings-gen-rust` may import `EnhancedContext` from `ffi-analysis`
- Document all tight coupling explicitly

## Future Multi-Language Support

The architecture supports adding new languages by:

1. **Reuse**: `c_header_analyzer` and `ffi-analysis` (language-agnostic)
2. **New bindings generator**: Create `ffi-bindings-gen-python` (consumes `FfiInfo`)
3. **New wrapper generator**: Create `safe-wrappers-gen-python` (consumes `AnalysisResult`)

Example for Python:
```
FfiInfo → ffi-analysis → AnalysisResult
             ↓                   ↓
    ffi-bindings-gen-python   (uses both)
             ↓
    safe-wrappers-gen-python
             ↓
    Pythonic API (context managers, properties, etc.)
```

The RAII analysis, error pattern detection, and parameter semantics are reused!
