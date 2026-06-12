# bindings-generat Architecture

## North Star: Minimize Human Effort

> "The goal of software architecture is to minimize the human resources required to build and maintain the required system."  
> — Robert C. Martin, *Clean Architecture*

This principle guides every architectural decision in bindings-generat:

- **For users:** Generated bindings should be safe, correct, and require minimal manual fixes
- **For maintainers:** The codebase should be easy to understand, extend, and debug
- **For contributors:** Adding new patterns or capabilities should be straightforward

When architectural tradeoffs arise, we choose the option that reduces long-term human maintenance burden.

## Design Principles (Updated December 2025)

1. **Boundaries Prevent Coupling**: Separate policy (doctrine) from details (parsers, emitters)
2. **Universal Doctrine**: One set of principles applied adaptively, not domain-specific templates
3. **Characteristics-Driven**: Generate code based on what we discover, not what we assume
4. **File-Based Fragments**: Assemble code from files for debuggability and scalability
5. **Defer Decisions**: Keep implementation details swappable through clear boundaries

---

## Core Architecture: Layered Boundaries

bindings-generat uses Clean Architecture's principle of **dependency inversion through boundaries** to keep the system adaptable and maintainable.

### The Boundary Principle

> "Software architecture is the art of drawing lines... drawn early... for the purposes of deferring decisions... keeping those decisions from polluting the core business logic."  
> — Robert C. Martin

We draw boundaries to separate **policy** (what makes a good Rust wrapper) from **details** (how we parse C headers or format code).

### Layer Diagram

```text
┌─────────────────────────────────────────────────────────┐
│  DOMAIN DOCTRINE (Policy)                               │
│  • Universal FFI wrapping principles                    │
│  • Pattern recognition rules                            │
│  • Safety invariants                                    │
│  • No dependencies on parsers or emitters               │
└─────────────────────────────────────────────────────────┘
                            ▲
                            │
                            │ uses IR
                            │
┌─────────────────────────────────────────────────────────┐
│  INTERMEDIATE REPRESENTATION (IR)                       │
│  • AnalysisResults (RAII patterns, errors, etc.)        │
│  • LibraryCharacteristics (handle usage, families)      │
│  • EnrichmentContext (docs, examples, metadata)         │
│  • Platform-agnostic, parser-agnostic                   │
└─────────────────────────────────────────────────────────┘
                            ▲
              ┌─────────────┴─────────────┐
              │                           │
┌─────────────┴──────────┐   ┌────────────┴───────────┐
│  IR ACQUISITION        │   │  IR ENRICHMENT         │
│  (Details - Swappable) │   │  (Details - Swappable) │
│  • bindgen             │   │  • Heuristics          │
│  • clang AST           │   │  • LLM analysis        │
│  • Custom parsers      │   │  • Web scraping        │
│  • YAML overrides      │   │  • User config         │
└────────────────────────┘   └────────────────────────┘
                            │
                            │ applies doctrine to IR
                            ▼
┌─────────────────────────────────────────────────────────┐
│  CODE GENERATION                                        │
│  (Details - Swappable)                                  │
│  • Fragment generation                                  │
│  • File-based assembly                                  │
│  • Formatting (rustfmt)                                 │
└─────────────────────────────────────────────────────────┘
```

### Why This Matters

**Stable core, flexible details:**

- Replace bindgen with tree-sitter parser? IR layer stays the same.
- Switch from rustfmt to custom formatter? Doctrine layer unaffected.
- Add new pattern detection? Enrichment plugin, no core changes.

**Each layer has exactly one reason to change:**

- Doctrine: When our understanding of "good FFI wrapper" evolves
- IR: When we need to represent new kinds of patterns
- Acquisition: When C header format changes
- Enrichment: When new analysis techniques emerge
- Generation: When Rust syntax changes

## Data Flow

```
CLI Input
  ↓
Configuration
  ↓
Discovery → DiscoveryResult
  ↓
FFI Generation → Raw FFI Code
  ↓
Analysis → AnalysisResult
  ↓
Code Generation → Generated Code (AST)
  ↓
[Optional] LLM Enhancement → Enhanced Code + Docs
  ↓
[Optional] Interactive → User Decisions
  ↓
Output → Complete Crate
  ↓
Validation → Verified Crate
```

## Key Data Structures

### DiscoveryResult
```rust
pub struct DiscoveryResult {
    pub main_header: PathBuf,
    pub headers: Vec<PathBuf>,
    pub library_file: Option<PathBuf>,
    pub library_name: String,
    pub version: Option<String>,
}
```

### RaiiPattern (to be implemented)
```rust
pub struct RaiiPattern {
    pub type_name: String,
    pub create_fn: String,
    pub destroy_fn: String,
    pub is_thread_safe: bool,
    pub constructor_params: Vec<Param>,
}
```

### ErrorPattern (to be implemented)
```rust
pub struct ErrorPattern {
    pub status_type: String,
    pub success_variant: String,
    pub error_variants: Vec<ErrorVariant>,
}
```

## Pattern Detection Strategies

### RAII Detection
1. Function name matching: `create*/destroy*`, `init*/free*`, `new*/delete*`
2. Type analysis: Opaque pointer types (`*mut T`)
3. Parameter patterns: First param `T**` for create, `T` for destroy

### Error Handling Detection
1. Enum name matching: `*Status`, `*Error`, `*Result`, `*Code`
2. Success value detection: Usually `0` or first variant
3. Severity categorization: Warning, Error, Fatal

### Ownership Analysis
1. `const T*` → `&T` (immutable borrow)
2. `T*` (non-const) → `&mut T` (mutable borrow)
3. `T**` (output param) → returned in `Result<T>`
4. `T` (value) → `T` (owned)

## Testing Strategy

### Unit Tests
- Each analyzer module: `src/analyzer/*_test.rs`
- Generator modules: `src/generator/*_test.rs`
- Discovery: `tests/fixtures/simple/`

### Integration Tests
- `tests/integration_tests.rs`: End-to-end CLI testing
- `tests/fixtures/`: Test C libraries

### Test Fixtures
- `simple/`: Basic C library with RAII and error patterns
- `cuda_mock/` (future): CUDA-like API with complex patterns

## Current Implementation Status

### ✅ Completed
- Project structure and build system
- CLI argument parsing
- Configuration management
- Discovery layer (headers and libraries)
- Basic test infrastructure

### 🚧 In Progress
- FFI generation (bindgen integration)

### ⏳ Not Started
- Pattern analysis (RAII, errors, ownership)
- Code generation (wrappers, errors, methods)
- LLM integration (Ollama client)
- Interactive mode (questions, decisions)
- Output and validation

## Dependencies

### Core
- `clap`: CLI argument parsing
- `anyhow`: Error handling
- `walkdir`: Directory traversal
- `regex`: Pattern matching

### Code Generation
- `bindgen`: Raw FFI generation
- `syn`: Rust AST parsing
- `quote`: Code generation
- `handlebars`: Template engine
- `prettyplease`: Code formatting

### LLM (Optional)
- `reqwest`: HTTP client for Ollama
- `serde_json`: JSON serialization
- `sha2`: Cache key hashing

### User Interaction
- `dialoguer`: Interactive prompts
- `indicatif`: Progress bars

### Testing
- `assert_cmd`: CLI testing
- `predicates`: Assertions
- `tempfile`: Temporary directories

## Performance Targets

- Small library (<50 functions): <10s (no LLM), <60s (with LLM)
- Medium library (50-200 functions): <30s (no LLM), <5min (with LLM)
- Large library (200+ functions): <2min (no LLM), <15min (with LLM)

Caching reduces subsequent runs to <5 seconds.

## Future Enhancements

1. **C++ Support**: Namespaces, classes, templates
2. **Incremental Regeneration**: Preserve user customizations
3. **Plugin System**: Custom pattern detectors
4. **Multiple Backends**: Support languages beyond Rust
5. **CI/CD Integration**: GitHub Actions, pre-commit hooks
