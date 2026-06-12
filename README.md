# bindings-generat

![](bindings-generat.png)

Automatically generate safe, idiomatic Rust wrapper crates from C/C++ libraries with minimal user interaction.

## Overview

`bindings-generat` automatically generates safe Rust wrappers from C/C++ libraries using bindgen (for raw FFI), rule-based pattern analysis (for RAII and error handling), LLM enhancement (for documentation and naming), and optional interactive clarification.

**LLM integration is now fully featured and enabled by default** when Ollama is available. The tool automatically detects Ollama and uses it to enhance generated bindings with better documentation, idiomatic naming, and usage examples.

## Features

- **Automatic RAII Wrapper Generation**: Detects create/destroy pairs and generates Drop implementations
- **Error Handling Conversion**: Converts C status codes to Rust `Result` types
- **Smart Ownership Analysis**: Determines proper lifetime and ownership patterns
- **LLM-Enhanced Documentation**: Uses local Ollama to generate comprehensive docs and examples (enabled by default)
- **Idiomatic Naming**: LLM suggests Rust-friendly names for C-style functions
- **🎉 Ecosystem Integration (100+ Crates)**: Automatically integrates with the entire Rust ecosystem!
  - Detects library category (Math, Graphics, ML, Networking, etc.)
  - Recommends relevant crates from 100+ supported libraries
  - Generates Cargo.toml with proper feature flags
  - 12-tier prioritization system (Universal → Low-level Protocols)
  - **First FFI generator with comprehensive ecosystem awareness**
- **Archive Support**: Accepts .zip, .tar.gz, .tar, and .gz files as input
- **Remote Downloads**: Download archives directly from URLs (http/https)
- **Interactive Mode**: Asks clarifying questions for ambiguous cases (optional)

## How It Works

**bindings-generat** implements a three-stage workflow with LLM enhancement throughout:

### Stage 1 - Library Discovery and Context Enrichment

Starting with C header files, bindings-generat performs comprehensive library discovery and enrichment:

**Library Identification:**
- Extracts function signatures from headers
- Queries local library database for symbol matches (greedy set-cover algorithm)
- Analyzes binary libraries (LIB/DLL/SO) to extract additional symbols
- Scans header comments for library linkage hints
- Searches GitHub/GitLab for usage patterns and build configurations

**Context Enrichment:**
- Smart filesystem traversal: moves up from headers to find library root
- Discovers documentation (Markdown, RST, HTML, PDF, man pages)
- Collects example code (C, C++, Python) and test files
- Extracts usage patterns from code repositories
- Parses Doxygen/Sphinx documentation for semantic understanding
- **LLM enhancement**: Validates completeness, infers missing information, improves documentation

**Automatic Database Contribution:**
- Compares discovered information against library database
- Automatically forks database repository on GitHub
- Creates pull request with enriched library metadata
- Grows the community knowledge base with each usage

**Output:** `EnhancedContext` containing library metadata, comprehensive documentation, usage patterns, and semantic understanding—ready for bindings generation.

### Stage 2 - FFI Bindings Generation and Enhancement

Generates unsafe Rust FFI bindings with comprehensive enhancement:

**Bindgen Integration:**
- Runs bindgen to create base FFI bindings
- Parses generated AST with syn for semantic analysis
- **LLM enhancement**: Improves function documentation, parameter descriptions, safety notes

**Enrichment Application:**
- Adds source references (header files, library names)
- Annotates with detected patterns (RAII pairs, error codes, resource pools)
- Links to external documentation and usage examples
- Generates inline safety documentation and usage notes

**Fragment-Based Assembly:**
- Writes each binding component as a separate file (natural deduplication)
- Creates index files specifying module order and visibility
- Assembles final crate from fragments (memory efficient, debuggable)
- **LLM enhancement**: Suggests better organization and naming

**Output:** Unsafe FFI crate with comprehensive documentation and metadata—ready for safe wrapper analysis.

### Stage 3 - Safe Wrapper Generation with Intelligence

Transforms unsafe bindings into safe, idiomatic Rust using rule-based analysis + LLM intelligence:

**Pattern Detection:**
- **RAII pairing**: Identifies create/destroy pairs → generates Drop implementations
- **Error handling**: Converts C status codes → Rust Result types with descriptive errors
- **Ownership analysis**: Determines borrowing patterns (`&T`, `&mut T`, owned `T`)
- **Method classification**: Groups functions as methods, static functions, or bare functions
- **Builder detection**: Identifies complex constructors → generates builder pattern
- **LLM enhancement**: Validates patterns, suggests additional relationships, improves classifications

**Module Organization:**
- Groups related functionality into logical modules
- **Sub-crate splitting**: Automatically extracts independent modules into separate crates
- Exports common use cases in primary namespace (ergonomic defaults)
- Places advanced functionality in modules (power users)
- **LLM enhancement**: Suggests optimal organization and naming conventions

**Fragment-Based Assembly** (same system as Stage 2):
- Generates each wrapper component as a file
- Assembles final safe wrapper crate from fragments
- Maintains comprehensive documentation throughout

**Output:** Safe, idiomatic Rust crate with Drop/RAII, Result-based errors, builders for complex APIs, logical module structure, comprehensive documentation, and usage examples.

---

**LLM Integration Philosophy:** LLM enhancement is integrated throughout all stages, not bolted on. It validates rule-based analysis, fills gaps in understanding, improves documentation quality, and suggests better idioms—creating bindings that feel hand-crafted rather than machine-generated.

## Quick Start

### Installation

```bash
cargo install bindings-generat
```

### Simplest Example

```bash
# Just provide a source - output goes to ./bindings-output/
bindings-generat libraryv1.0.zip
```

That's it! The tool will:
1. Extract the archive
2. Detect library structure automatically  
3. Prompt for LLM model selection (if needed)
4. Generate safe Rust bindings in `./bindings-output/`
5. Validate the generated code with `cargo check`

### First Run Experience

On first run, if Ollama is not installed, you'll see:

```
🔍 Ollama not found on your system.

bindings-generat uses AI to enhance generated bindings.
This requires Ollama (local LLM runtime).

Choose installation option:
  1. System-wide install (requires admin/sudo, persists after run)
  2. Portable install in temp directory (~1.3GB, auto-cleanup available)
  3. Skip LLM features (generates basic bindings only)

Your choice [1/2/3]: 
```

**Recommended:** Choose option 2 (portable) for a hassle-free experience with automatic cleanup.

### Basic Usage

```bash
# Simplest usage - just provide the source
# Output automatically goes to ./bindings-output/
bindings-generat libraryv1.0.zip

# From a directory
bindings-generat /path/to/library

# From a remote URL (e.g., GitHub release)
bindings-generat https://github.com/owner/repo/archive/v1.0.tar.gz

# Custom output directory
bindings-generat library.tar.gz --output custom-wrapper-rs

# With interactive mode
bindings-generat /path/to/library --interactive

# Specify a different LLM model
bindings-generat /path/to/library --model qwen2.5-coder:7b
```

## Requirements

- **Rust 1.70 or later** - For building and running bindings-generat
- **C/C++ headers** - For the library you want to wrap
- **libclang** - Required by bindgen for header parsing
- **Ollama with an LLM** - Required for all generation (see installation below)

### Ollama (Required)

**bindings-generat requires Ollama/LLM** for all code generation. LLM enhancement is integrated throughout the pipeline to validate patterns, improve documentation, and suggest idioms.

**bindings-generat will offer to install Ollama automatically** if not detected. You'll have two options:

1. **System-wide install** - Requires admin/sudo, persists after run
2. **Portable install** - No permissions needed, installed in temp directory with optional auto-cleanup

The portable install option downloads Ollama (~300MB) and a model (~1GB) to a temporary directory, runs it during binding generation, and optionally cleans it up afterward. Perfect for CI/CD or restricted environments.

**Manual installation (optional):**
```bash
# macOS/Linux
curl https://ollama.ai/install.sh | sh
ollama pull qwen2.5-coder:1.5b

# Windows
winget install Ollama.Ollama
ollama pull qwen2.5-coder:1.5b
```

## Current Status

**Phase 1 (Core Functionality)** - ✅ COMPLETE  
**Phase 2 (LLM Integration)** - ✅ COMPLETE  
**Phase 3 (LLM-First Architecture)** - ✅ COMPLETE  
**Phase 4 (Advanced Features)** - ✅ COMPLETE  
**Phase 7 (Dashboard System & Data Export)** - ✅ COMPLETE (December 27, 2025)

All core features are implemented and tested. Dashboard system is now fully operational:

✅ **Completed:**
- Complete end-to-end pipeline (all 8 generation phases)
- CLI interface with all options
- Configuration management (CLI and TOML)
- Library discovery (headers, binaries, version detection)
- FFI generation with bindgen
- Pattern analysis (RAII, error handling, ownership)
- Safe wrapper code generation
- **LLM integration with Ollama** (caching, retry logic, auto-detection)
- **Enhanced documentation generation** (function docs, error messages)
- **Idiomatic naming suggestions** (C style → Rust style)
- Output and validation (Cargo.toml, build.rs, lib.rs)
- Source handling (directory, archives, URLs)
- **Tool Registry** (30 MCP-style tools: complete tool set for comprehensive binding generation)
- **LLM Orchestrator** (McpOrchestrator with tool calling, conversation tracking, decision parsing)
- **Sub-crate Auto-Splitting** (Dependency analysis with Tarjan's SCC algorithm)
- **Iterative Code Refinement** (Quality metrics, design pattern alternatives)
- **Learning System** (Pattern extraction, metrics tracking, feedback loops)
- **🎯 Complete Dashboard System (Phase 7)**
  - HTTP web server with 14+ REST endpoints
  - Real-time web UI with phase visualization
  - WebSocket integration for live updates
  - Session and configuration management
  - Prompt refinement & regeneration workflows
  - YAML-based configuration persistence
  - Multi-format data export (JSON, YAML, CSV, HTML)
  - 94 comprehensive tests (21 integration + 14 converter tests)

📊 **Test Results:**
- **374 total library tests passing** ✅
- 94 dashboard tests (7.1-7.8)
- All CLI options tested
- Generated code compilation verified
- Comprehensive integration test coverage
- All converter tests passing

📖 **Documentation:**
- [STATUS.md](STATUS.md) - Detailed development status
- [ARCHITECTURE.md](ARCHITECTURE.md) - System architecture
- [ROADMAP.md](ROADMAP.md) - Strategic roadmap with Phase 7 complete
- [DASHBOARD_USAGE.md](DASHBOARD_USAGE.md) - **NEW: Complete dashboard guide**
- [COMPLETE_SESSION_SUMMARY.md](COMPLETE_SESSION_SUMMARY.md) - Final session summary

🎯 **Phase 7 Features:**
- **Session Management** - Complete lifecycle tracking with approval workflows
- **Real-Time Monitoring** - WebSocket-based live phase updates
- **Prompt Refinement** - LLM-based suggestion generation and comparison
- **Configuration Persistence** - YAML-based config with history tracking
- **Multi-Format Export** - Export data as JSON, YAML, CSV, or HTML reports
- **Event Streaming** - Async event broadcasting to connected clients
- **Integration Tests** - 21 comprehensive end-to-end tests covering all workflows

🚀 **Dashboard Quick Start:**
```bash
# Start dashboard (automatic)
bindings-generat library.zip

# Access dashboard
open http://localhost:8080

# Export results
curl http://localhost:8080/api/sessions/cudnn/export?format=html > report.html
```

📖 **For detailed dashboard usage, see [DASHBOARD_USAGE.md](DASHBOARD_USAGE.md)**

See [STATUS.md](STATUS.md) and [ROADMAP.md](ROADMAP.md) for detailed progress tracking.

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

## Contributing

Contributions are welcome! Please read CONTRIBUTING.md for guidelines.
