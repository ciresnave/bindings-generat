# Sub-Crate Auto-Splitting

## Overview

The `crate-splitter` crate provides automatic sub-crate splitting based on module dependency analysis. It uses graph algorithms to detect independent modules and strongly connected components that can be extracted into separate crates.

## Features

- **Dependency Graph Construction**: Parses Rust source files to build a complete module dependency graph
- **SCC Detection**: Uses Tarjan's algorithm to find strongly connected components
- **Quality Scoring**: Evaluates splits based on cohesion, coupling, size, and public API surface
- **Automatic Generation**: Creates Cargo.toml and lib.rs files for each sub-crate
- **Tool Integration**: Available as a tool in the LLM orchestrator

## Architecture

### 1. Dependency Graph Builder

The `DependencyGraph` analyzes Rust source files to extract:
- Module names and paths
- Use statements (direct and pub use)
- Module visibility (public vs private)
- Line counts for sizing

```rust
use crate_splitter::DependencyGraph;

let graph = DependencyGraph::from_directory("./src")?;
```

### 2. SCC Detector

Uses Tarjan's strongly connected component algorithm to find modules that form cycles (tight coupling):

```rust
use crate_splitter::SccDetector;

let detector = SccDetector::new(&graph);
let sccs = detector.detect()?;
```

### 3. Quality Scorer

Evaluates each SCC based on:
- **Cohesion** (0-1): How tightly related modules are within the SCC
- **External Coupling**: Number of dependencies outside the SCC
- **Size**: Total lines of code
- **Public API**: Whether it exposes public functionality

Thresholds for splitting:
- Minimum 5000 lines (configurable)
- Cohesion >= 0.7
- External coupling <= 10
- Must have public API

```rust
use crate_splitter::QualityScorer;

let scorer = QualityScorer::new(&graph);
let quality = scorer.score(&scc);

if quality.should_split(5000) {
    println!("Score: {}", quality.score()); // 0-100
}
```

### 4. Split Generator

Creates sub-crate artifacts:
- Generates crate name from module prefixes
- Creates Cargo.toml with proper metadata
- Generates lib.rs with re-exports
- Preserves module visibility

```rust
use crate_splitter::SplitGenerator;

let generator = SplitGenerator::new(&graph);
let split = generator.generate_split(&scc, quality)?;

// split.cargo_toml - ready to write
// split.lib_rs - ready to write
```

## Usage as a Tool

The splitter is integrated into the tool registry and can be called by the LLM orchestrator:

```rust
use tools::ToolRegistry;

let registry = ToolRegistry::new();

let result = registry.execute_tool(
    "split_crates",
    r#"{
        "source_directory": "./bindings-output/src",
        "min_module_size": 5000
    }"#
).await?;

// result contains:
// - total_modules: number of modules analyzed
// - suggested_splits: number of sub-crate candidates
// - splits: array of split details with quality scores
```

## Algorithm Details

### Tarjan's SCC Algorithm

Finds all strongly connected components in O(V + E) time:
1. DFS traversal with discovery times
2. Track lowest reachable ancestor
3. Detect cycles when returning from recursion
4. Extract components when root node found

### Quality Metrics

**Cohesion** = internal_edges / max_possible_edges
- Measures how interconnected modules within the SCC are
- Higher cohesion = better candidate for extraction

**Coupling** = count(edges_to_external_modules)
- Measures dependencies on modules outside the SCC
- Lower coupling = easier to extract as independent crate

**Quality Score** = 0.3×size + 0.4×cohesion + 0.2×coupling + 0.1×api
- Weighted combination of all metrics
- Scale: 0-100 (higher is better)

## Example Workflow

```rust
use crate_splitter::analyze_and_split;

// Full pipeline in one call
let graph = DependencyGraph::from_directory("./src")?;
let splits = analyze_and_split(&graph, 5000)?;

for split in splits {
    println!("Sub-crate: {}", split.name);
    println!("  Modules: {:?}", split.modules);
    println!("  Quality: {}", split.quality_score);
    
    // Write files
    std::fs::write(
        format!("{}/Cargo.toml", split.name),
        split.cargo_toml
    )?;
    std::fs::write(
        format!("{}/src/lib.rs", split.name),
        split.lib_rs
    )?;
}
```

## Integration Points

### With FFI Bindings Generation (Stage 2)

After generating FFI bindings:
1. Analyze the generated modules
2. Detect natural boundaries (e.g., tensor ops, memory ops, device ops)
3. Split into focused sub-crates
4. Each sub-crate has minimal dependencies

### With Safe Wrapper Generation (Stage 3)

After generating safe wrappers:
1. Analyze high-level module organization
2. Extract builder patterns as separate crate
3. Extract error types as separate crate
4. Core functionality remains in main crate

### With LLM Orchestration

The LLM can:
1. Query the tool for split suggestions
2. Review quality scores
3. Accept/reject individual splits
4. Request different thresholds

## Tests

```bash
cargo test --package crate-splitter
```

Tests cover:
- Empty graph handling
- Common prefix extraction
- Crate name generation
- Quality threshold logic
- Score calculation

## Future Enhancements

- [ ] Inter-crate optimization (minimize cross-crate calls)
- [ ] Feature flag generation (make sub-crates optional)
- [ ] Workspace Cargo.toml generation
- [ ] Automatic import rewriting
- [ ] LLM validation of split quality (semantic coherence)
- [ ] Visualization of dependency graph
- [ ] Incremental splitting (split already-split crates)

## Related Documentation

- [ARCHITECTURE.md](../../ARCHITECTURE.md) - Overall system architecture
- [ROADMAP.md](../../ROADMAP.md) - Development roadmap (Phase 4)
- [crates/tools/](../tools/) - Tool registry integration
