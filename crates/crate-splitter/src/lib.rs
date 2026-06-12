//! Automatic sub-crate splitting based on module dependency analysis
//!
//! This crate analyzes module dependencies in generated bindings and automatically
//! splits them into smaller, focused sub-crates when beneficial. It uses graph
//! algorithms to detect independent modules and strongly connected components.
//!
//! ## Algorithm
//!
//! 1. **Build Dependency Graph**: Parse module files to extract imports and uses
//! 2. **Detect Communities**: Use Tarjan's SCC algorithm to find strongly connected modules
//! 3. **Score Quality**: Calculate metrics (cohesion, coupling, size) for each potential split
//! 4. **Generate Sub-crates**: Create separate Cargo.toml and update imports for accepted splits
//! 5. **Validate**: Ensure all splits compile independently
//!
//! ## Example
//!
//! ```rust
//! use crate_splitter::{DependencyGraph, analyze_and_split};
//!
//! # fn main() -> anyhow::Result<()> {
//! let graph = DependencyGraph::from_directory("./src")?;
//! let splits = analyze_and_split(&graph, 5000)?; // Min 5000 lines per sub-crate
//!
//! for split in splits {
//!     println!("Sub-crate: {} ({} modules)", split.name, split.modules.len());
//! }
//! # Ok(())
//! # }
//! ```

mod dependency_graph;
mod quality_scorer;
mod scc_detector;
mod split_generator;

pub use dependency_graph::{DependencyGraph, Module, ModuleDependency};
pub use quality_scorer::{QualityScorer, SplitQuality};
pub use scc_detector::{SccDetector, StronglyConnectedComponent};
pub use split_generator::{SplitGenerator, SubCrateSplit};

use anyhow::Result;

/// Analyze module dependencies and generate sub-crate splits
pub fn analyze_and_split(
    graph: &DependencyGraph,
    min_module_size: usize,
) -> Result<Vec<SubCrateSplit>> {
    // Detect strongly connected components
    let scc_detector = SccDetector::new(graph);
    let sccs = scc_detector.detect()?;

    // Score each potential split
    let scorer = QualityScorer::new(graph);
    let scored_sccs: Vec<_> = sccs.iter().map(|scc| (scc, scorer.score(scc))).collect();

    // Generate splits for high-quality SCCs
    let generator = SplitGenerator::new(graph);
    let mut splits = Vec::new();

    for (scc, quality) in scored_sccs {
        if quality.should_split(min_module_size) {
            if let Ok(split) = generator.generate_split(scc, quality) {
                splits.push(split);
            }
        }
    }

    Ok(splits)
}
