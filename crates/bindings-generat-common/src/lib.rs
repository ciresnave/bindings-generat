//! Common systems shared between bindings-generat and its tools
//!
//! This crate contains the core systems that need to be accessed by both
//! the main bindings-generat binary and the tool implementations:
//!
//! - **Iterative Refinement**: Code validation, improvement, and alternatives
//! - **Sub-Crate Splitting**: Dependency analysis and crate organization
//! - **Learning System**: Pattern extraction and feedback loops

pub mod iterative_refinement;
pub mod learning;
pub mod sub_crate_splitter;

// Re-export commonly used types
pub use iterative_refinement::{
    AlternativeGenerator, BindingsImprover, IterativeRefiner, RefinementConfig, RefinementValidator,
};
pub use learning::{LearningSystem, PatternExtractor};
pub use sub_crate_splitter::{DependencyAnalyzer, SplitConfig, SubcrateScorer, SubcrateSplitter};
