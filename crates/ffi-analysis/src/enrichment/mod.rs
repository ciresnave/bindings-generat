//! Context enrichment - combines analyzer results with documentation
//!
//! This module bridges enrichment (docs, examples) with analysis (patterns, ownership).
//! It depends on analyzer modules, so must remain in ffi-analysis crate.

pub mod context;

pub use context::{ContextSource, EnhancedContext, FunctionContext};
