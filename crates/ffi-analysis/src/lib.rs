//! Language-agnostic FFI analysis and pattern detection
//!
//! This crate provides analysis of FFI bindings to detect patterns like:
//! - RAII pairs (constructor/destructor functions)
//! - Error handling patterns
//! - Resource ownership and lifetime
//! - Builder patterns and typestate requirements
//!
//! The analysis is language-agnostic and can be used as a foundation
//! for generating safe bindings in any target language.

pub mod analyzer;
pub mod enrichment;
pub mod test_helpers;

// Re-export commonly used types
pub use analyzer::{AnalysisResult, OwnershipAnalyzer};
pub use enrichment::{ContextSource, EnhancedContext, FunctionContext};
