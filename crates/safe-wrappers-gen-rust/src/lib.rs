//! Safe, idiomatic Rust wrapper generation
//!
//! This crate generates safe Rust wrappers around unsafe FFI bindings.
//! It uses the analysis from `ffi-analysis` and the raw bindings from
//! `ffi-bindings-gen-rust` to create:
//! - RAII types with automatic Drop implementations
//! - Safe function wrappers with proper error handling
//! - Builder patterns for complex initialization
//! - Type-safe APIs that prevent misuse
//!
//! The generated wrappers encapsulate all `unsafe` code and provide
//! idiomatic Rust interfaces.

pub mod assertions;
pub mod generator;
pub mod llm_config;
pub mod testing;
pub mod tooling;
pub mod wrapper_info;
pub mod wrapper_info_builder;

#[cfg(test)]
pub mod test_helpers;

// Re-export commonly used types
pub use generator::GeneratedCode;
pub use llm_config::LlmConfig;
// TODO: SafeWrapperGenerator needs refactoring for new crate structure
