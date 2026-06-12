//! Unsafe FFI bindings generation for Rust
//!
//! This crate generates raw `unsafe` FFI bindings from C/C++ headers using bindgen.
//! It provides utilities for parsing and analyzing the generated bindings.
//!
//! The generated bindings are meant to be wrapped by safe abstractions
//! provided by the `safe-wrappers-gen-rust` crate.

pub mod ffi;

// Re-export commonly used types
pub use ffi::{FfiFunction, FfiInfo, FfiType};
