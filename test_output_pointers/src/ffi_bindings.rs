// Enforce safety best practices for FFI code
#![deny(unsafe_op_in_unsafe_fn)]
#![deny(improper_ctypes)]
#![deny(improper_ctypes_definitions)]
#![warn(missing_docs)]
#![warn(clippy::missing_safety_doc)]

//! # FFI Bindings
//!
//! Auto-generated unsafe FFI bindings with comprehensive documentation.
//!
//! ⚠️  **All functions in this module are unsafe** and require careful use.
//! Read the documentation for each function thoroughly before calling.
//!
//! ## Library Statistics
//!
//! - Functions: 3
//! - Types: 2
//! - Enums: 0
//! - Constants: 0
//!

/// Type alias for `CudaHandle`
///
/// This is an opaque handle type from the C library.
pub type CudaHandle = * mut :: std :: os :: raw :: c_void ;
/// C struct `Node`
///
/// # Fields
///
/// - `_unused`: u8
# [repr (C)] # [derive (Debug , Copy , Clone)] pub struct Node { _unused : [u8 ; 0] , }
extern "C" {
    /// testFunc1
    ///
    /// # Safety
    ///
    /// This function is unsafe because:
    /// - It directly calls C code with no runtime checks
    ///
    /// # Performance
    ///
    /// Complexity: Unknown
    ///
    # [doc = " Test 1: Two-level pointer *const *mut (like cudaMemcpyBatchAsync dsts)"] pub fn testFunc1 (dsts : * mut * const :: std :: os :: raw :: c_void) ;

}

extern "C" {
    /// testFunc2
    ///
    /// # Safety
    ///
    /// This function is unsafe because:
    /// - It directly calls C code with no runtime checks
    ///
    /// # Performance
    ///
    /// Complexity: Unknown
    ///
    # [doc = " Test 2: Two-level pointer *mut *const (like cudaStreamGetCaptureInfo dependencies_out)"] pub fn testFunc2 (dependencies_out : * const * mut Node) ;

}

/// C struct `Params`
///
/// # Fields
///
/// - `_unused`: u8
# [repr (C)] # [derive (Debug , Copy , Clone)] pub struct Params { _unused : [u8 ; 0] , }
extern "C" {
    /// testFunc3
    ///
    /// # Safety
    ///
    /// This function is unsafe because:
    /// - It directly calls C code with no runtime checks
    ///
    /// # Performance
    ///
    /// Complexity: Unknown
    ///
    pub fn testFunc3 (paramsarray : * const Params) ;

}

// Rust-style name aliases for idiomatic usage
//
// These aliases provide snake_case names following Rust conventions
// while the original C-style names remain available for compatibility.


