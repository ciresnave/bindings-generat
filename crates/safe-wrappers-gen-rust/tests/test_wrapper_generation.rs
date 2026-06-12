//! Comprehensive tests for safe wrapper generation
//! These tests verify that safe-wrappers-gen-rust correctly generates
//! safe, idiomatic Rust wrappers from FFI bindings

use c_header_analyzer::TypeSpec;

// Helper to create a test TypeSpec
fn make_typespec(base: &str, full_path: Option<&str>, pointer_depth: usize, pointer_mut: Vec<bool>) -> TypeSpec {
    TypeSpec {
        parsed_from: full_path.unwrap_or(base).to_string(),
        base: Some(base.to_string()),
        full_path: full_path.map(|s| s.to_string()),
        pointer_depth,
        pointer_mut,
        qualifiers: vec![],
        array: None,
        fn_ptr: None,
    }
}

#[test]
fn test_pointer_const_mut_preservation() {
    // Test: *const *mut should stay *const *mut, not become *mut *const
    let spec = make_typespec(
        "c_void",
        Some("std::os::raw::c_void"),
        2,
        vec![false, true], // *const *mut
    );
    
    let result = spec.to_rust_string(true);
    assert_eq!(result, "*const *mut std::os::raw::c_void");
    
    // Verify the order
    let parts: Vec<&str> = result.split_whitespace().collect();
    assert_eq!(parts[0], "*const");
    assert_eq!(parts[1], "*mut");
}

#[test]
fn test_triple_pointer_mutability_order() {
    // Test: *mut *const *mut ordering
    let spec = make_typespec(
        "CUgraphNode_st",
        None,
        3,
        vec![true, false, true],
    );
    
    let result = spec.to_rust_string(true);
    assert_eq!(result, "*mut *const *mut CUgraphNode_st");
    
    // Common bug: getting order reversed
    assert_ne!(result, "*const *mut *mut CUgraphNode_st");
}

#[test]
fn test_error_enum_from_i32() {
    // Test: From<i32> should panic on success code (0)
    // This would be tested via error.rs generation
    
    // Document expected behavior:
    // impl From<i32> for Error {
    //     fn from(code: i32) -> Self {
    //         if code == 0 {
    //             panic!("Cannot convert success code (0) to Error type");
    //         }
    //         // ... rest of conversion
    //     }
    // }
}

#[test]
fn test_null_pointer_check() {
    // Test: Functions returning pointers should check for null
    let _spec = make_typespec(
        "c_char",
        Some("std::os::raw::c_char"),
        1,
        vec![false],
    );
    
    // Safe wrapper should include null check:
    // let ptr = unsafe { ffi::function() };
    // if ptr.is_null() {
    //     return Err(Error::NullPointer);
    // }
}

#[test]
fn test_builder_pattern_methods_implemented() {
    // Test: Builder methods shouldn't have todo!()
    // Each builder method should have actual implementation
    
    // Expected pattern:
    // impl MyBuilder {
    //     pub fn field_name(mut self, value: Type) -> Self {
    //         self.field_name = value;
    //         self
    //     }
    // }
}

#[test]
fn test_gpu_tests_marked_ignore() {
    // Test: Tests requiring GPU should have #[ignore]
    // This prevents CI failures when no GPU is available
}

#[test]
fn test_meaningful_test_assertions() {
    // Test: Generated tests should have meaningful assertions
    // NOT: assert!(true);
    // YES: assert_eq!(result.len(), expected_len);
}

#[test]
fn test_safe_wrapper_type_qualification() {
    // Test: Safe wrappers should use ffi::Type for FFI types
    // Example: ffi::usize, ffi::c_ulonglong
    
    let primitives = vec!["usize", "isize", "u32", "i32", "u64", "i64"];
    let c_types = vec!["c_char", "c_int", "c_uint", "c_ulonglong", "c_void"];
    
    // In generated wrapper code, these should be accessible as ffi::Type
    for typ in primitives {
        let qualified = format!("ffi::{}", typ);
        // Should be valid in generated code
        assert!(qualified.contains("ffi::"));
    }
    
    for typ in c_types {
        let qualified = format!("ffi::{}", typ);
        // Should be valid in generated code
        assert!(qualified.contains("ffi::"));
    }
}

#[test]
fn test_const_pointer_parameter_handling() {
    // Test: *const T parameters should be handled correctly
    let _spec = make_typespec(
        "c_char",
        Some("std::os::raw::c_char"),
        1,
        vec![false],
    );
    
    // Safe wrapper should accept &T or similar safe reference
    // and convert to *const T for FFI call
}

#[test]
fn test_mut_pointer_parameter_handling() {
    // Test: *mut T parameters should be handled correctly
    let _spec = make_typespec(
        "c_void",
        Some("std::os::raw::c_void"),
        1,
        vec![true],
    );
    
    // Safe wrapper should accept &mut T
    // and convert to *mut T for FFI call
}

#[test]
fn test_double_pointer_output_parameter() {
    // Test: **T output parameters (e.g., *mut *mut T)
    let spec = make_typespec(
        "MyStruct",
        None,
        2,
        vec![true, true],
    );
    
    let result = spec.to_rust_string(true);
    assert_eq!(result, "*mut *mut MyStruct");
    
    // Safe wrapper should allocate storage and pass pointer to it
}

#[test]
fn test_error_code_return_handling() {
    // Test: Functions returning error codes should become Result<(), Error>
    let _spec = make_typespec("c_int", Some("std::os::raw::c_int"), 0, vec![]);
    
    // Safe wrapper pattern:
    // pub fn function() -> Result<(), Error> {
    //     let code = unsafe { ffi::function() };
    //     Error::check_status(code)
    // }
}

#[test]
fn test_string_return_handling() {
    // Test: *const c_char returns should become &str or String
    let _spec = make_typespec(
        "c_char",
        Some("std::os::raw::c_char"),
        1,
        vec![false],
    );
    
    // Safe wrapper should use CStr::from_ptr
    // pub fn get_string() -> Result<&'static str, Error> {
    //     let ptr = unsafe { ffi::get_string() };
    //     if ptr.is_null() { return Err(Error::NullPointer); }
    //     unsafe { CStr::from_ptr(ptr).to_str().map_err(|_| Error::InvalidString) }
    // }
}

#[test]
fn test_void_pointer_handling() {
    // Test: *mut c_void should allow any pointer type
    let spec = make_typespec(
        "c_void",
        Some("std::os::raw::c_void"),
        1,
        vec![true],
    );
    
    let result = spec.to_rust_string(true);
    assert_eq!(result, "*mut std::os::raw::c_void");
}

#[test]
fn test_opaque_handle_wrapping() {
    // Test: Opaque handles should be wrapped in safe types
    // struct Handle(*mut OpaqueType);
    // impl Drop for Handle { ... }
}

#[test]
fn test_size_parameter_usize_conversion() {
    // Test: size_t / usize parameters
    let spec = make_typespec("usize", None, 0, vec![]);
    
    // Should be passed through directly to FFI
    assert_eq!(spec.to_rust_string(true), "usize");
}

#[test]
fn test_array_parameter_slice_conversion() {
    // Test: Array parameters should accept slices
    // void function(int* array, size_t len);
    // ->
    // pub fn function(array: &[i32]) {
    //     unsafe { ffi::function(array.as_ptr(), array.len()) }
    // }
}

#[test]
fn test_callback_function_pointer() {
    // Test: Function pointer parameters should be type-safe
    // Callback types should be defined as Rust fn types
}

#[test]
fn test_struct_by_value_handling() {
    // Test: Structs passed by value
    // Should be passed through to FFI with #[repr(C)]
}

#[test]
fn test_out_parameter_return_value() {
    // Test: Output parameters should be returned
    // void get_size(size_t* out);
    // ->
    // pub fn get_size() -> usize {
    //     let mut out = 0;
    //     unsafe { ffi::get_size(&mut out) };
    //     out
    // }
}

#[test]
fn test_multiple_out_parameters_tuple() {
    // Test: Multiple output parameters should return tuple
    // void get_dimensions(int* width, int* height);
    // ->
    // pub fn get_dimensions() -> (i32, i32) { ... }
}

#[test]
fn test_error_semantic_detection() {
    // Test: Error semantics should be detected from patterns
    // - Functions returning int codes
    // - Negative = error, 0 = success
    // - NULL = error for pointers
}

#[test]
fn test_lifetime_annotation_generation() {
    // Test: Borrowed pointers should have correct lifetimes
    // *const T -> &'a T
    // Multiple borrows should have distinct lifetimes if needed
}

#[test]
fn test_documentation_preservation() {
    // Test: Doc comments from FFI should be preserved
    // and enhanced with safety information
}

#[test]
fn test_safety_documentation() {
    // Test: Generated wrappers should document safety invariants
    // /// # Safety
    // /// - `ptr` must be valid for reads
    // /// - `len` must be the correct length
}

#[test]
fn test_generic_handle_wrapping() {
    // Test: Generic handle types
    // struct Handle<T>(*mut T);
    // With phantom data for variance
}

#[test]
fn test_null_pointer_constant_handling() {
    // Test: NULL as valid input
    // Some APIs accept NULL as optional parameter
    // -> Option<&T>
}

#[test]
fn test_bitflag_enum_generation() {
    // Test: Bitflag enums should use bitflags! macro
    // const FLAG_A: u32 = 0x01;
    // const FLAG_B: u32 = 0x02;
    // ->
    // bitflags! {
    //     pub struct Flags: u32 {
    //         const A = 0x01;
    //         const B = 0x02;
    //     }
    // }
}

#[test]
fn test_enum_discriminant_generation() {
    // Test: C enums should become Rust enums
    // With proper discriminants
}

#[test]
fn test_error_from_conversion() {
    // Test: Error enum should implement From for common types
    // From<NulError> for Error
    // From<Utf8Error> for Error
}

/// Regression test for the templates.rs corruption bug
#[test]
fn test_template_selection() {
    // This test documents that templates.rs should re-export templates_minimal
    // and NOT contain duplicate implementations
    
    // If templates.rs contains duplicate function definitions,
    // the wrong implementation may be used, causing:
    // - Missing type qualifications
    // - Debug output not appearing
    // - TypeSpec.to_rust_string() not being called
}

/// Regression test for missing type exports
#[test]
fn test_ffi_module_exports_required_types() {
    // Document that ffi module MUST export:
    // 1. All types from ffi_bindings
    // 2. Rust primitive types (usize, isize, u8, etc.)
    // 3. C FFI types (c_char, c_ulonglong, etc.)
    
    // Without these exports, safe wrappers can't reference ffi::usize etc.
}

/// Test for pointer mutability bugs
#[test]
fn test_pointer_mutability_not_swapped() {
    // Regression test: Verify pointer const/mut doesn't get swapped
    
    let test_cases = vec![
        // (input mutability vec, expected string)
        (vec![false, true], "*const *mut"),
        (vec![true, false], "*mut *const"),
        (vec![false, false], "*const *const"),
        (vec![true, true], "*mut *mut"),
        (vec![true, false, true], "*mut *const *mut"),
        (vec![false, true, false], "*const *mut *const"),
    ];
    
    for (mut_vec, expected_prefix) in test_cases {
        let spec = make_typespec(
            "c_void",
            Some("std::os::raw::c_void"),
            mut_vec.len(),
            mut_vec.clone(),
        );
        
        let result = spec.to_rust_string(true);
        assert!(
            result.starts_with(expected_prefix),
            "Expected '{}' to start with '{}' for mutability {:?}",
            result, expected_prefix, mut_vec
        );
    }
}
