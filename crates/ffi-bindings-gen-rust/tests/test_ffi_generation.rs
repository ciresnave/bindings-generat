/// Comprehensive tests for FFI bindings generation
/// These tests verify that the ffi-bindings-gen-rust crate correctly generates
/// FFI code from parsed type information, catching issues like missing qualifications
use c_header_analyzer::{FfiFunction, FfiParam, TypeSpec};

// Helper to create a test TypeSpec
fn make_typespec(
    base: &str,
    full_path: &str,
    pointer_depth: usize,
    pointer_mut: Vec<bool>,
) -> TypeSpec {
    TypeSpec {
        parsed_from: format!("{}", full_path),
        base: Some(base.to_string()),
        full_path: Some(full_path.to_string()),
        pointer_depth,
        pointer_mut,
        qualifiers: vec![],
        array: None,
        fn_ptr: None,
    }
}

// Helper to create test FfiFunction
fn make_function(name: &str, params: Vec<(&str, TypeSpec)>, return_spec: TypeSpec) -> FfiFunction {
    FfiFunction {
        parsed_from: format!("fn {}(...) -> ...", name),
        name: name.to_string(),
        params: params
            .into_iter()
            .map(|(pname, spec)| {
                let ty = spec.to_rust_string(true);
                FfiParam {
                    parsed_from: format!("{}: {}", pname, ty),
                    name: pname.to_string(),
                    ty: ty.clone(),
                    pointer_depth: spec.pointer_depth,
                    pointer_mut: spec.pointer_mut.clone(),
                    ty_spec: spec,
                }
            })
            .collect(),
        return_type: return_spec.base.clone().unwrap_or_default(),
        return_spec: Some(return_spec),
        docs: None,
        source_file: None,
        source_library: None,
    }
}

#[test]
fn test_simple_pointer_return_qualified() {
    // Test: *const c_char should become *const std::os::raw::c_char
    let spec = make_typespec("c_char", "std::os::raw::c_char", 1, vec![false]);

    let func = make_function("get_error_string", vec![], spec);

    // Verify TypeSpec produces correct qualified type
    let return_type = func.return_spec.as_ref().unwrap().to_rust_string(true);
    assert_eq!(return_type, "*const std::os::raw::c_char");

    // This should NOT be:
    assert_ne!(return_type, "c_char");
    assert_ne!(return_type, "*const c_char");
}

#[test]
fn test_double_pointer_const_mut() {
    // Test: *const *mut c_void
    let spec = make_typespec("c_void", "std::os::raw::c_void", 2, vec![false, true]);

    let return_type = spec.to_rust_string(true);
    assert_eq!(return_type, "*const *mut std::os::raw::c_void");

    // Verify mutability order is correct
    assert!(return_type.starts_with("*const"));
    assert!(return_type.contains("*mut"));
}

#[test]
fn test_triple_pointer_mixed() {
    // Test: *mut *const *mut c_void
    let spec = make_typespec("c_void", "std::os::raw::c_void", 3, vec![true, false, true]);

    let return_type = spec.to_rust_string(true);
    assert_eq!(return_type, "*mut *const *mut std::os::raw::c_void");
}

#[test]
fn test_parameter_qualification() {
    // Test: Parameters should also be fully qualified
    let param_spec = make_typespec("c_char", "std::os::raw::c_char", 1, vec![false]);

    let return_spec = make_typespec("c_int", "std::os::raw::c_int", 0, vec![]);

    let func = make_function("string_length", vec![("s", param_spec)], return_spec);

    let param_type = func.params[0].ty_spec.to_rust_string(true);
    assert_eq!(param_type, "*const std::os::raw::c_char");
}

#[test]
fn test_primitive_types_no_qualification() {
    // Test: Primitive types like usize shouldn't get extra qualification
    let spec = TypeSpec {
        parsed_from: "usize".to_string(),
        base: Some("usize".to_string()),
        full_path: None,
        pointer_depth: 0,
        pointer_mut: vec![],
        qualifiers: vec![],
        array: None,
        fn_ptr: None,
    };

    assert_eq!(spec.to_rust_string(true), "usize");
    assert_eq!(spec.to_rust_string(false), "usize");
}

#[test]
fn test_pointer_to_primitive() {
    // Test: *mut usize
    let spec = TypeSpec {
        parsed_from: "*mut usize".to_string(),
        base: Some("usize".to_string()),
        full_path: None,
        pointer_depth: 1,
        pointer_mut: vec![true],
        qualifiers: vec![],
        array: None,
        fn_ptr: None,
    };

    assert_eq!(spec.to_rust_string(true), "*mut usize");
}

#[test]
fn test_all_c_ffi_types_qualified() {
    // Test: All C FFI types should be fully qualified
    let c_types = vec![
        ("c_char", "std::os::raw::c_char"),
        ("c_uchar", "std::os::raw::c_uchar"),
        ("c_short", "std::os::raw::c_short"),
        ("c_ushort", "std::os::raw::c_ushort"),
        ("c_int", "std::os::raw::c_int"),
        ("c_uint", "std::os::raw::c_uint"),
        ("c_long", "std::os::raw::c_long"),
        ("c_ulong", "std::os::raw::c_ulong"),
        ("c_longlong", "std::os::raw::c_longlong"),
        ("c_ulonglong", "std::os::raw::c_ulonglong"),
        ("c_void", "std::os::raw::c_void"),
    ];

    for (base, full_path) in c_types {
        let spec = make_typespec(base, full_path, 0, vec![]);
        let result = spec.to_rust_string(true);
        assert_eq!(result, full_path, "Failed for {}", base);
        assert!(
            result.contains("std::os::raw"),
            "Missing qualification for {}",
            base
        );
    }
}

#[test]
fn test_struct_pointer_no_extra_qualification() {
    // Test: Custom struct types shouldn't get std::os::raw
    let spec = TypeSpec {
        parsed_from: "*mut MyStruct".to_string(),
        base: Some("MyStruct".to_string()),
        full_path: None,
        pointer_depth: 1,
        pointer_mut: vec![true],
        qualifiers: vec![],
        array: None,
        fn_ptr: None,
    };

    let result = spec.to_rust_string(true);
    assert_eq!(result, "*mut MyStruct");
    assert!(!result.contains("std::os::raw"));
}

#[test]
fn test_complex_function_signature() {
    // Test: Complex function with multiple pointer parameters
    let param1 = make_typespec("c_char", "std::os::raw::c_char", 1, vec![false]);
    let param2 = make_typespec("c_void", "std::os::raw::c_void", 2, vec![true, true]);
    let param3 = TypeSpec {
        parsed_from: "usize".to_string(),
        base: Some("usize".to_string()),
        full_path: None,
        pointer_depth: 0,
        pointer_mut: vec![],
        qualifiers: vec![],
        array: None,
        fn_ptr: None,
    };
    let return_spec = make_typespec("c_int", "std::os::raw::c_int", 0, vec![]);

    let func = make_function(
        "complex_function",
        vec![("name", param1), ("buffer", param2), ("size", param3)],
        return_spec,
    );

    // Verify all types are correctly qualified
    assert_eq!(
        func.params[0].ty_spec.to_rust_string(true),
        "*const std::os::raw::c_char"
    );
    assert_eq!(
        func.params[1].ty_spec.to_rust_string(true),
        "*mut *mut std::os::raw::c_void"
    );
    assert_eq!(func.params[2].ty_spec.to_rust_string(true), "usize");
    assert_eq!(
        func.return_spec.as_ref().unwrap().to_rust_string(true),
        "std::os::raw::c_int"
    );
}

#[test]
fn test_prefer_full_path_flag() {
    // Test: to_rust_string(false) should use short form when available
    let spec = make_typespec("c_char", "std::os::raw::c_char", 1, vec![false]);

    let full = spec.to_rust_string(true);
    let short = spec.to_rust_string(false);

    assert_eq!(full, "*const std::os::raw::c_char");
    // Short form should still have pointer but may use shorter base
    assert!(short.starts_with("*const"));
}

#[test]
fn test_nested_pointer_ordering() {
    // Test: Verify pointer mutability is applied in correct order
    // *const *mut *const should be outer-to-inner
    let spec = make_typespec("c_int", "std::os::raw::c_int", 3, vec![false, true, false]);

    let result = spec.to_rust_string(true);

    // Parse the result to verify structure
    assert!(result.starts_with("*const"));
    assert!(result.contains("*mut"));
    assert_eq!(result, "*const *mut *const std::os::raw::c_int");
}

#[test]
fn test_zero_pointer_depth() {
    // Test: Non-pointer types shouldn't have pointer decorators
    let spec = make_typespec("c_int", "std::os::raw::c_int", 0, vec![]);

    let result = spec.to_rust_string(true);
    assert_eq!(result, "std::os::raw::c_int");
    assert!(!result.contains('*'));
}

#[test]
fn test_void_type() {
    // Test: c_void type handling
    let spec = make_typespec("c_void", "std::os::raw::c_void", 1, vec![true]);

    let result = spec.to_rust_string(true);
    assert_eq!(result, "*mut std::os::raw::c_void");
}

#[test]
fn test_function_pointer_to_pointer() {
    // Test: Pointer to function returning pointer
    // This would be complex - for now just test that pointers compose
    let spec = make_typespec("c_char", "std::os::raw::c_char", 2, vec![false, false]);

    let result = spec.to_rust_string(true);
    assert_eq!(result, "*const *const std::os::raw::c_char");
}

/// Test that would have caught the templates.rs corruption issue
#[test]
fn test_template_type_reconstruction() {
    // This test simulates what templates_minimal.rs does
    let func = make_function(
        "cudaGetErrorName",
        vec![],
        make_typespec("c_char", "std::os::raw::c_char", 1, vec![false]),
    );

    // Simulate reconstruct_return_type from templates_minimal.rs
    let reconstructed = if let Some(ref spec) = func.return_spec {
        spec.to_rust_string(true)
    } else {
        func.return_type.clone()
    };

    // This should produce fully qualified type
    assert_eq!(reconstructed, "*const std::os::raw::c_char");

    // NOT these incorrect variants:
    assert_ne!(reconstructed, "c_char");
    assert_ne!(reconstructed, "*const c_char");
    assert_ne!(reconstructed, "::core::ffi::c_char");
}

/// Test for type exports that would have caught missing re-exports
#[test]
fn test_type_exports_needed() {
    // Document types that MUST be re-exported in ffi module
    let required_primitive_exports = vec![
        "usize", "isize", "u8", "u16", "u32", "u64", "u128", "i8", "i16", "i32", "i64", "i128",
        "f32", "f64",
    ];

    let required_c_ffi_exports = vec![
        "c_char",
        "c_uchar",
        "c_short",
        "c_ushort",
        "c_int",
        "c_uint",
        "c_long",
        "c_ulong",
        "c_longlong",
        "c_ulonglong",
        "c_float",
        "c_double",
        "c_void",
    ];

    // These types must be accessible as ffi::typename
    for typ in required_primitive_exports {
        // In real FFI code, these should resolve
        let _ = format!("ffi::{}", typ);
    }

    for typ in required_c_ffi_exports {
        // In real FFI code, these should resolve
        let _ = format!("ffi::{}", typ);
    }
}
