//! Tests for RAII pattern detection with typedef'd pointer handles
//!
//! These tests verify that the analyzer correctly detects lifecycle pairs
//! for handle types that are typedef'd to pointers (like CUDA/cuDNN handles).

use c_header_analyzer::{FfiFunction, FfiInfo, FfiParam, TypeSpec};
use ffi_analysis::analyzer::raii::detect_raii_patterns;
use std::collections::HashMap;

/// Helper to add a typedef'd pointer handle type to the map
fn add_typedef_handle(type_aliases: &mut HashMap<String, TypeSpec>, name: &str, target: &str) {
    type_aliases.insert(
        name.to_string(),
        TypeSpec {
            parsed_from: format!("*mut {}", target),
            base: Some(target.to_string()),
            full_path: Some(target.to_string()),
            pointer_depth: 1,
            pointer_mut: vec![true],
            qualifiers: vec![],
            array: None,
            fn_ptr: None,
        },
    );
}

/// Helper to create a parameter with pointer metadata
fn create_param(name: &str, ty: &str, pointer_depth: usize, pointer_mut: Vec<bool>) -> FfiParam {
    FfiParam {
        parsed_from: format!("{}: {}", name, ty),
        name: name.to_string(),
        ty: ty.to_string(),
        pointer_depth,
        pointer_mut: pointer_mut.clone(),
        ty_spec: TypeSpec {
            parsed_from: ty.to_string(),
            base: Some(ty.to_string()),
            full_path: Some(ty.to_string()),
            pointer_depth,
            pointer_mut,
            qualifiers: vec![],
            array: None,
            fn_ptr: None,
        },
    }
}

/// Helper to create a function
fn create_function(name: &str, params: Vec<FfiParam>, return_type: &str) -> FfiFunction {
    FfiFunction {
        parsed_from: format!("extern \"C\" fn {}(...)", name),
        name: name.to_string(),
        params,
        return_type: return_type.to_string(),
        return_spec: None,
        docs: None,
        source_file: None,
        source_library: None,
    }
}

#[test]
fn test_detects_lifecycle_pair_for_typedef_handle() {
    // Simulate CUDA-style handle: cudnnHandle_t = *mut cudnnContext
    let mut type_aliases = HashMap::new();
    add_typedef_handle(&mut type_aliases, "cudnnHandle_t", "cudnnContext");

    // Create function: cudnnStatus_t cudnnCreate(cudnnHandle_t *handle)
    // At FFI level, the parameter is:
    // - ty: "cudnnHandle_t" (the typedef name)
    // - pointer_depth: 1 (it's a pointer to the typedef)
    // - pointer_mut: [true] (the pointer is mutable)
    let create_fn = create_function(
        "cudnnCreate",
        vec![create_param("handle", "cudnnHandle_t", 1, vec![true])],
        "cudnnStatus_t",
    );

    // Destroy function: cudnnStatus_t cudnnDestroy(cudnnHandle_t handle)
    // At FFI level, the parameter is:
    // - ty: "cudnnHandle_t"
    // - pointer_depth: 0 (it's the handle itself, not a pointer)
    let destroy_fn = create_function(
        "cudnnDestroy",
        vec![create_param("handle", "cudnnHandle_t", 0, vec![])],
        "cudnnStatus_t",
    );

    let ffi_info = FfiInfo {
        functions: vec![create_fn, destroy_fn],
        types: vec![],
        enums: vec![],
        constants: vec![],
        type_aliases,
        opaque_types: vec![],
        dependencies: vec![],`n        libraries: vec![],        libraries: vec![],    };

    let patterns = detect_raii_patterns(&ffi_info);

    // Verify handle type is detected
    assert!(
        patterns
            .handle_types
            .iter()
            .any(|h| h.name == "cudnnHandle_t"),
        "cudnnHandle_t should be detected as a handle type"
    );

    // Verify lifecycle pair is detected
    let pair = patterns
        .lifecycle_pairs
        .iter()
        .find(|p| p.handle_type == "cudnnHandle_t");

    assert!(
        pair.is_some(),
        "Lifecycle pair should be detected for cudnnHandle_t"
    );

    let pair = pair.unwrap();
    assert_eq!(pair.create_fn, "cudnnCreate");
    assert_eq!(pair.destroy_fn, "cudnnDestroy");
    assert!(
        pair.confidence > 0.5,
        "Confidence should be > 0.5, got {}",
        pair.confidence
    );
}

#[test]
fn test_detects_multiple_lifecycle_pairs() {
    let mut type_aliases = HashMap::new();
    add_typedef_handle(&mut type_aliases, "cudaStream_t", "CUstream_st");
    add_typedef_handle(&mut type_aliases, "cudaEvent_t", "CUevent_st");

    let functions = vec![
        // Stream create/destroy
        create_function(
            "cudaStreamCreate",
            vec![create_param("pStream", "cudaStream_t", 1, vec![true])],
            "cudaError_t",
        ),
        create_function(
            "cudaStreamDestroy",
            vec![create_param("stream", "cudaStream_t", 0, vec![])],
            "cudaError_t",
        ),
        // Event create/destroy
        create_function(
            "cudaEventCreate",
            vec![create_param("event", "cudaEvent_t", 1, vec![true])],
            "cudaError_t",
        ),
        create_function(
            "cudaEventDestroy",
            vec![create_param("event", "cudaEvent_t", 0, vec![])],
            "cudaError_t",
        ),
    ];

    let ffi_info = FfiInfo {
        functions,
        types: vec![],
        enums: vec![],
        constants: vec![],
        type_aliases,
        opaque_types: vec![],
        dependencies: vec![],`n        libraries: vec![],
    };

    let patterns = detect_raii_patterns(&ffi_info);

    // Should detect both handle types
    assert_eq!(
        patterns.handle_types.len(),
        2,
        "Should detect 2 handle types"
    );

    // Should detect both lifecycle pairs
    assert!(
        patterns.lifecycle_pairs.len() >= 2,
        "Should detect at least 2 lifecycle pairs, found {}",
        patterns.lifecycle_pairs.len()
    );

    // Verify specific pairs
    assert!(
        patterns
            .lifecycle_pairs
            .iter()
            .any(|p| p.handle_type == "cudaStream_t" && p.create_fn == "cudaStreamCreate"),
        "Should detect cudaStream_t lifecycle pair"
    );

    assert!(
        patterns
            .lifecycle_pairs
            .iter()
            .any(|p| p.handle_type == "cudaEvent_t" && p.create_fn == "cudaEventCreate"),
        "Should detect cudaEvent_t lifecycle pair"
    );
}

#[test]
fn test_output_param_with_additional_params() {
    // Test function with output param PLUS other parameters
    // cudnnStatus_t cudnnCreateWithFlags(cudnnHandle_t *handle, unsigned int flags)
    let mut type_aliases = HashMap::new();
    add_typedef_handle(&mut type_aliases, "cudnnHandle_t", "cudnnContext");

    let create_fn = create_function(
        "cudnnCreateWithFlags",
        vec![
            create_param("handle", "cudnnHandle_t", 1, vec![true]),
            create_param("flags", "c_uint", 0, vec![]),
        ],
        "cudnnStatus_t",
    );

    let destroy_fn = create_function(
        "cudnnDestroy",
        vec![create_param("handle", "cudnnHandle_t", 0, vec![])],
        "cudnnStatus_t",
    );

    let ffi_info = FfiInfo {
        functions: vec![create_fn, destroy_fn],
        types: vec![],
        enums: vec![],
        constants: vec![],
        type_aliases,
        opaque_types: vec![],
        dependencies: vec![],`n        libraries: vec![],
    };

    let patterns = detect_raii_patterns(&ffi_info);

    // Should still detect the pair
    let pair = patterns
        .lifecycle_pairs
        .iter()
        .find(|p| p.create_fn == "cudnnCreateWithFlags");

    assert!(
        pair.is_some(),
        "Should detect lifecycle pair even with additional parameters"
    );
}

#[test]
fn test_does_not_detect_const_output_param() {
    // *const handle_t should NOT be detected as output parameter
    let mut type_aliases = HashMap::new();
    add_typedef_handle(&mut type_aliases, "cudnnHandle_t", "cudnnContext");

    let not_create_fn = create_function(
        "cudnnUseHandle",
        vec![
            create_param("handle", "cudnnHandle_t", 1, vec![false]), // const pointer
        ],
        "cudnnStatus_t",
    );

    let destroy_fn = create_function(
        "cudnnDestroy",
        vec![create_param("handle", "cudnnHandle_t", 0, vec![])],
        "cudnnStatus_t",
    );

    let ffi_info = FfiInfo {
        functions: vec![not_create_fn, destroy_fn],
        types: vec![],
        enums: vec![],
        constants: vec![],
        type_aliases,
        opaque_types: vec![],
        dependencies: vec![],`n        libraries: vec![],
    };

    let patterns = detect_raii_patterns(&ffi_info);

    // Should NOT detect a lifecycle pair (const pointer is not an output param)
    assert_eq!(
        patterns.lifecycle_pairs.len(),
        0,
        "Should not detect lifecycle pair for const pointer"
    );
}
