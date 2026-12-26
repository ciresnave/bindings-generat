//! Integration tests for RAII wrapper generation
//!
//! These tests verify that wrappers with Drop implementations and proper
//! constructors are generated for detected lifecycle pairs.
//!
//! These are higher-level integration tests that run the full pipeline.

use c_header_analyzer::{FfiFunction, FfiInfo, FfiParam, TypeSpec};
use ffi_analysis::analyzer::raii::detect_raii_patterns;
use safe_wrappers_gen_rust::generator;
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
        source_library: Some("test".to_string()),
    }
}

#[test]
fn test_generates_drop_implementation() {
    let mut type_aliases = HashMap::new();
    add_typedef_handle(&mut type_aliases, "cudnnHandle_t", "cudnnContext");

    let create_fn = create_function(
        "cudnnCreate",
        vec![create_param("handle", "cudnnHandle_t", 1, vec![true])],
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
        dependencies: vec![],
        libraries: vec![],
    };

    // Run the analysis
    let raii_patterns = detect_raii_patterns(&ffi_info);

    // Verify patterns were detected
    assert_eq!(
        raii_patterns.lifecycle_pairs.len(),
        1,
        "Should detect 1 lifecycle pair"
    );

    // Create minimal analysis result
    #[allow(deprecated)]
    let analysis = ffi_analysis::analyzer::AnalysisResult {
        raii_patterns,
        error_patterns: Default::default(),
        smart_errors: None,
        changelog_analysis: None,
        changelog_entries: vec![],
        builder_typestates: None,
        function_contexts: HashMap::new(),
        enhanced_docs: None,
        parameter_analysis: None,
    };

    // Generate code
    let generated = generator::generate_code(&ffi_info, &analysis, "test", None, false)
        .expect("Code generation should succeed");

    println!("Generated code:\n{}", generated.lib_rs);

    // Verify Drop implementation is generated
    assert!(
        generated.lib_rs.contains("impl Drop for CudnnHandle"),
        "Should generate Drop implementation for CudnnHandle"
    );

    assert!(
        generated.lib_rs.contains("fn drop(&mut self)"),
        "Drop implementation should have drop method"
    );

    // Verify the destroy function is called in Drop
    assert!(
        generated.lib_rs.contains("cudnnDestroy"),
        "Drop should call cudnnDestroy"
    );
}

#[test]
fn test_generates_constructor_not_fallback() {
    let mut type_aliases = HashMap::new();
    add_typedef_handle(&mut type_aliases, "cudnnHandle_t", "cudnnContext");

    let create_fn = create_function(
        "cudnnCreate",
        vec![create_param("handle", "cudnnHandle_t", 1, vec![true])],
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
        dependencies: vec![],
        libraries: vec![],
    };

    // Run the analysis
    let raii_patterns = detect_raii_patterns(&ffi_info);

    // Create minimal analysis result
    #[allow(deprecated)]
    let analysis = ffi_analysis::analyzer::AnalysisResult {
        raii_patterns,
        error_patterns: Default::default(),
        smart_errors: None,
        builder_typestates: None,
        function_contexts: HashMap::new(),
        enhanced_docs: None,
        parameter_analysis: None,
        changelog_analysis: None,
        changelog_entries: vec![],
    };

    // Generate code
    let generated = generator::generate_code(&ffi_info, &analysis, "test", None, false)
        .expect("Code generation should succeed");

    println!("Generated code:\n{}", generated.lib_rs);

    // Verify constructor is generated
    assert!(
        generated.lib_rs.contains("pub fn new("),
        "Should generate new() constructor"
    );

    // Should NOT contain fallback error pattern
    assert!(
        !generated.lib_rs.contains("Err(Error::Unknown)"),
        "Should not use fallback constructor that returns Unknown error"
    );

    assert!(
        !generated
            .lib_rs
            .contains("TODO: Implement proper constructor"),
        "Should not use TODO fallback constructor"
    );

    // Should call the create function
    assert!(
        generated.lib_rs.contains("cudnnCreate"),
        "Constructor should call cudnnCreate"
    );
}

#[test]
fn test_generates_raii_not_basic_wrapper() {
    let mut type_aliases = HashMap::new();
    add_typedef_handle(&mut type_aliases, "cudaStream_t", "CUstream_st");

    let create_fn = create_function(
        "cudaStreamCreate",
        vec![create_param("pStream", "cudaStream_t", 1, vec![true])],
        "cudaError_t",
    );

    let destroy_fn = create_function(
        "cudaStreamDestroy",
        vec![create_param("stream", "cudaStream_t", 0, vec![])],
        "cudaError_t",
    );

    let ffi_info = FfiInfo {
        functions: vec![create_fn, destroy_fn],
        types: vec![],
        enums: vec![],
        constants: vec![],
        type_aliases,
        opaque_types: vec![],
        dependencies: vec![],
        libraries: vec![],
    };

    // Run the analysis
    let raii_patterns = detect_raii_patterns(&ffi_info);

    // Create minimal analysis result
    #[allow(deprecated)]
    let analysis = ffi_analysis::analyzer::AnalysisResult {
        raii_patterns,
        error_patterns: Default::default(),
        smart_errors: None,
        builder_typestates: None,
        function_contexts: HashMap::new(),
        enhanced_docs: None,
        parameter_analysis: None,
        changelog_analysis: None,
        changelog_entries: vec![],
    };

    // Generate code
    let generated = generator::generate_code(&ffi_info, &analysis, "test", None, false)
        .expect("Code generation should succeed");

    println!("Generated code:\n{}", generated.lib_rs);

    // Should NOT contain the basic wrapper comment
    assert!(
        !generated
            .lib_rs
            .contains("Note: No automatic resource management - handle cleanup manually"),
        "Should not generate basic wrapper comment for RAII wrapper"
    );

    // Should contain Drop implementation (RAII wrapper)
    assert!(
        generated.lib_rs.contains("impl Drop for CudaStream"),
        "Should generate RAII wrapper with Drop for CudaStream"
    );
}
