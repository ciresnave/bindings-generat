use c_header_analyzer::{FfiFunction, FfiParam, TypeSpec};
use safe_wrappers_gen_rust::generator::methods::generate_safe_method;

fn make_typespec(base: &str, pointer_depth: usize, pointer_mut: Vec<bool>) -> TypeSpec {
    TypeSpec {
        parsed_from: base.to_string(),
        base: Some(base.to_string()),
        full_path: None,
        pointer_depth,
        pointer_mut,
        qualifiers: vec![],
        array: None,
        fn_ptr: None,
    }
}

/// Test that we correctly distinguish between methods, constructors, and array functions
/// for handle types that are typedef'd pointers.
///
/// In CUDA, handle types like cudaExternalSemaphore_t are typedef'd pointers:
/// typedef struct CUexternalSemaphore_st* cudaExternalSemaphore_t;
///
/// This means:
/// - Method: takes handle by value -> FFI signature has pointer_depth == 0
///   Example: cudaDestroyExternalSemaphore(extSem: cudaExternalSemaphore_t)
///
/// - Constructor: takes *mut handle -> FFI signature has pointer_depth == 1, outer mut
///   Example: cudaImportExternalSemaphore(extSem_out: *mut cudaExternalSemaphore_t, ...)
///
/// - Array function: takes *const handle -> FFI signature has pointer_depth == 1, outer const  
///   Example: cudaSignalExternalSemaphoresAsync(extSemArray: *const cudaExternalSemaphore_t, ...)

#[test]
fn test_method_detection_handle_by_value() {
    // cudaDestroyExternalSemaphore(extSem: cudaExternalSemaphore_t) -> cudaError_t
    // This should be detected as a METHOD
    let func = FfiFunction {
        parsed_from: "cudaDestroyExternalSemaphore(extSem: cudaExternalSemaphore_t)".to_string(),
        name: "cudaDestroyExternalSemaphore".to_string(),
        params: vec![FfiParam {
            parsed_from: "extSem: cudaExternalSemaphore_t".to_string(),
            name: "extSem".to_string(),
            ty: "cudaExternalSemaphore_t".to_string(),
            pointer_depth: 0, // No pointer in FFI signature - handle by value
            pointer_mut: vec![],
            ty_spec: make_typespec("cudaExternalSemaphore_t", 0, vec![]),
        }],
        return_type: "cudaError_t".to_string(),
        return_spec: Some(make_typespec("cudaError_t", 0, vec![])),
        docs: None,
            source_file: None,
            source_library: Some("test".to_string()),
        };

    let result = generate_safe_method(&func, Some("cudaExternalSemaphore_t"), None, None);
    assert!(
        result.is_some(),
        "Should generate a method for handle by value"
    );
}

#[test]
fn test_constructor_detection_mut_pointer() {
    // cudaImportExternalSemaphore(extSem_out: *mut cudaExternalSemaphore_t, ...) -> cudaError_t
    // This should be detected as a CONSTRUCTOR (output param) and skipped
    let func = FfiFunction {
        parsed_from: "cudaImportExternalSemaphore(extSem_out: *mut cudaExternalSemaphore_t, ...)"
            .to_string(),
        name: "cudaImportExternalSemaphore".to_string(),
        params: vec![
            FfiParam {
                parsed_from: "extSem_out: *mut cudaExternalSemaphore_t".to_string(),
                name: "extSem_out".to_string(),
                ty: "cudaExternalSemaphore_t".to_string(),
                pointer_depth: 1,        // *mut in FFI signature
                pointer_mut: vec![true], // mutable pointer
                ty_spec: make_typespec("cudaExternalSemaphore_t", 1, vec![true]),
            },
            FfiParam {
                parsed_from: "semHandleDesc: *const cudaExternalSemaphoreHandleDesc".to_string(),
                name: "semHandleDesc".to_string(),
                ty: "cudaExternalSemaphoreHandleDesc".to_string(),
                pointer_depth: 1,
                pointer_mut: vec![false],
                ty_spec: make_typespec("cudaExternalSemaphoreHandleDesc", 1, vec![false]),
            },
        ],
        return_type: "cudaError_t".to_string(),
        return_spec: Some(make_typespec("cudaError_t", 0, vec![])),
        docs: None,
            source_file: None,
            source_library: Some("test".to_string()),
        };

    let result = generate_safe_method(&func, Some("cudaExternalSemaphore_t"), None, None);
    assert!(
        result.is_none(),
        "Should skip constructor (output param) - not a method"
    );
}

#[test]
fn test_array_function_const_pointer() {
    // cudaSignalExternalSemaphoresAsync(extSemArray: *const cudaExternalSemaphore_t, ...) -> cudaError_t
    // This should NOT be detected as a method - it's an array/free function
    let func = FfiFunction {
        parsed_from:
            "cudaSignalExternalSemaphoresAsync(extSemArray: *const cudaExternalSemaphore_t, ...)"
                .to_string(),
        name: "cudaSignalExternalSemaphoresAsync".to_string(),
        params: vec![
            FfiParam {
                parsed_from: "extSemArray: *const cudaExternalSemaphore_t".to_string(),
                name: "extSemArray".to_string(),
                ty: "cudaExternalSemaphore_t".to_string(),
                pointer_depth: 1,         // *const in FFI signature
                pointer_mut: vec![false], // const pointer
                ty_spec: make_typespec("cudaExternalSemaphore_t", 1, vec![false]),
            },
            FfiParam {
                parsed_from: "paramsArray: *const cudaExternalSemaphoreSignalParams".to_string(),
                name: "paramsArray".to_string(),
                ty: "cudaExternalSemaphoreSignalParams".to_string(),
                pointer_depth: 1,
                pointer_mut: vec![false],
                ty_spec: make_typespec("cudaExternalSemaphoreSignalParams", 1, vec![false]),
            },
            FfiParam {
                parsed_from: "numExtSems: u32".to_string(),
                name: "numExtSems".to_string(),
                ty: "u32".to_string(),
                pointer_depth: 0,
                pointer_mut: vec![],
                ty_spec: make_typespec("u32", 0, vec![]),
            },
            FfiParam {
                parsed_from: "stream: cudaStream_t".to_string(),
                name: "stream".to_string(),
                ty: "cudaStream_t".to_string(),
                pointer_depth: 0,
                pointer_mut: vec![],
                ty_spec: make_typespec("cudaStream_t", 0, vec![]),
            },
        ],
        return_type: "cudaError_t".to_string(),
        return_spec: Some(make_typespec("cudaError_t", 0, vec![])),
        docs: None,
            source_file: None,
            source_library: Some("test".to_string()),
        };

    let result = generate_safe_method(&func, Some("cudaExternalSemaphore_t"), None, None);
    assert!(
        result.is_none(),
        "Should NOT generate method for array parameter - should be free function"
    );
}
