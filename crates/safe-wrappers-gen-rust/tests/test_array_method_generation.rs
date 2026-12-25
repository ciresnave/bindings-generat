use c_header_analyzer::{FfiFunction, FfiParam, TypeSpec};
use safe_wrappers_gen_rust::generator::methods::generate_array_method;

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

#[test]
fn test_array_method_generation_const() {
    // cudaSignalExternalSemaphoresAsync(extSemArray: *const cudaExternalSemaphore_t, ...) -> cudaError_t
    // This should generate an array method that accepts a slice
    let func = FfiFunction {
        parsed_from: "cudaSignalExternalSemaphoresAsync(extSemArray: *const cudaExternalSemaphore_t, paramsArray: *const cudaExternalSemaphoreSignalParams, numExtSems: u32, stream: cudaStream_t)".to_string(),
        name: "cudaSignalExternalSemaphoresAsync".to_string(),
        params: vec![
            FfiParam {
                parsed_from: "extSemArray: *const cudaExternalSemaphore_t".to_string(),
                name: "extSemArray".to_string(),
                ty: "cudaExternalSemaphore_t".to_string(),
                pointer_depth: 1,
                pointer_mut: vec![false],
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
            }
        ],
        return_type: "cudaError_t".to_string(),
        return_spec: Some(make_typespec("cudaError_t", 0, vec![])),
        docs: None,
            source_file: None,
            source_library: Some("test".to_string()),
        };

    let result = generate_array_method(&func, "cudaExternalSemaphore_t", None, None);
    assert!(result.is_some(), "Should generate array method");

    let code = result.unwrap();
    // Verify the generated code contains slice parameter
    assert!(
        code.contains("&[CudaExternalSemaphore"),
        "Should accept slice parameter"
    );
    // Verify it uses .as_ptr() for conversion
    assert!(
        code.contains(".as_ptr()"),
        "Should convert slice to pointer"
    );
    // Verify it uses .len() for count
    assert!(code.contains(".len()"), "Should use slice length for count");
}

#[test]
fn test_array_method_mutable() {
    // Test with mutable array parameter
    let func = FfiFunction {
        parsed_from: "cudaModifyArray(array: *mut cudaArray_t, count: usize)".to_string(),
        name: "cudaModifyArray".to_string(),
        params: vec![
            FfiParam {
                parsed_from: "array: *mut cudaArray_t".to_string(),
                name: "array".to_string(),
                ty: "cudaArray_t".to_string(),
                pointer_depth: 1,
                pointer_mut: vec![true], // mutable
                ty_spec: make_typespec("cudaArray_t", 1, vec![true]),
            },
            FfiParam {
                parsed_from: "count: usize".to_string(),
                name: "count".to_string(),
                ty: "usize".to_string(),
                pointer_depth: 0,
                pointer_mut: vec![],
                ty_spec: make_typespec("usize", 0, vec![]),
            },
        ],
        return_type: "cudaError_t".to_string(),
        return_spec: Some(make_typespec("cudaError_t", 0, vec![])),
        docs: None,
            source_file: None,
            source_library: Some("test".to_string()),
        };

    let result = generate_array_method(&func, "cudaArray_t", None, None);
    assert!(result.is_some(), "Should generate mutable array method");

    let code = result.unwrap();
    // Verify the generated code contains mutable slice parameter
    assert!(
        code.contains("&mut ["),
        "Should accept mutable slice parameter"
    );
    // Verify it uses .as_mut_ptr() for mutable conversion
    assert!(
        code.contains(".as_mut_ptr()"),
        "Should convert slice to mutable pointer"
    );
}

#[test]
fn test_array_method_with_additional_params() {
    // Test with multiple parameters including non-count params
    let func = FfiFunction {
        parsed_from: "cudaProcessArray(array: *const cudaArray_t, flags: u32, count: usize, stream: cudaStream_t)".to_string(),
        name: "cudaProcessArray".to_string(),
        params: vec![
            FfiParam {
                parsed_from: "array: *const cudaArray_t".to_string(),
                name: "array".to_string(),
                ty: "cudaArray_t".to_string(),
                pointer_depth: 1,
                pointer_mut: vec![false],
                ty_spec: make_typespec("cudaArray_t", 1, vec![false]),
            },
            FfiParam {
                parsed_from: "flags: u32".to_string(),
                name: "flags".to_string(),
                ty: "u32".to_string(),
                pointer_depth: 0,
                pointer_mut: vec![],
                ty_spec: make_typespec("u32", 0, vec![]),
            },
            FfiParam {
                parsed_from: "count: usize".to_string(),
                name: "count".to_string(),
                ty: "usize".to_string(),
                pointer_depth: 0,
                pointer_mut: vec![],
                ty_spec: make_typespec("usize", 0, vec![]),
            },
            FfiParam {
                parsed_from: "stream: cudaStream_t".to_string(),
                name: "stream".to_string(),
                ty: "cudaStream_t".to_string(),
                pointer_depth: 0,
                pointer_mut: vec![],
                ty_spec: make_typespec("cudaStream_t", 0, vec![]),
            }
        ],
        return_type: "cudaError_t".to_string(),
        return_spec: Some(make_typespec("cudaError_t", 0, vec![])),
        docs: None,
            source_file: None,
            source_library: Some("test".to_string()),
        };

    let result = generate_array_method(&func, "cudaArray_t", None, None);
    assert!(
        result.is_some(),
        "Should generate array method with additional params"
    );

    let code = result.unwrap();
    // Should have both the slice param and the flags param
    assert!(
        code.contains("flags: u32"),
        "Should include non-count parameters"
    );
    // Should NOT have count param in signature (derived from slice length)
    assert!(
        !code.contains("count:"),
        "Should not include count parameter in signature"
    );
    // Should use .len() for count in FFI call
    assert!(
        code.contains(".len() as usize"),
        "Should derive count from slice length"
    );
}

#[test]
fn test_array_method_with_handle_instance_method() {
    // Test function that takes handle + array -> should generate instance method
    // cudaHandleProcessArray(handle: *const cudaHandle_t, array: *const cudaArray_t, count: usize) -> cudaError_t
    let func = FfiFunction {
        parsed_from: "cudaHandleProcessArray(handle: *const cudaHandle_t, array: *const cudaArray_t, count: usize)".to_string(),
        name: "cudaHandleProcessArray".to_string(),
        params: vec![
            FfiParam {
                parsed_from: "handle: *const cudaHandle_t".to_string(),
                name: "handle".to_string(),
                ty: "cudaHandle_t".to_string(),
                pointer_depth: 1,
                pointer_mut: vec![false],
                ty_spec: make_typespec("cudaHandle_t", 1, vec![false]),
            },
            FfiParam {
                parsed_from: "array: *const cudaArray_t".to_string(),
                name: "array".to_string(),
                ty: "cudaArray_t".to_string(),
                pointer_depth: 1,
                pointer_mut: vec![false],
                ty_spec: make_typespec("cudaArray_t", 1, vec![false]),
            },
            FfiParam {
                parsed_from: "count: usize".to_string(),
                name: "count".to_string(),
                ty: "usize".to_string(),
                pointer_depth: 0,
                pointer_mut: vec![],
                ty_spec: make_typespec("usize", 0, vec![]),
            }
        ],
        return_type: "cudaError_t".to_string(),
        return_spec: Some(make_typespec("cudaError_t", 0, vec![])),
        docs: None,
            source_file: None,
            source_library: Some("test".to_string()),
        };

    // When generating methods for cudaHandle_t, pass cudaHandle_t as the handle type
    let result = generate_array_method(&func, "cudaHandle_t", None, None);
    assert!(
        result.is_some(),
        "Should generate array method when handle comes before array"
    );

    let code = result.unwrap();
    println!("Generated code:\n{}", code);

    // Should be instance method with &self
    assert!(
        code.contains("&self"),
        "Should generate instance method with &self when handle parameter exists"
    );
    // Should accept slice parameter
    assert!(
        code.contains("&[CudaArray"),
        "Should accept slice parameter for array"
    );
    // Should NOT have handle in signature (it's self)
    assert!(
        !code.contains("handle:"),
        "Should not include handle parameter in signature (it's self)"
    );
    // Should use self.handle in FFI call
    assert!(
        code.contains("self.handle"),
        "Should use self.handle for FFI call"
    );
}

#[test]
fn test_array_method_mutable_handle_instance() {
    // Test function with mutable handle + array
    let func = FfiFunction {
        parsed_from: "cudaHandleModifyArray(handle: *mut cudaHandle_t, array: *mut cudaArray_t, count: usize)".to_string(),
        name: "cudaHandleModifyArray".to_string(),
        params: vec![
            FfiParam {
                parsed_from: "handle: *mut cudaHandle_t".to_string(),
                name: "handle".to_string(),
                ty: "cudaHandle_t".to_string(),
                pointer_depth: 1,
                pointer_mut: vec![true], // mutable handle
                ty_spec: make_typespec("cudaHandle_t", 1, vec![true]),
            },
            FfiParam {
                parsed_from: "array: *mut cudaArray_t".to_string(),
                name: "array".to_string(),
                ty: "cudaArray_t".to_string(),
                pointer_depth: 1,
                pointer_mut: vec![true], // mutable array
                ty_spec: make_typespec("cudaArray_t", 1, vec![true]),
            },
            FfiParam {
                parsed_from: "count: usize".to_string(),
                name: "count".to_string(),
                ty: "usize".to_string(),
                pointer_depth: 0,
                pointer_mut: vec![],
                ty_spec: make_typespec("usize", 0, vec![]),
            }
        ],
        return_type: "cudaError_t".to_string(),
        return_spec: Some(make_typespec("cudaError_t", 0, vec![])),
        docs: None,
            source_file: None,
            source_library: Some("test".to_string()),
        };

    // When generating methods for cudaHandle_t, pass cudaHandle_t as the handle type
    let result = generate_array_method(&func, "cudaHandle_t", None, None);
    assert!(result.is_some(), "Should generate array method");

    let code = result.unwrap();
    println!("Generated code:\n{}", code);

    // Should be instance method with &mut self (mutable handle)
    assert!(
        code.contains("&mut self"),
        "Should generate instance method with &mut self when handle is mutable"
    );
    // Should accept mutable slice
    assert!(
        code.contains("&mut [CudaArray"),
        "Should accept mutable slice for mutable array"
    );
}

fn param(name: &str, ty: &str, depth: usize, mutable: Vec<bool>) -> FfiParam {
    FfiParam {
        parsed_from: format!("{}: {}", name, ty),
        name: name.to_string(),
        ty: ty.to_string(),
        pointer_depth: depth,
        pointer_mut: mutable.clone(),
        ty_spec: make_typespec(ty, depth, mutable),
    }
}

fn func(name: &str, params: Vec<FfiParam>) -> FfiFunction {
    FfiFunction {
        parsed_from: name.to_string(),
        name: name.to_string(),
        params,
        return_type: "cudaError_t".to_string(),
        return_spec: Some(make_typespec("cudaError_t", 0, vec![])),
        docs: None,
        source_file: None,
        source_library: Some("test".to_string()),
    }
}

#[test]
fn test_constructor_output_without_count_is_skipped() {
    // createHandle(out: *mut Handle, flags: u32): a constructor, not an array method
    let f = func(
        "createHandle",
        vec![
            param("out", "Handle_t", 1, vec![true]),
            param("flags", "u32", 0, vec![]),
        ],
    );
    assert!(generate_array_method(&f, "Handle_t", None, None).is_none());
}

#[test]
fn test_constructor_output_followed_by_array_and_count_is_skipped() {
    // createHandle(out: *mut Handle, items: *const Item, count: usize): the output stays a constructor
    let f = func(
        "createHandle",
        vec![
            param("out", "Handle_t", 1, vec![true]),
            param("items", "Item", 1, vec![false]),
            param("count", "usize", 0, vec![]),
        ],
    );
    assert!(generate_array_method(&f, "Handle_t", None, None).is_none());
}

#[test]
fn test_array_count_with_signed_and_c_int_types() {
    for ty in ["i32", "u64", "c_int"] {
        let f = func(
            "cudaFill",
            vec![
                param("items", "Item", 1, vec![false]),
                param("n_items", ty, 0, vec![]),
            ],
        );
        assert!(
            generate_array_method(&f, "Handle_t", None, None).is_some(),
            "count of type {} should be recognised",
            ty
        );
    }
}

#[test]
fn test_numa_node_is_not_a_count() {
    let f = func(
        "cudaCreateOn",
        vec![
            param("items", "Item", 1, vec![false]),
            param("numa_node", "u32", 0, vec![]),
        ],
    );
    assert!(generate_array_method(&f, "Handle_t", None, None).is_none());
}
