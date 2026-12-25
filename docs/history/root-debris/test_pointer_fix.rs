//! Test to verify pointer type fix in to_safe_type function

use c_header_analyzer::FfiParam;

// Simulate the fixed to_safe_type function
fn to_safe_type_fixed(param: &FfiParam) -> String {
    if param.pointer_depth > 0 {
        let mut result = String::new();

        // FIXED: Iterate forward, not reversed
        for i in 0..param.pointer_depth {
            let is_mut = param.pointer_mut.get(i).copied().unwrap_or(false);
            result.push_str(if is_mut { "*mut " } else { "*const " });
        }

        let base_type = &param.ty;
        let qualified_base = if base_type.starts_with("c_") {
            format!("::core::ffi::{}", base_type)
        } else {
            format!("ffi::{}", base_type)
        };

        result.push_str(&qualified_base);
        return result;
    }

    format!("ffi::{}", param.ty)
}

fn main() {
    // Test case 1: *const *mut c_void (like cudaMemcpyBatchAsync dsts param)
    // pointer_mut = [false, true] (outermost=const, innermost=mut)
    let param1 = FfiParam {
        name: "dsts".to_string(),
        ty: "c_void".to_string(),
        docs: None,
        pointer_depth: 2,
        pointer_mut: vec![false, true], // outer=const, inner=mut
        is_array: false,
        array_size: None,
        ty_spec: c_header_analyzer::TypeSpec {
            parsed_from: "*const *mut c_void".to_string(),
            base: Some("c_void".to_string()),
            full_path: Some("::core::ffi::c_void".to_string()),
            pointer_depth: 2,
            pointer_mut: vec![false, true],
            qualifiers: vec![],
            array: None,
            fn_ptr: None,
        },
    };

    let result1 = to_safe_type_fixed(&param1);
    println!("Test 1: cudaMemcpyBatchAsync dsts");
    println!("  Expected: *const *mut ::core::ffi::c_void");
    println!("  Got:      {}", result1);
    println!("  PASS: {}", result1 == "*const *mut ::core::ffi::c_void");
    println!();

    // Test case 2: *mut *const cudaGraphNode_t (like cudaStreamGetCaptureInfo dependencies_out)
    // pointer_mut = [true, false] (outermost=mut, innermost=const)
    let param2 = FfiParam {
        name: "dependencies_out".to_string(),
        ty: "cudaGraphNode_t".to_string(),
        docs: None,
        pointer_depth: 2,
        pointer_mut: vec![true, false], // outer=mut, inner=const
        is_array: false,
        array_size: None,
        ty_spec: c_header_analyzer::TypeSpec {
            parsed_from: "*mut *const cudaGraphNode_t".to_string(),
            base: Some("cudaGraphNode_t".to_string()),
            full_path: None,
            pointer_depth: 2,
            pointer_mut: vec![true, false],
            qualifiers: vec![],
            array: None,
            fn_ptr: None,
        },
    };

    let result2 = to_safe_type_fixed(&param2);
    println!("Test 2: cudaStreamGetCaptureInfo dependencies_out");
    println!("  Expected: *mut *const ffi::cudaGraphNode_t");
    println!("  Got:      {}", result2);
    println!("  PASS: {}", result2 == "*mut *const ffi::cudaGraphNode_t");
    println!();

    // Test case 3: *const cudaExternalSemaphoreSignalParams (single level)
    let param3 = FfiParam {
        name: "paramsarray".to_string(),
        ty: "cudaExternalSemaphoreSignalParams".to_string(),
        docs: None,
        pointer_depth: 1,
        pointer_mut: vec![false], // const
        is_array: false,
        array_size: None,
        ty_spec: c_header_analyzer::TypeSpec {
            parsed_from: "*const cudaExternalSemaphoreSignalParams".to_string(),
            base: Some("cudaExternalSemaphoreSignalParams".to_string()),
            full_path: None,
            pointer_depth: 1,
            pointer_mut: vec![false],
            qualifiers: vec![],
            array: None,
            fn_ptr: None,
        },
    };

    let result3 = to_safe_type_fixed(&param3);
    println!("Test 3: cudaSignalExternalSemaphoresAsync paramsarray");
    println!("  Expected: *const ffi::cudaExternalSemaphoreSignalParams");
    println!("  Got:      {}", result3);
    println!(
        "  PASS: {}",
        result3 == "*const ffi::cudaExternalSemaphoreSignalParams"
    );
}
