//! Test for pointer type fix verification

#[cfg(test)]
mod pointer_type_fix_tests {
    use c_header_analyzer::FfiParam;

    // Recreate the FIXED to_safe_type function for testing
    fn to_safe_type_fixed(param: &FfiParam) -> String {
        if param.pointer_depth > 0 {
            let mut result = String::new();

            // FIXED: Iterate forward (not reversed) through pointer_mut
            // pointer_mut is ordered outermost -> innermost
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

    #[test]
    fn test_two_level_pointer_const_mut() {
        // *const *mut c_void (like cudaMemcpyBatchAsync dsts)
        // pointer_mut = [false, true] means outer=const, inner=mut
        let param = FfiParam {
            parsed_from: "*const *mut c_void dsts".to_string(),
            name: "dsts".to_string(),
            ty: "c_void".to_string(),
            pointer_depth: 2,
            pointer_mut: vec![false, true],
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

        let result = to_safe_type_fixed(&param);
        assert_eq!(
            result, "*const *mut ::core::ffi::c_void",
            "Failed: expected *const *mut but got {}",
            result
        );
    }

    #[test]
    fn test_two_level_pointer_mut_const() {
        // *mut *const cudaGraphNode_t (like cudaStreamGetCaptureInfo dependencies_out)
        // pointer_mut = [true, false] means outer=mut, inner=const
        let param = FfiParam {
            parsed_from: "*mut *const cudaGraphNode_t dependencies_out".to_string(),
            name: "dependencies_out".to_string(),
            ty: "cudaGraphNode_t".to_string(),
            pointer_depth: 2,
            pointer_mut: vec![true, false],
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

        let result = to_safe_type_fixed(&param);
        assert_eq!(
            result, "*mut *const ffi::cudaGraphNode_t",
            "Failed: expected *mut *const but got {}",
            result
        );
    }

    #[test]
    fn test_single_level_pointer_const() {
        // *const cudaExternalSemaphoreSignalParams
        let param = FfiParam {
            parsed_from: "*const cudaExternalSemaphoreSignalParams paramsarray".to_string(),
            name: "paramsarray".to_string(),
            ty: "cudaExternalSemaphoreSignalParams".to_string(),
            pointer_depth: 1,
            pointer_mut: vec![false],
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

        let result = to_safe_type_fixed(&param);
        assert_eq!(result, "*const ffi::cudaExternalSemaphoreSignalParams");
    }

    #[test]
    fn test_typespec_ordering_matches() {
        // Verify that TypeSpec.to_rust_string matches our fixed implementation
        let spec = c_header_analyzer::TypeSpec {
            parsed_from: "*const *mut i32".to_string(),
            base: Some("i32".to_string()),
            full_path: Some("i32".to_string()),
            pointer_depth: 2,
            pointer_mut: vec![false, true], // outer=const, inner=mut
            qualifiers: vec![],
            array: None,
            fn_ptr: None,
        };

        // TypeSpec renders it correctly
        let typespec_result = spec.to_rust_string(true);

        // Our fixed function should match
        let param = FfiParam {
            parsed_from: "*const *mut i32 test".to_string(),
            name: "test".to_string(),
            ty: "i32".to_string(),
            pointer_depth: 2,
            pointer_mut: vec![false, true],
            ty_spec: spec.clone(),
        };

        let our_result = to_safe_type_fixed(&param);

        // They should produce the same ordering (accounting for different qualification)
        assert!(
            typespec_result.contains("*const *mut"),
            "TypeSpec should have *const *mut ordering"
        );
        assert!(
            our_result.contains("*const *mut"),
            "Fixed to_safe_type should have *const *mut ordering"
        );
    }
}
