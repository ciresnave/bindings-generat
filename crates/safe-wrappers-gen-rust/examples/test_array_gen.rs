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

fn main() {
    let func = FfiFunction {
        parsed_from: "cudaProcessArray(array: *const cudaArray_t, flags: u32, count: usize, stream: cudaStream_t)".to_string(),
        name: "cudaProcessArray".to_string(),
        source_file: None,
        source_library: Some("cuda".to_string()),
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
    };

    match generate_array_method(&func, "cudaArray_t", None, None) {
        Some(code) => {
            println!("Generated code:");
            println!("{}", code);
        }
        None => {
            println!("No code generated");
        }
    }
}
