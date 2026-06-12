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
    // Test basic array function
    let func = FfiFunction {
        parsed_from: "cudaModifyArray(array: *mut cudaArray_t, count: usize)".to_string(),
        name: "cudaModifyArray".to_string(),
        params: vec![
            FfiParam {
                parsed_from: "array: *mut cudaArray_t".to_string(),
                name: "array".to_string(),
                ty: "cudaArray_t".to_string(),
                pointer_depth: 1,
                pointer_mut: vec![true],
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

    println!("Testing basic array function:");
    println!("First param type: {}", func.params[0].ty);
    println!(
        "First param pointer_depth: {}",
        func.params[0].pointer_depth
    );
    println!("Second param name: {}", func.params[1].name);
    println!("Second param type: {}", func.params[1].ty);
    println!(
        "Second param name lowercase: {}",
        func.params[1].name.to_lowercase()
    );
    println!(
        "Contains 'count': {}",
        func.params[1].name.to_lowercase().contains("count")
    );

    let result = generate_array_method(&func, "cudaArray_t", None, None);
    match result {
        Some(code) => {
            println!("\n✓ Generated code:\n{}", code);
        }
        None => {
            println!("\n✗ Failed to generate - returned None");
        }
    }
}
