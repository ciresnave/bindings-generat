/// Bindgen-style output for the one function this test inspects. Inline so the test does not depend on a
/// file outside the repository (it used to read a path on a previous machine).
const FFI_BINDINGS: &str = r#"
pub type cudaError_t = ::std::os::raw::c_uint;
unsafe extern "C" {
    pub fn cudaGetErrorName(error: cudaError_t) -> *const ::std::os::raw::c_char;
}
"#;

#[test]
fn test_cudnn_parsing() {
    let content = FFI_BINDINGS;

    let ffi_info = c_header_analyzer::parse_ffi_bindings(content).expect("Failed to parse");
    
    // Find cudaGetErrorName function
    for func in &ffi_info.functions {
        if func.name == "cudaGetErrorName" {
            println!("Function: {}", func.name);
            println!("  return_type: {}", func.return_type);
            if let Some(ref spec) = func.return_spec {
                println!("  return_spec:");
                println!("    base: {:?}", spec.base);
                println!("    full_path: {:?}", spec.full_path);
                println!("    pointer_depth: {}", spec.pointer_depth);
                println!("    pointer_mut: {:?}", spec.pointer_mut);
                println!("    to_rust_string(true): {}", spec.to_rust_string(true));
                println!("    to_rust_string(false): {}", spec.to_rust_string(false));
                println!("    parsed_from: {}", spec.parsed_from);
            } else {
                println!("  return_spec: None");
            }
            assert!(func.return_spec.is_some());
            let spec = func.return_spec.as_ref().unwrap();
            println!("\nExpected: *const std::os::raw::c_char");
            println!("Actual:   {}", spec.to_rust_string(true));
            assert_eq!(spec.pointer_depth, 1, "const char* is one level of pointer");
            assert_eq!(spec.pointer_mut, vec![false], "const char* is not mutable");
            assert!(spec.to_rust_string(true).contains("c_char"));
            return;
        }
    }
    panic!("cudaGetErrorName not found!");
}
