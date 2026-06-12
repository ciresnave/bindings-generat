use std::fs;

#[test]
fn test_cudnn_parsing() {
    let content = fs::read_to_string(r"C:\Users\cires\OneDrive\Documents\projects\cudnn-sys-test\src\ffi_bindings.rs")
        .expect("Failed to read file");
    
    let ffi_info = c_header_analyzer::parse_ffi_bindings(&content).expect("Failed to parse");
    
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
            return;
        }
    }
    panic!("cudaGetErrorName not found!");
}
