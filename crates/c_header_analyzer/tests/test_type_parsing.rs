/// Comprehensive tests for TypeSpec parsing that would catch common bugs
/// These tests verify that c_header_analyzer correctly extracts type information
/// from bindgen-generated FFI bindings

#[test]
fn test_simple_pointer_type() {
    let ffi_code = r#"
        extern "C" {
            pub fn get_string() -> *const ::std::os::raw::c_char;
        }
    "#;

    let ffi_info = c_header_analyzer::parse_ffi_bindings(ffi_code).expect("Failed to parse");

    assert_eq!(ffi_info.functions.len(), 1);
    let func = &ffi_info.functions[0];
    assert_eq!(func.name, "get_string");

    let spec = func.return_spec.as_ref().expect("Missing return_spec");
    assert_eq!(spec.pointer_depth, 1);
    assert_eq!(spec.pointer_mut, vec![false]);
    assert_eq!(spec.base.as_deref(), Some("c_char"));
    assert_eq!(spec.full_path.as_deref(), Some("std::os::raw::c_char"));
    assert_eq!(spec.to_rust_string(true), "*const std::os::raw::c_char");
}

#[test]
fn test_mutable_pointer_type() {
    let ffi_code = r#"
        extern "C" {
            pub fn get_buffer() -> *mut ::std::os::raw::c_void;
        }
    "#;

    let ffi_info = c_header_analyzer::parse_ffi_bindings(ffi_code).expect("Failed to parse");

    let func = &ffi_info.functions[0];
    let spec = func.return_spec.as_ref().expect("Missing return_spec");

    assert_eq!(spec.pointer_depth, 1);
    assert_eq!(spec.pointer_mut, vec![true]);
    assert_eq!(spec.to_rust_string(true), "*mut std::os::raw::c_void");
}

#[test]
fn test_double_pointer_const_mut() {
    let ffi_code = r#"
        extern "C" {
            pub fn get_array() -> *const *mut ::std::os::raw::c_int;
        }
    "#;

    let ffi_info = c_header_analyzer::parse_ffi_bindings(ffi_code).expect("Failed to parse");

    let func = &ffi_info.functions[0];
    let spec = func.return_spec.as_ref().expect("Missing return_spec");

    assert_eq!(spec.pointer_depth, 2);
    assert_eq!(spec.pointer_mut, vec![false, true]); // outer const, inner mut
    assert_eq!(spec.to_rust_string(true), "*const *mut std::os::raw::c_int");
}

#[test]
fn test_triple_pointer_mixed() {
    let ffi_code = r#"
        extern "C" {
            pub fn complex_ptr() -> *mut *const *mut ::std::os::raw::c_void;
        }
    "#;

    let ffi_info = c_header_analyzer::parse_ffi_bindings(ffi_code).expect("Failed to parse");

    let func = &ffi_info.functions[0];
    let spec = func.return_spec.as_ref().expect("Missing return_spec");

    assert_eq!(spec.pointer_depth, 3);
    assert_eq!(spec.pointer_mut, vec![true, false, true]); // *mut *const *mut
    assert_eq!(
        spec.to_rust_string(true),
        "*mut *const *mut std::os::raw::c_void"
    );
}

#[test]
fn test_struct_pointer() {
    let ffi_code = r#"
        #[repr(C)]
        pub struct MyStruct {
            pub x: i32,
        }
        
        extern "C" {
            pub fn get_struct() -> *const MyStruct;
        }
    "#;

    let ffi_info = c_header_analyzer::parse_ffi_bindings(ffi_code).expect("Failed to parse");

    let func = &ffi_info.functions[0];
    let spec = func.return_spec.as_ref().expect("Missing return_spec");

    assert_eq!(spec.pointer_depth, 1);
    assert_eq!(spec.base.as_deref(), Some("MyStruct"));
    assert_eq!(spec.to_rust_string(true), "*const MyStruct");
}

#[test]
fn test_primitive_types() {
    let test_cases = vec![
        ("usize", "usize"),
        ("isize", "isize"),
        ("u32", "u32"),
        ("i64", "i64"),
        ("f32", "f32"),
        ("f64", "f64"),
    ];

    for (typ, expected) in test_cases {
        let ffi_code = format!(
            r#"
            extern "C" {{
                pub fn test_func() -> {};
            }}
        "#,
            typ
        );

        let ffi_info = c_header_analyzer::parse_ffi_bindings(&ffi_code).expect("Failed to parse");

        let func = &ffi_info.functions[0];
        let spec = func.return_spec.as_ref().expect("Missing return_spec");

        assert_eq!(
            spec.pointer_depth, 0,
            "Primitive {} shouldn't have pointers",
            typ
        );
        assert_eq!(spec.to_rust_string(true), expected, "Failed for {}", typ);
    }
}

#[test]
fn test_c_ffi_types() {
    let test_cases = vec![
        ("::std::os::raw::c_char", "std::os::raw::c_char"),
        ("::std::os::raw::c_int", "std::os::raw::c_int"),
        ("::std::os::raw::c_uint", "std::os::raw::c_uint"),
        ("::std::os::raw::c_long", "std::os::raw::c_long"),
        ("::std::os::raw::c_ulong", "std::os::raw::c_ulong"),
        ("::std::os::raw::c_longlong", "std::os::raw::c_longlong"),
        ("::std::os::raw::c_ulonglong", "std::os::raw::c_ulonglong"),
        ("::std::os::raw::c_void", "std::os::raw::c_void"),
    ];

    for (typ, expected) in test_cases {
        let ffi_code = format!(
            r#"
            extern "C" {{
                pub fn test_func() -> {};
            }}
        "#,
            typ
        );

        let ffi_info = c_header_analyzer::parse_ffi_bindings(&ffi_code).expect("Failed to parse");

        let func = &ffi_info.functions[0];
        let spec = func.return_spec.as_ref().expect("Missing return_spec");

        assert_eq!(spec.to_rust_string(true), expected, "Failed for {}", typ);
    }
}

#[test]
fn test_function_parameters() {
    let ffi_code = r#"
        extern "C" {
            pub fn process(
                a: *const ::std::os::raw::c_char,
                b: *mut ::std::os::raw::c_void,
                c: usize,
                d: *mut *const i32
            ) -> i32;
        }
    "#;

    let ffi_info = c_header_analyzer::parse_ffi_bindings(ffi_code).expect("Failed to parse");

    let func = &ffi_info.functions[0];
    assert_eq!(func.params.len(), 4);

    // Parameter a: *const c_char
    let spec_a = &func.params[0].ty_spec;
    assert_eq!(spec_a.to_rust_string(true), "*const std::os::raw::c_char");

    // Parameter b: *mut c_void
    let spec_b = &func.params[1].ty_spec;
    assert_eq!(spec_b.to_rust_string(true), "*mut std::os::raw::c_void");

    // Parameter c: usize
    let spec_c = &func.params[2].ty_spec;
    assert_eq!(spec_c.to_rust_string(true), "usize");

    // Parameter d: *mut *const i32
    let spec_d = &func.params[3].ty_spec;
    assert_eq!(spec_d.to_rust_string(true), "*mut *const i32");
}

#[test]
fn test_void_return() {
    let ffi_code = r#"
        extern "C" {
            pub fn do_nothing();
        }
    "#;

    let ffi_info = c_header_analyzer::parse_ffi_bindings(ffi_code).expect("Failed to parse");

    let func = &ffi_info.functions[0];
    // Void return should either have no spec or empty type
    if let Some(spec) = &func.return_spec {
        assert_eq!(spec.pointer_depth, 0);
    }
}

#[test]
fn test_type_qualifiers_preserved() {
    let ffi_code = r#"
        extern "C" {
            pub fn qualified() -> *const ::std::os::raw::c_char;
        }
    "#;

    let ffi_info = c_header_analyzer::parse_ffi_bindings(ffi_code).expect("Failed to parse");

    let func = &ffi_info.functions[0];
    let spec = func.return_spec.as_ref().expect("Missing return_spec");

    // Verify full path is preserved
    assert!(spec.full_path.is_some(), "full_path should be present");
    assert_eq!(spec.full_path.as_deref().unwrap(), "std::os::raw::c_char");

    // Verify both short and full forms work
    let short_form = spec.to_rust_string(false);
    let full_form = spec.to_rust_string(true);

    assert!(short_form.contains("c_char"));
    assert!(full_form.contains("std::os::raw::c_char"));
}

#[test]
fn test_opaque_struct_pointer() {
    let ffi_code = r#"
        #[repr(C)]
        pub struct OpaqueStruct {
            _unused: [u8; 0],
        }
        
        extern "C" {
            pub fn get_opaque() -> *mut OpaqueStruct;
        }
    "#;

    let ffi_info = c_header_analyzer::parse_ffi_bindings(ffi_code).expect("Failed to parse");

    let func = &ffi_info.functions[0];
    let spec = func.return_spec.as_ref().expect("Missing return_spec");

    assert_eq!(spec.pointer_depth, 1);
    assert_eq!(spec.pointer_mut, vec![true]);
    assert_eq!(spec.to_rust_string(true), "*mut OpaqueStruct");
}

#[test]
fn test_pointer_to_pointer_to_struct() {
    let ffi_code = r#"
        #[repr(C)]
        pub struct Node {
            pub next: *mut Node,
        }
        
        extern "C" {
            pub fn get_list() -> *const *mut Node;
        }
    "#;

    let ffi_info = c_header_analyzer::parse_ffi_bindings(ffi_code).expect("Failed to parse");

    let func = &ffi_info.functions[0];
    let spec = func.return_spec.as_ref().expect("Missing return_spec");

    assert_eq!(spec.pointer_depth, 2);
    assert_eq!(spec.pointer_mut, vec![false, true]);
    assert_eq!(spec.to_rust_string(true), "*const *mut Node");
}
