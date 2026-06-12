//! Test helper functions for creating FFI structures with new API
//!
//! These helpers provide convenient defaults for test code, reducing boilerplate
//! when creating FfiFunction, FfiParam, and other structures.

use c_header_analyzer::{
    FfiConstant, FfiEnum, FfiEnumVariant, FfiFunction, FfiParam, FfiType, TypeSpec,
};

/// Create a simple TypeSpec for testing (primitive type, no pointers)
pub fn make_simple_typespec(ty: &str) -> TypeSpec {
    TypeSpec {
        parsed_from: ty.to_string(),
        base: Some(ty.to_string()),
        full_path: None,
        pointer_depth: 0,
        pointer_mut: vec![],
        qualifiers: vec![],
        array: None,
        fn_ptr: None,
    }
}

/// Create a pointer TypeSpec for testing
pub fn make_ptr_typespec(ty: &str, is_mut: bool) -> TypeSpec {
    TypeSpec {
        parsed_from: format!("*{} {}", if is_mut { "mut" } else { "const" }, ty),
        base: Some(ty.to_string()),
        full_path: None,
        pointer_depth: 1,
        pointer_mut: vec![is_mut],
        qualifiers: vec![],
        array: None,
        fn_ptr: None,
    }
}

/// Create a test FfiFunction with sensible defaults
pub fn make_test_function(name: &str, params: Vec<FfiParam>, return_type: &str) -> FfiFunction {
    FfiFunction {
        name: name.to_string(),
        params,
        return_type: return_type.to_string(),
        return_spec: None, // Most tests don't need TypeSpec
        parsed_from: "test".to_string(),
        docs: None,
        source_library: None,
        source_file: None,
    }
}

/// Create a test FfiParam with pointer/mutability info
pub fn make_test_param(name: &str, ty: &str, is_pointer: bool, is_mut: bool) -> FfiParam {
    let type_string = if is_pointer {
        format!("*{} {}", if is_mut { "mut" } else { "const" }, ty)
    } else {
        ty.to_string()
    };

    FfiParam {
        parsed_from: String::new(),
        name: name.to_string(),
        ty: type_string,
        ty_spec: if is_pointer {
            make_ptr_typespec(ty, is_mut)
        } else {
            make_simple_typespec(ty)
        },
        pointer_depth: if is_pointer { 1 } else { 0 },
        pointer_mut: if is_mut { vec![true] } else { vec![] },
    }
}

/// Create a simple non-pointer test param
pub fn make_simple_param(name: &str, ty: &str) -> FfiParam {
    make_test_param(name, ty, false, false)
}

/// Create a pointer test param (const pointer by default)
pub fn make_ptr_param(name: &str, ty: &str) -> FfiParam {
    make_test_param(name, ty, true, false)
}

/// Create a mutable pointer test param
pub fn make_mut_ptr_param(name: &str, ty: &str) -> FfiParam {
    make_test_param(name, ty, true, true)
}

/// Create a test FfiType
pub fn make_test_type(name: &str) -> FfiType {
    FfiType {
        name: name.to_string(),
        fields: vec![],
        is_opaque: false,
        parsed_from: "test".to_string(),
        docs: None,
        source_library: None,
        source_file: None,
    }
}

/// Create a test FfiEnum
pub fn make_test_enum(name: &str, variants: Vec<(&str, i64)>) -> FfiEnum {
    FfiEnum {
        name: name.to_string(),
        variants: variants
            .into_iter()
            .map(|(n, v)| FfiEnumVariant {
                name: n.to_string(),
                value: Some(v),
                parsed_from: "test".to_string(),
                docs: None,
            })
            .collect(),
        parsed_from: "test".to_string(),
        docs: None,
    }
}

/// Create a test FfiConstant
pub fn make_test_constant(name: &str, value: &str, ty: &str) -> FfiConstant {
    FfiConstant {
        name: name.to_string(),
        value: value.to_string(),
        ty: ty.to_string(),
        ty_spec: make_simple_typespec(ty),
        parsed_from: "test".to_string(),
    }
}
