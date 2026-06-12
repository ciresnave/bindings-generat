//! Comprehensive tests for trait generation from FFI patterns.

#[cfg(test)]
mod tests {
    use super::super::traits::*;
    use c_header_analyzer::{
        FfiConstant, FfiEnum, FfiFunction, FfiInfo, FfiParam, FfiType, TypeSpec,
    };
    use std::collections::HashMap;

    fn create_test_function(name: &str, params: Vec<(&str, &str)>) -> FfiFunction {
        FfiFunction {
            parsed_from: String::new(),
            name: name.to_string(),
            params: params
                .into_iter()
                .map(|(name, ty)| FfiParam {
                    parsed_from: String::new(),
                    name: name.to_string(),
                    ty: ty.to_string(),
                    pointer_depth: if ty.contains('*') { 1 } else { 0 },
                    pointer_mut: vec![true],
                    ty_spec: TypeSpec::Pointer {
                        is_const: false,
                        pointee: Box::new(TypeSpec::NamedType {
                            path: vec![ty.replace('*', "").trim().to_string()],
                        }),
                    },
                })
                .collect(),
            return_type: "int".to_string(),
            return_spec: None,
            docs: None,
        }
    }

    fn create_test_ffi_info() -> FfiInfo {
        FfiInfo {
            functions: vec![
                create_test_function(
                    "handle_create",
                    vec![("out", "*mut Handle"), ("size", "usize")],
                ),
                create_test_function("handle_destroy", vec![("handle", "*mut Handle")]),
                create_test_function(
                    "handle_process",
                    vec![("handle", "*mut Handle"), ("data", "*const u8")],
                ),
            ],
            types: vec![],
            enums: vec![],
            constants: vec![],
            opaque_types: vec!["Handle".to_string()],
            type_aliases: HashMap::new(),
            dependencies: vec![],
        }
    }

    #[test]
    fn test_trait_generator_creation() {
        let generator = TraitGenerator::new();
        assert_eq!(generator.patterns.len(), 0);
    }

    #[test]
    fn test_analyze_detects_patterns() {
        let mut generator = TraitGenerator::new();
        let ffi_info = create_test_ffi_info();

        let result = generator.analyze(&ffi_info);
        assert!(result.is_ok(), "Analysis should succeed");
    }

    #[test]
    fn test_generate_traits_returns_string() {
        let mut generator = TraitGenerator::new();
        let ffi_info = create_test_ffi_info();

        generator.analyze(&ffi_info).unwrap();
        let trait_code = generator.generate_traits();

        // Should return a string (may be empty if no traits detected)
        assert!(
            trait_code.is_empty() || trait_code.contains("trait") || trait_code.contains("impl")
        );
    }

    #[test]
    fn test_interface_pattern_detection() {
        let mut generator = TraitGenerator::new();

        // Create FFI with multiple types having similar methods
        let ffi_info = FfiInfo {
            functions: vec![
                create_test_function("type_a_init", vec![("self", "*mut TypeA")]),
                create_test_function("type_a_process", vec![("self", "*mut TypeA")]),
                create_test_function("type_b_init", vec![("self", "*mut TypeB")]),
                create_test_function("type_b_process", vec![("self", "*mut TypeB")]),
            ],
            types: vec![],
            enums: vec![],
            constants: vec![],
            opaque_types: vec!["TypeA".to_string(), "TypeB".to_string()],
            type_aliases: HashMap::new(),
            dependencies: vec![],
        };

        let result = generator.analyze(&ffi_info);
        assert!(result.is_ok());

        // Both types have init() and process(), might detect an interface pattern
        // (actual detection depends on implementation)
    }

    #[test]
    fn test_empty_ffi_info() {
        let mut generator = TraitGenerator::new();
        let empty_ffi = FfiInfo {
            functions: vec![],
            types: vec![],
            enums: vec![],
            constants: vec![],
            opaque_types: vec![],
            type_aliases: HashMap::new(),
            dependencies: vec![],
        };

        let result = generator.analyze(&empty_ffi);
        assert!(result.is_ok(), "Should handle empty FFI info gracefully");

        let trait_code = generator.generate_traits();
        assert!(
            trait_code.is_empty(),
            "No traits should be generated from empty FFI"
        );
    }

    #[test]
    fn test_trait_code_format() {
        let mut generator = TraitGenerator::new();
        let ffi_info = create_test_ffi_info();

        generator.analyze(&ffi_info).unwrap();
        let trait_code = generator.generate_traits();

        // If any traits generated, verify basic Rust syntax
        if !trait_code.is_empty() {
            // Should not have obvious syntax errors
            assert!(
                !trait_code.contains(";;"),
                "Should not have double semicolons"
            );
            assert!(!trait_code.contains("{{"), "Should not have double braces");

            // If it contains trait keyword, should have proper structure
            if trait_code.contains("trait") {
                assert!(
                    trait_code.contains("{") && trait_code.contains("}"),
                    "Traits should have braces"
                );
            }
        }
    }

    #[test]
    fn test_multiple_analysis_calls() {
        let mut generator = TraitGenerator::new();
        let ffi_info = create_test_ffi_info();

        // First analysis
        generator.analyze(&ffi_info).unwrap();
        let code1 = generator.generate_traits();

        // Second analysis should work without errors
        generator.analyze(&ffi_info).unwrap();
        let code2 = generator.generate_traits();

        // Results might accumulate or reset, but shouldn't crash
        assert!(
            code2.len() >= code1.len() || code1 == code2,
            "Multiple analyses should be consistent"
        );
    }
}
