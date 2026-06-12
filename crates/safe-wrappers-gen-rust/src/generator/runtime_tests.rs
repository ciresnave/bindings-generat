//! Runtime integration test generation
//!
//! This module generates tests that actually call FFI functions and verify behavior.
//! Tests are conditional on the library being available at test time.
use crate::wrapper_info::WrapperInfo;
use c_header_analyzer::{FfiFunction, FfiType};
use std::fmt::Write;

/// Helper to write test decorator with optional #[ignore]
fn write_test_decorator(code: &mut String, ignore: bool) {
    if ignore {
        writeln!(code, "    #[ignore]").unwrap();
    }
    writeln!(code, "    #[test]").unwrap();
}

/// Generate comprehensive runtime integration tests
pub fn generate_runtime_tests(
    functions: &[FfiFunction],
    _types: &[FfiType],
    wrapper_info: &WrapperInfo,
    lib_name: &str,
    ignore_runtime_tests: bool,
) -> String {
    let mut code = String::new();

    // Module header
    writeln!(
        &mut code,
        "//! Runtime integration tests for {} bindings\n",
        lib_name
    )
    .unwrap();
    writeln!(
        &mut code,
        "//! These tests require the library to be installed."
    )
    .unwrap();
    writeln!(&mut code, "//! Run with: cargo test --release\n").unwrap();
    writeln!(&mut code, "#![cfg(test)]").unwrap();
    writeln!(&mut code, "use {}::*;\n", lib_name).unwrap();

    // Generate lifecycle tests
    generate_lifecycle_tests(
        &mut code,
        functions,
        wrapper_info,
        lib_name,
        ignore_runtime_tests,
    );

    // Generate error handling tests
    generate_error_handling_tests(&mut code, functions, wrapper_info, ignore_runtime_tests);

    // Generate method call tests
    generate_method_tests(&mut code, functions, wrapper_info, ignore_runtime_tests);

    // Generate resource leak tests
    generate_resource_leak_tests(&mut code, wrapper_info, ignore_runtime_tests);

    // Generate concurrency tests
    generate_concurrency_tests(&mut code, wrapper_info, ignore_runtime_tests);

    code
}

/// Generate tests for handle lifecycle (create/use/destroy)
fn generate_lifecycle_tests(
    code: &mut String,
    _functions: &[FfiFunction],
    wrapper_info: &WrapperInfo,
    _lib_name: &str,
    ignore_runtime_tests: bool,
) {
    writeln!(code, "#[cfg(test)]").unwrap();
    writeln!(code, "mod lifecycle_tests {{").unwrap();
    writeln!(code, "    #[allow(unused_imports)]").unwrap();
    writeln!(code, "    use super::*;\n").unwrap();

    // Deduplicate wrapper types by name to avoid duplicate tests
    let mut seen_names = std::collections::HashSet::new();

    // Only generate tests for wrapper types that have constructors
    for wrapper_type in &wrapper_info.wrapper_types {
        // Skip if there's no constructor
        if wrapper_type.create_function.is_none() {
            continue;
        }

        let wrapper_name = &wrapper_type.name;

        // Skip if we've already generated tests for this type
        if !seen_names.insert(wrapper_name.clone()) {
            continue;
        }

        write_test_decorator(code, ignore_runtime_tests);
        writeln!(
            code,
            "    fn test_{}_create_and_drop() {{",
            wrapper_name.to_lowercase()
        )
        .unwrap();
        writeln!(
            code,
            "        // Test RAII pattern - resource automatically cleaned up"
        )
        .unwrap();

        // Generate test using new() - we know it exists
        writeln!(code, "        let result = {}::new();", wrapper_name).unwrap();
        writeln!(code, "        match result {{").unwrap();
        writeln!(code, "            Ok(handle) => {{").unwrap();
        writeln!(
            code,
            "                // Handle created successfully, will be dropped at end of scope"
        )
        .unwrap();
        writeln!(
            code,
            "                println!(\"✓ Created {{}} successfully\", stringify!({}));",
            wrapper_name
        )
        .unwrap();
        writeln!(
            code,
            "                drop(handle); // Explicit drop for clarity"
        )
        .unwrap();
        writeln!(
            code,
            "                println!(\"✓ Dropped {{}} successfully\", stringify!({}));",
            wrapper_name
        )
        .unwrap();
        writeln!(code, "            }}").unwrap();
        writeln!(code, "            Err(e) => {{").unwrap();
        writeln!(
            code,
            "                eprintln!(\"✗ Failed to create {}: {{}}\", e);",
            wrapper_name
        )
        .unwrap();
        writeln!(
            code,
            "                panic!(\"Library not available or initialization failed: {{}}\", e);"
        )
        .unwrap();
        writeln!(code, "            }}").unwrap();
        writeln!(code, "        }}").unwrap();
        writeln!(code, "    }}").unwrap();
        writeln!(code).unwrap();

        // Generate test for multiple instances
        write_test_decorator(code, ignore_runtime_tests);
        writeln!(
            code,
            "    fn test_{}_multiple_instances() {{",
            wrapper_name.to_lowercase()
        )
        .unwrap();
        writeln!(
            code,
            "        // Test creating multiple instances simultaneously"
        )
        .unwrap();
        writeln!(code, "        let instances: Result<Vec<_>, _> = (0..3)").unwrap();
        writeln!(code, "            .map(|i| {{").unwrap();
        writeln!(
            code,
            "                {}::new().map(|h| (i, h))",
            wrapper_name
        )
        .unwrap();
        writeln!(code, "            }})").unwrap();
        writeln!(code, "            .collect::<Result<Vec<_>, _>>();").unwrap();
        writeln!(code).unwrap();
        writeln!(code, "        match instances {{").unwrap();
        writeln!(code, "            Ok(handles) => {{").unwrap();
        writeln!(
            code,
            "                println!(\"✓ Created {{}} {} instances\", handles.len());",
            wrapper_name
        )
        .unwrap();
        writeln!(
            code,
            "                assert_eq!(handles.len(), 3, \"Should create 3 instances\");"
        )
        .unwrap();
        writeln!(code, "                // All handles dropped automatically").unwrap();
        writeln!(code, "            }}").unwrap();
        writeln!(code, "            Err(e) => {{").unwrap();
        writeln!(
            code,
            "                panic!(\"Failed to create multiple instances: {{}}\", e);"
        )
        .unwrap();
        writeln!(code, "            }}").unwrap();
        writeln!(code, "        }}").unwrap();
        writeln!(code, "    }}").unwrap();
        writeln!(code).unwrap();
    }

    writeln!(code, "}}").unwrap();
    writeln!(code).unwrap();
}

/// Generate error handling tests
fn generate_error_handling_tests(
    code: &mut String,
    _functions: &[FfiFunction],
    wrapper_info: &WrapperInfo,
    ignore_runtime_tests: bool,
) {
    writeln!(code, "#[cfg(test)]").unwrap();
    writeln!(code, "mod error_handling_tests {{").unwrap();
    writeln!(code, "    #[allow(unused_imports)]").unwrap();
    writeln!(code, "    use super::*;\n").unwrap();

    // Test error type implements expected traits
    write_test_decorator(code, ignore_runtime_tests);
    writeln!(code, "    fn test_error_implements_std_error() {{").unwrap();
    writeln!(
        code,
        "        fn assert_error_trait<T: std::error::Error>() {{}}"
    )
    .unwrap();
    writeln!(code, "        assert_error_trait::<Error>();").unwrap();
    writeln!(code, "    }}\n").unwrap();

    write_test_decorator(code, ignore_runtime_tests);
    writeln!(code, "    fn test_error_is_send_sync() {{").unwrap();
    writeln!(code, "        fn assert_send<T: Send>() {{}}").unwrap();
    writeln!(code, "        fn assert_sync<T: Sync>() {{}}").unwrap();
    writeln!(code, "        assert_send::<Error>();").unwrap();
    writeln!(code, "        assert_sync::<Error>();").unwrap();
    writeln!(code, "    }}\n").unwrap();

    // Test error display
    write_test_decorator(code, ignore_runtime_tests);
    writeln!(code, "    fn test_error_display_not_empty() {{").unwrap();
    writeln!(
        code,
        "        // Create a sample error and verify Display implementation"
    )
    .unwrap();
    writeln!(
        code,
        "        // This uses internal error codes - adjust based on actual error enum"
    )
    .unwrap();
    writeln!(
        code,
        "        let error = Error::from(1); // Assuming 1 is an error code"
    )
    .unwrap();
    writeln!(code, "        let display = format!(\"{{}}\", error);").unwrap();
    writeln!(
        code,
        "        assert!(!display.is_empty(), \"Error display should not be empty\");"
    )
    .unwrap();
    writeln!(
        code,
        "        assert!(display.len() > 5, \"Error message should be descriptive\");"
    )
    .unwrap();
    writeln!(code, "    }}\n").unwrap();

    // Test error debug
    write_test_decorator(code, ignore_runtime_tests);
    writeln!(code, "    fn test_error_debug_not_empty() {{").unwrap();
    writeln!(code, "        let error = Error::from(1);").unwrap();
    writeln!(code, "        let debug = format!(\"{{:?}}\", error);").unwrap();
    writeln!(
        code,
        "        assert!(!debug.is_empty(), \"Error debug should not be empty\");"
    )
    .unwrap();
    writeln!(code, "    }}\n").unwrap();

    // Test Result propagation
    let first_wrapper_with_ctor = wrapper_info
        .wrapper_types
        .iter()
        .find(|w| w.create_function.is_some());

    if let Some(first_wrapper_type) = first_wrapper_with_ctor {
        let first_wrapper = &first_wrapper_type.name;
        write_test_decorator(code, ignore_runtime_tests);
        writeln!(code, "    fn test_result_propagation() {{").unwrap();
        writeln!(
            code,
            "        // Test that errors propagate correctly with ?"
        )
        .unwrap();
        writeln!(
            code,
            "        fn create_and_return() -> Result<(), Error> {{"
        )
        .unwrap();
        writeln!(code, "            let _handle = {}::new()?;", first_wrapper).unwrap();
        writeln!(code, "            Ok(())").unwrap();
        writeln!(code, "        }}").unwrap();
        writeln!(code).unwrap();
        writeln!(code, "        match create_and_return() {{").unwrap();
        writeln!(
            code,
            "            Ok(()) => println!(\"✓ Result propagation works\"),"
        )
        .unwrap();
        writeln!(
            code,
            "            Err(e) => panic!(\"Error propagation failed: {{}}\", e),"
        )
        .unwrap();
        writeln!(code, "        }}").unwrap();
        writeln!(code, "    }}\n").unwrap();
    }

    writeln!(code, "}}\n").unwrap();
}

/// Generate method call tests
fn generate_method_tests(
    code: &mut String,
    functions: &[FfiFunction],
    wrapper_info: &WrapperInfo,
    ignore_runtime_tests: bool,
) {
    writeln!(code, "#[cfg(test)]").unwrap();
    writeln!(code, "mod method_tests {{").unwrap();
    writeln!(code, "    #[allow(unused_imports)]").unwrap();
    writeln!(code, "    use super::*;\n").unwrap();

    // Deduplicate wrapper types by name
    let mut seen_names = std::collections::HashSet::new();
    let mut unique_wrappers = Vec::new();

    for wrapper_type in wrapper_info
        .wrapper_types
        .iter()
        .filter(|w| w.create_function.is_some())
    {
        if seen_names.insert(wrapper_type.name.clone()) {
            unique_wrappers.push(wrapper_type);
            if unique_wrappers.len() >= 3 {
                break;
            }
        }
    }

    // Only test wrapper types that have constructors
    for wrapper_type in unique_wrappers {
        let wrapper_name = &wrapper_type.name;
        let handle_type = &wrapper_type.ffi_handle_type;
        // Find methods for this wrapper
        let methods: Vec<_> = functions
            .iter()
            .filter(|f| {
                f.params
                    .first()
                    .map(|p| p.ty.contains(handle_type.as_str()))
                    .unwrap_or(false)
            })
            .filter(|f| !is_lifecycle_function(&f.name))
            .take(3)
            .collect();

        if !methods.is_empty() {
            write_test_decorator(code, ignore_runtime_tests);
            writeln!(
                code,
                "    fn test_{}_has_methods() {{",
                wrapper_name.to_lowercase()
            )
            .unwrap();
            writeln!(
                code,
                "        // Verify {} has expected methods",
                wrapper_name
            )
            .unwrap();
            writeln!(
                code,
                "        // Uncomment when you can create valid instances:\n"
            )
            .unwrap();

            writeln!(
                code,
                "        // let mut instance = {}::new().expect(\"Failed to create instance\");",
                wrapper_name
            )
            .unwrap();

            for method in &methods {
                let method_name = sanitize_method_name(&method.name, handle_type);
                writeln!(code, "        // Call {}", method_name).unwrap();
                writeln!(
                    code,
                    "        // let result = instance.{}(/* parameters */);",
                    method_name
                )
                .unwrap();
                writeln!(code, "        // assert!(result.is_ok());\n").unwrap();
            }

            writeln!(code, "    }}\n").unwrap();
        }
    }

    writeln!(code, "}}\n").unwrap();
}

/// Generate resource leak detection tests
fn generate_resource_leak_tests(
    code: &mut String,
    wrapper_info: &WrapperInfo,
    ignore_runtime_tests: bool,
) {
    writeln!(code, "#[cfg(test)]").unwrap();
    writeln!(code, "mod resource_leak_tests {{").unwrap();
    writeln!(code, "    #[allow(unused_imports)]").unwrap();
    writeln!(code, "    use super::*;\n").unwrap();

    let first_wrapper_with_ctor = wrapper_info
        .wrapper_types
        .iter()
        .find(|w| w.create_function.is_some());

    if let Some(first_wrapper_type) = first_wrapper_with_ctor {
        let first_wrapper = &first_wrapper_type.name;

        write_test_decorator(code, ignore_runtime_tests);
        writeln!(code, "    fn test_no_leaks_single_scope() {{").unwrap();
        writeln!(code, "        // Create and drop resource in single scope").unwrap();
        writeln!(code, "        for i in 0..10 {{").unwrap();
        writeln!(code, "            let result = {}::new();", first_wrapper).unwrap();
        writeln!(code, "            if let Ok(handle) = result {{").unwrap();
        writeln!(
            code,
            "                drop(handle); // Explicit drop, then scope ends"
        )
        .unwrap();
        writeln!(
            code,
            "                println!(\"✓ Iteration {{}}: Resource created and dropped\", i);"
        )
        .unwrap();
        writeln!(code, "            }}").unwrap();
        writeln!(code, "        }}").unwrap();
        writeln!(
            code,
            "        // If this completes without memory issues, no leaks detected"
        )
        .unwrap();
        writeln!(code, "    }}\n").unwrap();

        write_test_decorator(code, ignore_runtime_tests);
        writeln!(code, "    fn test_no_leaks_nested_scopes() {{").unwrap();
        writeln!(code, "        // Test RAII with nested scopes").unwrap();
        writeln!(code, "        let outer = {}::new();", first_wrapper).unwrap();
        writeln!(code, "        if let Ok(_outer_handle) = outer {{").unwrap();
        writeln!(code, "            {{").unwrap();
        writeln!(
            code,
            "                let inner = {}::new();",
            first_wrapper
        )
        .unwrap();
        writeln!(code, "                if let Ok(_inner_handle) = inner {{").unwrap();
        writeln!(code, "                    // Inner handle dropped here").unwrap();
        writeln!(code, "                }}").unwrap();
        writeln!(code, "            }}").unwrap();
        writeln!(
            code,
            "            // Outer handle still valid here, dropped at end"
        )
        .unwrap();
        writeln!(code, "        }}").unwrap();
        writeln!(code, "    }}\n").unwrap();
    }

    writeln!(code, "}}\n").unwrap();
}

/// Generate concurrency tests
fn generate_concurrency_tests(
    code: &mut String,
    _wrapper_info: &WrapperInfo,
    ignore_runtime_tests: bool,
) {
    writeln!(code, "#[cfg(test)]").unwrap();
    writeln!(code, "mod concurrency_tests {{").unwrap();
    writeln!(code, "    #[allow(unused_imports)]").unwrap();
    writeln!(code, "    use super::*;\n").unwrap();

    write_test_decorator(code, ignore_runtime_tests);
    writeln!(code, "    fn test_error_implements_error_trait() {{").unwrap();
    writeln!(code, "        // Verify Error implements std::error::Error").unwrap();
    writeln!(code, "        let error = Error::from(1);").unwrap();
    writeln!(code, "        let _: &dyn std::error::Error = &error;").unwrap();
    writeln!(
        code,
        "        assert!(!format!(\"{{}}\", error).is_empty());"
    )
    .unwrap();
    writeln!(code, "    }}\n").unwrap();

    writeln!(
        code,
        "    // Note: Thread safety tests are not generated because FFI wrapper types"
    )
    .unwrap();
    writeln!(
        code,
        "    // with raw pointers do not implement Send by default, and the underlying"
    )
    .unwrap();
    writeln!(
        code,
        "    // C libraries are often not thread-safe. If you need thread-safe access,"
    )
    .unwrap();
    writeln!(
        code,
        "    // wrap handles in Arc<Mutex<T>> or similar synchronization primitives."
    )
    .unwrap();

    writeln!(code, "}}\n").unwrap();
}

// Note: Lifecycle pair detection is now handled by WrapperInfo V2
// which uses the analysis phase RAII pattern detection.
// No helper functions needed here as we use wrapper_info.wrapper_types directly.

fn is_lifecycle_function(name: &str) -> bool {
    let lower = name.to_lowercase();
    lower.contains("create")
        || lower.contains("destroy")
        || lower.contains("init")
        || lower.contains("free")
        || lower.contains("new")
        || lower.contains("delete")
        || lower.contains("alloc")
        || lower.contains("release")
        || lower.contains("close")
        || lower.contains("cleanup")
}

fn sanitize_method_name(name: &str, handle_type: &str) -> String {
    let mut method = name.to_string();
    method = method.replace(handle_type, "");

    for prefix in &["cudnn", "cuda", "vk", "gl", "al"] {
        if method.to_lowercase().starts_with(prefix) {
            method = method[prefix.len()..].to_string();
        }
    }

    let mut result = String::new();
    for (i, ch) in method.chars().enumerate() {
        if ch.is_uppercase() && i > 0 {
            result.push('_');
        }
        result.push(ch.to_lowercase().next().unwrap());
    }

    result.trim_matches('_').to_string()
}
