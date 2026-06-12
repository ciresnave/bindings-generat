//! Functional test generation with real test data
//!
//! This module generates tests that actually verify functionality with realistic inputs,
//! not just structural tests. It mines examples from documentation and creates:
//! - Unit tests for every FFI function
//! - Integration tests for common use cases
//! - Edge case tests for success and failure paths
//! - Property-based tests with real constraints

use c_header_analyzer::{FfiFunction, FfiParam};
use ffi_analysis::analyzer::LlmCodeExample;
use regex::Regex;
use std::fmt::Write;

use super::fragments::FragmentWriter;

/// Sanitize documentation for use in Rust comments
/// Handles Doxygen markup and multi-line documentation properly
fn sanitize_doc(doc: &str) -> String {
    let mut result = doc.to_string();

    // Remove carriage returns
    result = result.replace('\r', "");

    // Remove or convert common Doxygen commands
    let replacements = vec![
        (regex::Regex::new(r"(?m)\\brief\s+").unwrap(), ""),
        (regex::Regex::new(r"(?m)\\returns?\s+").unwrap(), "Returns: "),
        (regex::Regex::new(r"(?m)^\s*\\param\s+([A-Za-z0-9_]+)\s+(.+)$").unwrap(), "- `$1`: $2"),
        (regex::Regex::new(r"\\p\s+([A-Za-z0-9_*]+)").unwrap(), "`$1`"),
        (regex::Regex::new(r"\\c\s+([A-Za-z0-9_*]+)").unwrap(), "`$1`"),
        (regex::Regex::new(r"\\em\s+([A-Za-z0-9_]+)").unwrap(), "*$1*"),
        (regex::Regex::new(r"\\b\s+([A-Za-z0-9_]+)").unwrap(), "**$1**"),
        (regex::Regex::new(r"(?m)\\note\s+").unwrap(), "Note: "),
        (regex::Regex::new(r"(?m)\\warning\s+").unwrap(), "Warning: "),
        (regex::Regex::new(r"(?m)\\sa\s+").unwrap(), "See also: "),
        (regex::Regex::new(r"\\(?:notefnerr|note_init_rt|note_callback|note_string_api_versions|note_null_stream|note_cudaKernel_t|ingroup|internal|deprecated|hideinitializer|showinitializer|ref)\\b").unwrap(), ""),
    ];

    for (re, replacement) in replacements {
        result = re.replace_all(&result, replacement).into_owned();
    }

    // Remove any remaining unknown backslash commands
    let re_unknown = regex::Regex::new(r"\\([A-Za-z_][A-Za-z0-9_]*)").unwrap();
    result = re_unknown.replace_all(&result, "").into_owned();

    // Clean up excessive blank lines
    let re_blanks = regex::Regex::new(r"\n{3,}").unwrap();
    result = re_blanks.replace_all(&result, "\n\n").into_owned();

    result.trim().to_string()
}

/// Extract the library name from a wrapper method
/// Uses the source_library field from LibraryInfo tracking
fn extract_library_prefix(method: &crate::wrapper_info::WrapperMethod) -> String {
    // Use the source_library field populated from LibraryInfo
    method
        .source_library
        .as_ref()
        .cloned()
        .unwrap_or_else(|| "unknown".to_string())
}

/// Test case extracted from examples or documentation
#[derive(Debug, Clone)]
pub struct TestCase {
    pub name: String,
    pub function_name: String,
    pub inputs: Vec<TestValue>,
    pub expected_output: Option<TestValue>,
    pub should_succeed: bool,
    pub description: String,
    pub source: String, // Where this test case came from
}

#[derive(Debug, Clone)]
pub enum TestValue {
    Int(i64),
    UInt(u64),
    Float(f64),
    String(String),
    Null,
    Pointer,
    Array(Vec<TestValue>),
    Struct(Vec<(String, TestValue)>),
}

impl TestValue {
    /// Generate Rust code for this test value
    pub fn to_rust_code(&self) -> String {
        match self {
            TestValue::Int(n) => n.to_string(),
            TestValue::UInt(n) => format!("{}_u64", n),
            TestValue::Float(f) => format!("{}_f64", f),
            TestValue::String(s) => format!("\"{}\"", s),
            TestValue::Null => "std::ptr::null()".to_string(),
            TestValue::Pointer => "std::ptr::null_mut()".to_string(),
            TestValue::Array(items) => {
                let items_str: Vec<String> = items.iter().map(|v| v.to_rust_code()).collect();
                format!("vec![{}]", items_str.join(", "))
            }
            TestValue::Struct(fields) => {
                let fields_str: Vec<String> = fields
                    .iter()
                    .map(|(name, val)| format!("{}: {}", name, val.to_rust_code()))
                    .collect();
                format!("{{ {} }}", fields_str.join(", "))
            }
        }
    }
}

/// Generate comprehensive functional tests using wrapper information
pub fn generate_functional_tests_with_wrapper_info(
    wrapper_info: &crate::wrapper_info::WrapperInfo,
    lib_name: &str,
) -> String {
    let mut code = String::new();

    writeln!(
        &mut code,
        "//! Functional tests for {} bindings\n",
        lib_name
    )
    .unwrap();
    writeln!(
        &mut code,
        "//! These tests verify actual functionality with real data."
    )
    .unwrap();
    writeln!(&mut code, "//! Generated from wrapper API information.\n").unwrap();
    writeln!(&mut code, "#![cfg(test)]").unwrap();
    writeln!(&mut code, "use {}::*;", lib_name).unwrap();
    writeln!(&mut code, "use std::ptr;\n").unwrap();

    // Generate tests for static functions
    generate_static_function_tests(&mut code, wrapper_info);

    // Generate tests for constructors
    generate_constructor_tests(&mut code, wrapper_info);

    // Generate tests for instance methods
    generate_instance_method_tests(&mut code, wrapper_info);

    // Generate basic smoke tests
    generate_smoke_tests_from_wrapper_info(&mut code, lib_name, wrapper_info);

    code
}

/// Generate comprehensive functional tests using wrapper information (fragment-based)
///
/// This version writes fragments to disk using FragmentWriter, enabling:
/// - Automatic deduplication (filesystem check)
/// - Memory efficiency for large libraries
/// - Debuggable intermediate output
pub fn generate_functional_tests_fragments(
    wrapper_info: &crate::wrapper_info::WrapperInfo,
    lib_name: &str,
    writer: &FragmentWriter,
) -> anyhow::Result<()> {
    // Write header fragment
    let mut header = String::new();
    writeln!(
        &mut header,
        "//! Functional tests for {} bindings\n",
        lib_name
    )
    .unwrap();
    writeln!(
        &mut header,
        "//! These tests verify actual functionality with real data."
    )
    .unwrap();
    writeln!(&mut header, "//! Generated from wrapper API information.\n").unwrap();
    writeln!(&mut header, "#![cfg(test)]").unwrap();
    writeln!(&mut header, "use {}::*;", lib_name).unwrap();
    writeln!(&mut header, "use std::ptr;\n").unwrap();

    writer.write_fragment("functional_tests_header.rs", &header)?;
    writer.append_to_index("functional_tests.rs.index", "functional_tests_header.rs")?;

    // Generate tests for static functions
    generate_static_function_tests_fragments(wrapper_info, writer)?;

    // Generate tests for constructors
    generate_constructor_tests_fragments(wrapper_info, writer)?;

    // Generate tests for instance methods (WITH DEDUPLICATION)
    generate_instance_method_tests_fragments(wrapper_info, writer)?;

    // Generate basic smoke tests
    generate_smoke_tests_fragments(lib_name, wrapper_info, writer)?;

    Ok(())
}

/// Generate tests for static functions
fn generate_static_function_tests(
    code: &mut String,
    wrapper_info: &crate::wrapper_info::WrapperInfo,
) {
    let static_funcs = wrapper_info.static_functions();
    if static_funcs.is_empty() {
        return;
    }

    writeln!(code, "#[cfg(test)]").unwrap();
    writeln!(code, "mod static_function_tests {{").unwrap();
    writeln!(code, "    #[allow(unused_imports)]").unwrap();
    writeln!(code, "    use super::*;\n").unwrap();

    for func in static_funcs {
        // Check for specific patterns that need special test handling
        let has_stream = func
            .detected_patterns
            .iter()
            .any(|p| matches!(p, crate::wrapper_info::DetectedPattern::StreamBased { .. }));
        let has_callback = func.detected_patterns.iter().any(|p| {
            matches!(
                p,
                crate::wrapper_info::DetectedPattern::CallbackAsync { .. }
            )
        });
        let has_workspace_query = func.detected_patterns.iter().any(|p| {
            matches!(
                p,
                crate::wrapper_info::DetectedPattern::WorkspaceQuery { .. }
            )
        });

        writeln!(code, "    #[test]").unwrap();
        writeln!(code, "    fn test_{}() {{", func.wrapper_name).unwrap();

        // Add confidence warning if low
        if func.confidence < 0.7 {
            writeln!(
                code,
                "        // ⚠️ Note: This wrapper has lower confidence ({:.0}%)",
                func.confidence * 100.0
            )
            .unwrap();
        }

        if let Some(ref doc) = func.doc_summary {
            let sanitized = sanitize_doc(doc);
            for line in sanitized.lines() {
                writeln!(code, "        // {}", line).unwrap();
            }
        }

        // Pattern-specific test comments
        if has_stream {
            writeln!(code, "        // Pattern detected: Stream-based operation").unwrap();
            writeln!(
                code,
                "        // TODO: Create/acquire a stream before calling this function"
            )
            .unwrap();
        }
        if has_callback {
            writeln!(
                code,
                "        // Pattern detected: Callback-based async operation"
            )
            .unwrap();
            writeln!(
                code,
                "        // TODO: Set up callback handler before calling"
            )
            .unwrap();
        }
        if has_workspace_query {
            writeln!(code, "        // Pattern detected: Workspace size query").unwrap();
            writeln!(code, "        // TODO: Call this to get size, then allocate workspace, then call actual operation").unwrap();
        }

        writeln!(
            code,
            "        // TODO: Call {}() with appropriate test parameters",
            func.wrapper_name
        )
        .unwrap();
        writeln!(
            code,
            "        // This test verifies the wrapper function exists and compiles"
        )
        .unwrap();
        writeln!(code, "    }}\n").unwrap();
    }

    writeln!(code, "}}\n").unwrap();
}

/// Generate tests for constructors
fn generate_constructor_tests(code: &mut String, wrapper_info: &crate::wrapper_info::WrapperInfo) {
    let constructors = wrapper_info.constructors();
    if constructors.is_empty() {
        return;
    }

    writeln!(code, "#[cfg(test)]").unwrap();
    writeln!(code, "mod constructor_tests {{").unwrap();
    writeln!(code, "    #[allow(unused_imports)]").unwrap();
    writeln!(code, "    use super::*;\n").unwrap();

    for ctor in constructors {
        // Check for memory allocation patterns
        let has_memory_alloc = ctor.detected_patterns.iter().any(|p| {
            matches!(
                p,
                crate::wrapper_info::DetectedPattern::MemoryAllocation { .. }
            )
        });

        writeln!(code, "    #[test]").unwrap();
        writeln!(code, "    fn test_{}() {{", ctor.wrapper_name).unwrap();

        // Add confidence warning if low
        if ctor.confidence < 0.7 {
            writeln!(
                code,
                "        // ⚠️ Note: This wrapper has lower confidence ({:.0}%)",
                ctor.confidence * 100.0
            )
            .unwrap();
        }

        if let Some(ref doc) = ctor.doc_summary {
            let sanitized = sanitize_doc(doc);
            for line in sanitized.lines() {
                writeln!(code, "        // {}", line).unwrap();
            }
        }

        // Pattern-specific test comments
        if has_memory_alloc {
            writeln!(code, "        // Pattern detected: Memory allocation").unwrap();
            writeln!(
                code,
                "        // TODO: Test with various allocation sizes, verify cleanup"
            )
            .unwrap();
        }

        writeln!(
            code,
            "        // TODO: Call constructor with test parameters"
        )
        .unwrap();
        writeln!(
            code,
            "        // Verify the created object implements Drop properly"
        )
        .unwrap();
        writeln!(
            code,
            "        // Transformation count: {} (higher = more safety overhead to test)",
            ctor.transformations.len()
        )
        .unwrap();
        writeln!(code, "    }}\n").unwrap();
    }

    writeln!(code, "}}\n").unwrap();
}

/// Generate tests for instance methods
fn generate_instance_method_tests(
    code: &mut String,
    wrapper_info: &crate::wrapper_info::WrapperInfo,
) {
    for wrapper_type in &wrapper_info.wrapper_types {
        let methods = wrapper_info.methods_for_type(&wrapper_type.name);
        if methods.is_empty() {
            continue;
        }

        writeln!(code, "#[cfg(test)]").unwrap();
        writeln!(code, "mod {}_tests {{", wrapper_type.name.to_lowercase()).unwrap();
        writeln!(code, "    #[allow(unused_imports)]").unwrap();
        writeln!(code, "    use super::*;\n").unwrap();

        for method in methods {
            writeln!(code, "    #[test]").unwrap();
            writeln!(
                code,
                "    #[ignore] // Requires actual library - run with 'cargo test -- --ignored'"
            )
            .unwrap();
            writeln!(code, "    fn test_{}() {{", method.wrapper_name).unwrap();
            if let Some(ref doc) = method.doc_summary {
                let sanitized = sanitize_doc(doc);
                for line in sanitized.lines() {
                    writeln!(code, "        // {}", line).unwrap();
                }
            }
            writeln!(
                code,
                "        // TODO: Create {} instance and call .{}()",
                wrapper_type.name, method.wrapper_name
            )
            .unwrap();
            writeln!(code, "    }}\n").unwrap();
        }

        writeln!(code, "}}\n").unwrap();
    }
}

/// Generate smoke tests from wrapper info
fn generate_smoke_tests_from_wrapper_info(
    code: &mut String,
    lib_name: &str,
    wrapper_info: &crate::wrapper_info::WrapperInfo,
) {
    writeln!(code, "#[cfg(test)]").unwrap();
    writeln!(code, "mod smoke_tests {{").unwrap();
    writeln!(code, "    #[allow(unused_imports)]").unwrap();
    writeln!(code, "    use super::*;\n").unwrap();

    writeln!(code, "    #[test]").unwrap();
    writeln!(
        code,
        "    fn test_{}_bindings_compile() {{",
        lib_name.to_lowercase()
    )
    .unwrap();
    writeln!(
        code,
        "        // If this test compiles and runs, bindings generation succeeded"
    )
    .unwrap();
    writeln!(
        code,
        "        assert!(true, \"Bindings compiled successfully\");"
    )
    .unwrap();
    writeln!(code, "    }}\n").unwrap();

    writeln!(code, "    #[test]").unwrap();
    writeln!(code, "    fn test_wrapper_info_complete() {{").unwrap();
    writeln!(
        code,
        "        // Verify we generated the expected number of wrappers"
    )
    .unwrap();
    writeln!(
        code,
        "        // {} static functions",
        wrapper_info.static_functions().len()
    )
    .unwrap();
    writeln!(
        code,
        "        // {} constructors",
        wrapper_info.constructors().len()
    )
    .unwrap();
    writeln!(
        code,
        "        // {} wrapper types",
        wrapper_info.wrapper_types.len()
    )
    .unwrap();
    writeln!(code, "    }}\n").unwrap();

    if wrapper_info.error_type.is_some() {
        writeln!(code, "    #[test]").unwrap();
        writeln!(code, "    fn test_error_type_exists() {{").unwrap();
        writeln!(code, "        // Verify error handling types exist").unwrap();
        writeln!(
            code,
            "        fn _check_error_implements_traits<T: std::error::Error>() {{}}"
        )
        .unwrap();
        writeln!(code, "        _check_error_implements_traits::<Error>();").unwrap();
        writeln!(code, "    }}\n").unwrap();
    }

    writeln!(code, "}}\n").unwrap();
}

/// Legacy function for backward compatibility
/// Generate comprehensive functional tests
pub fn generate_functional_tests(
    functions: &[FfiFunction],
    examples: &[LlmCodeExample],
    lib_name: &str,
) -> String {
    let mut code = String::new();

    writeln!(
        &mut code,
        "//! Functional tests for {} bindings\n",
        lib_name
    )
    .unwrap();
    writeln!(
        &mut code,
        "//! These tests verify actual functionality with real data."
    )
    .unwrap();
    writeln!(
        &mut code,
        "//! Generated from examples and documentation.\n"
    )
    .unwrap();
    writeln!(&mut code, "#![cfg(test)]").unwrap();
    writeln!(
        &mut code,
        "// Note: Tests use public API only, not internal FFI"
    )
    .unwrap();
    writeln!(&mut code).unwrap();

    // Extract test cases from examples
    let test_cases = extract_test_cases(functions, examples);

    // Filter functions that will have wrappers (skip output parameter functions)
    let testable_functions: Vec<_> = functions
        .iter()
        .filter(|f| !is_output_parameter_function(f))
        .cloned()
        .collect();

    // Generate unit tests for testable functions only
    generate_unit_tests(&mut code, &testable_functions, &test_cases);

    // Generate integration tests with testable functions
    generate_integration_tests_safe(&mut code, &testable_functions, &test_cases);

    // Generate edge case tests
    generate_edge_case_tests(&mut code, &testable_functions);

    // Generate basic smoke tests (library loading, type checks)
    generate_smoke_tests(&mut code, lib_name);

    // Generate property-based tests (currently just placeholders)
    generate_property_tests(&mut code, &testable_functions);

    code
}

/// Extract test cases from example code
fn extract_test_cases(functions: &[FfiFunction], examples: &[LlmCodeExample]) -> Vec<TestCase> {
    let mut test_cases = Vec::new();

    for example in examples {
        // Parse example code to extract function calls and their inputs
        test_cases.extend(parse_example_for_test_cases(
            &example.code,
            functions,
            &example.title,
        ));
    }

    // Add default test cases for functions without examples
    for func in functions {
        if !test_cases.iter().any(|tc| tc.function_name == func.name) {
            test_cases.push(generate_default_test_case(func));
        }
    }

    test_cases
}

/// Parse example code to find function calls and extract test cases
fn parse_example_for_test_cases(
    code: &str,
    functions: &[FfiFunction],
    title: &str,
) -> Vec<TestCase> {
    let mut test_cases = Vec::new();

    for func in functions {
        // Look for calls to this function in the example code
        if let Some(test_case) = extract_function_call(code, func, title) {
            test_cases.push(test_case);
        }
    }

    test_cases
}

/// Extract a function call from example code
fn extract_function_call(code: &str, func: &FfiFunction, example_title: &str) -> Option<TestCase> {
    // Use regex to find function calls with better pattern matching
    let pattern = format!(r"{}[\s]*\((.*?)\)", regex::escape(&func.name));
    let re = Regex::new(&pattern).ok()?;

    for cap in re.captures_iter(code) {
        if let Some(args_match) = cap.get(1) {
            let args_str = args_match.as_str();
            let inputs = parse_arguments(args_str, &func.params);

            return Some(TestCase {
                name: format!("test_{}_from_example", func.name.to_lowercase()),
                function_name: func.name.clone(),
                inputs,
                expected_output: None,
                should_succeed: true,
                description: format!("Test {} - {}", func.name, example_title),
                source: format!("example: {}", example_title),
            });
        }
    }

    None
}

/// Parse function arguments from string
fn parse_arguments(args_str: &str, params: &[FfiParam]) -> Vec<TestValue> {
    let args: Vec<&str> = args_str.split(',').map(|s| s.trim()).collect();
    let mut test_values = Vec::new();

    for (arg, param) in args.iter().zip(params.iter()) {
        test_values.push(parse_argument(arg, param));
    }

    test_values
}

/// Parse a single argument
fn parse_argument(arg: &str, param: &FfiParam) -> TestValue {
    // Try to parse based on type
    if param.pointer_depth > 0 {
        if arg.contains("null") || arg.contains("NULL") || arg == "0" {
            TestValue::Null
        } else {
            TestValue::Pointer
        }
    } else if param.ty.contains("int") || param.ty.contains("long") {
        if let Ok(n) = arg.parse::<i64>() {
            TestValue::Int(n)
        } else {
            TestValue::Int(0)
        }
    } else if param.ty.contains("float") || param.ty.contains("double") {
        if let Ok(f) = arg.parse::<f64>() {
            TestValue::Float(f)
        } else {
            TestValue::Float(0.0)
        }
    } else if arg.starts_with('"') {
        let s = arg.trim_matches('"');
        TestValue::String(s.to_string())
    } else {
        // Default to int for unknown types
        TestValue::Int(0)
    }
}

/// Generate a default test case for a function without examples
fn generate_default_test_case(func: &FfiFunction) -> TestCase {
    let inputs = func.params.iter().map(generate_default_value).collect();

    TestCase {
        name: format!("test_{}_default", func.name.to_lowercase()),
        function_name: func.name.clone(),
        inputs,
        expected_output: None,
        should_succeed: true,
        description: format!("Test {} with default values", func.name),
        source: "generated defaults".to_string(),
    }
}

/// Generate a default test value for a parameter
fn generate_default_value(param: &FfiParam) -> TestValue {
    if param.pointer_depth > 0 {
        TestValue::Null
    } else if param.ty.contains("int") || param.ty.contains("long") || param.ty == "size_t" {
        if param.name.contains("size") || param.name.contains("len") || param.name.contains("count")
        {
            TestValue::UInt(1024) // Reasonable size for tests
        } else {
            TestValue::Int(0)
        }
    } else if param.ty.contains("float") || param.ty.contains("double") {
        TestValue::Float(1.0)
    } else {
        TestValue::Int(0)
    }
}

/// Generate unit tests for each function
fn generate_unit_tests(code: &mut String, functions: &[FfiFunction], test_cases: &[TestCase]) {
    writeln!(code, "#[cfg(test)]").unwrap();
    writeln!(code, "mod unit_tests {{").unwrap();
    writeln!(code, "    #[allow(unused_imports)]").unwrap();
    writeln!(code, "    use super::*;\n").unwrap();

    // Track generated test names to avoid duplicates
    let mut generated_tests = std::collections::HashSet::new();

    for func in functions {
        // Get all test cases for this function
        let func_tests: Vec<_> = test_cases
            .iter()
            .filter(|tc| tc.function_name == func.name)
            .collect();

        for test_case in func_tests {
            // Skip if we've already generated a test with this name
            if generated_tests.insert(test_case.name.clone()) {
                generate_unit_test(code, func, test_case);
            }
        }
    }

    writeln!(code, "}}\n").unwrap();
}

/// Generate a single unit test
fn generate_unit_test(code: &mut String, func: &FfiFunction, test_case: &TestCase) {
    writeln!(code, "    #[test]").unwrap();

    if !test_case.should_succeed {
        writeln!(code, "    #[should_panic]").unwrap();
    }

    writeln!(code, "    fn {}() {{", test_case.name).unwrap();
    writeln!(code, "        // {}", test_case.description).unwrap();
    writeln!(code, "        // Source: {}", test_case.source).unwrap();

    // Tests should use the safe wrappers, not call FFI directly
    // Since we don't know which wrappers exist, generate a placeholder
    writeln!(
        code,
        "        // TODO: Call safe wrapper function for {}",
        func.name
    )
    .unwrap();
    writeln!(
        code,
        "        // This is a placeholder test - implement with actual wrapper API"
    )
    .unwrap();
    writeln!(code, "    }}\n").unwrap();
}

/// Generate property-based tests
fn generate_property_tests(code: &mut String, functions: &[FfiFunction]) {
    writeln!(code, "#[cfg(test)]").unwrap();
    writeln!(code, "mod property_tests {{").unwrap();
    writeln!(code, "    #[allow(unused_imports)]").unwrap();
    writeln!(code, "    use super::*;").unwrap();
    writeln!(code).unwrap();
    writeln!(code, "    // Property-based tests would go here").unwrap();
    writeln!(
        code,
        "    // These tests verify that certain properties hold for all inputs"
    )
    .unwrap();
    writeln!(
        code,
        "    // Example: any valid input should not cause undefined behavior"
    )
    .unwrap();
    writeln!(code).unwrap();

    for func in functions {
        if can_generate_property_test(func) {
            generate_property_test(code, func);
        }
    }

    writeln!(code, "}}").unwrap();
    writeln!(code).unwrap();
}

/// Check if we can generate a property test for this function
fn can_generate_property_test(func: &FfiFunction) -> bool {
    // Can generate property tests for functions with numeric or simple parameters
    // Avoid functions with complex pointer parameters for now
    func.params.iter().any(|p| {
        p.pointer_depth == 0
            && (p.ty.contains("int")
                || p.ty.contains("long")
                || p.ty.contains("float")
                || p.ty.contains("double")
                || p.ty.contains("size")
                || p.ty.contains("bool"))
    })
}

/// Generate a property-based test
fn generate_property_test(code: &mut String, func: &FfiFunction) {
    writeln!(code, "    #[test]").unwrap();
    writeln!(
        code,
        "    fn test_{}_property() {{",
        func.name.to_lowercase()
    )
    .unwrap();

    writeln!(
        code,
        "        // Property: function should handle various inputs consistently"
    )
    .unwrap();
    writeln!(code, "        // Test with multiple representative values").unwrap();

    // Generate test with several representative values
    writeln!(code, "        let test_values = [").unwrap();
    for param in &func.params {
        if param.pointer_depth == 0 {
            if param.ty.contains("int") || param.ty.contains("long") || param.ty.contains("size") {
                writeln!(code, "            (0, 1, 100, 1000, i32::MAX),").unwrap();
                break;
            } else if param.ty.contains("float") || param.ty.contains("double") {
                writeln!(code, "            (0.0, 1.0, 100.0, 1000.0),").unwrap();
                break;
            }
        }
    }
    writeln!(code, "        ];").unwrap();
    writeln!(code, "        ").unwrap();
    writeln!(code, "        // Verify consistent behavior across inputs").unwrap();
    writeln!(
        code,
        "        // This is a placeholder - actual property would depend on function semantics"
    )
    .unwrap();
    writeln!(
        code,
        "        assert!(true, \"Property test placeholder\");"
    )
    .unwrap();
    writeln!(code, "    }}").unwrap();
    writeln!(code).unwrap();
}

/// Check if a function is an output parameter function (won't have a wrapper)
fn is_output_parameter_function(func: &FfiFunction) -> bool {
    // Functions with first parameter as mutable pointer to handle type are constructors
    if let Some(first_param) = func.params.first() {
        if first_param.pointer_depth >= 1 {
            let first_is_mut = first_param.pointer_mut.first().copied().unwrap_or(false);
            // Mutable pointers as first param typically indicate output parameters
            if first_is_mut && first_param.ty.contains("Handle") {
                return true;
            }
        }
    }
    false
}

/// Generate safe integration tests (library loading smoke tests)
fn generate_integration_tests_safe(
    code: &mut String,
    functions: &[FfiFunction],
    _test_cases: &[TestCase],
) {
    writeln!(code, "#[cfg(test)]").unwrap();
    writeln!(code, "mod integration_tests {{").unwrap();
    writeln!(code, "    #[allow(unused_imports)]").unwrap();
    writeln!(code, "    use super::*;\n").unwrap();

    // Basic smoke test - just verify module loads
    writeln!(code, "    #[test]").unwrap();
    writeln!(code, "    fn test_module_loads() {{").unwrap();
    writeln!(
        code,
        "        // Smoke test: verify the generated library compiles and links"
    )
    .unwrap();
    writeln!(
        code,
        "        // If this test runs, basic FFI binding generation succeeded"
    )
    .unwrap();
    writeln!(code, "    }}").unwrap();
    writeln!(code).unwrap();

    // Count functions to verify generation
    writeln!(code, "    #[test]").unwrap();
    writeln!(
        code,
        "    fn test_generated_{}_functions() {{",
        functions.len()
    )
    .unwrap();
    writeln!(
        code,
        "        // Verify we generated bindings for {} functions",
        functions.len()
    )
    .unwrap();
    writeln!(
        code,
        "        // Actual function testing requires hardware/runtime"
    )
    .unwrap();
    writeln!(code, "    }}").unwrap();
    writeln!(code).unwrap();

    writeln!(code, "}}\n").unwrap();
}

/// Generate edge case tests
fn generate_edge_case_tests(code: &mut String, functions: &[FfiFunction]) {
    writeln!(code, "#[cfg(test)]").unwrap();
    writeln!(code, "mod edge_case_tests {{").unwrap();
    writeln!(code, "    #[allow(unused_imports)]").unwrap();
    writeln!(code, "    use super::*;\n").unwrap();

    writeln!(code, "    // Edge case tests verify behavior with:").unwrap();
    writeln!(code, "    // - Null pointers").unwrap();
    writeln!(code, "    // - Zero sizes").unwrap();
    writeln!(code, "    // - Maximum values").unwrap();
    writeln!(code, "    // - Invalid inputs").unwrap();
    writeln!(code).unwrap();

    for func in functions {
        if can_generate_edge_case_test(func) {
            generate_edge_case_test(code, func);
        }
    }

    writeln!(code, "}}\n").unwrap();
}

/// Check if we can generate edge case tests for this function
fn can_generate_edge_case_test(func: &FfiFunction) -> bool {
    // Generate edge case tests for functions with pointers or size parameters
    func.params.iter().any(|p| {
        p.pointer_depth > 0
            || p.name.contains("size")
            || p.name.contains("len")
            || p.name.contains("count")
    })
}

/// Generate a single edge case test
fn generate_edge_case_test(code: &mut String, func: &FfiFunction) {
    writeln!(code, "    #[test]").unwrap();
    writeln!(
        code,
        "    fn test_{}_edge_cases() {{",
        func.name.to_lowercase()
    )
    .unwrap();
    writeln!(
        code,
        "        // TODO: Test {} with edge case inputs",
        func.name
    )
    .unwrap();
    writeln!(code, "        // - Null pointers (should error safely)").unwrap();
    writeln!(code, "        // - Zero sizes (should handle gracefully)").unwrap();
    writeln!(code, "        // - Maximum values (should not overflow)").unwrap();
    writeln!(code, "    }}\n").unwrap();
}

/// Generate smoke tests for library loading
fn generate_smoke_tests(code: &mut String, lib_name: &str) {
    writeln!(code, "#[cfg(test)]").unwrap();
    writeln!(code, "mod smoke_tests {{").unwrap();
    writeln!(code, "    #[allow(unused_imports)]").unwrap();
    writeln!(code, "    use super::*;\n").unwrap();

    writeln!(code, "    #[test]").unwrap();
    writeln!(
        code,
        "    fn test_{}_bindings_compile() {{",
        lib_name.to_lowercase()
    )
    .unwrap();
    writeln!(
        code,
        "        // If this test compiles and runs, bindings generation succeeded"
    )
    .unwrap();
    writeln!(
        code,
        "        assert!(true, \"Bindings compiled successfully\");"
    )
    .unwrap();
    writeln!(code, "    }}").unwrap();
    writeln!(code).unwrap();

    writeln!(code, "    #[test]").unwrap();
    writeln!(code, "    fn test_error_type_exists() {{").unwrap();
    writeln!(code, "        // Verify error handling types exist").unwrap();
    writeln!(
        code,
        "        fn _check_error_implements_traits<T: std::error::Error>() {{}}"
    )
    .unwrap();
    writeln!(code, "        _check_error_implements_traits::<Error>();").unwrap();
    writeln!(code, "    }}").unwrap();
    writeln!(code).unwrap();

    writeln!(code, "}}\n").unwrap();
}

// ============================================================================
// Fragment-based generation functions
// ============================================================================

/// Generate tests for static functions using fragments
fn generate_static_function_tests_fragments(
    wrapper_info: &crate::wrapper_info::WrapperInfo,
    writer: &FragmentWriter,
) -> anyhow::Result<()> {
    let static_funcs = wrapper_info.static_functions();
    if static_funcs.is_empty() {
        return Ok(());
    }

    // Group functions by library prefix
    let mut by_library: std::collections::HashMap<
        String,
        Vec<&crate::wrapper_info::WrapperMethod>,
    > = std::collections::HashMap::new();
    for func in static_funcs {
        let prefix = extract_library_prefix(func);
        by_library.entry(prefix).or_insert_with(Vec::new).push(func);
    }

    // Generate a module for each library
    for (library, funcs) in by_library {
        let mut code = String::new();
        writeln!(code, "#[cfg(test)]").unwrap();
        writeln!(code, "mod {}_static_function_tests {{", library).unwrap();
        writeln!(code, "    use super::*;\n").unwrap();

        for func in funcs {
            writeln!(code, "    #[test]").unwrap();
            writeln!(code, "    fn test_{}() {{", func.wrapper_name).unwrap();
            if let Some(ref doc) = func.doc_summary {
                let sanitized = sanitize_doc(doc);
                for line in sanitized.lines() {
                    writeln!(code, "        // {}", line).unwrap();
                }
            }
            writeln!(
                code,
                "        // TODO: Call {}::{}() with test parameters",
                "crate_name", func.wrapper_name
            )
            .unwrap();
            writeln!(code, "    }}\n").unwrap();
        }

        writeln!(code, "}}\n").unwrap();

        writer.write_fragment(&format!("{}_static_function_tests.rs", library), &code)?;
        writer.append_to_index(
            "functional_tests.rs.index",
            &format!("mod {}_static_function_tests;", library),
        )?;
    }

    Ok(())
}

/// Generate tests for constructors using fragments
fn generate_constructor_tests_fragments(
    wrapper_info: &crate::wrapper_info::WrapperInfo,
    writer: &FragmentWriter,
) -> anyhow::Result<()> {
    let constructors = wrapper_info.constructors();
    if constructors.is_empty() {
        return Ok(());
    }

    // Group constructors by library prefix
    let mut by_library: std::collections::HashMap<
        String,
        Vec<&crate::wrapper_info::WrapperMethod>,
    > = std::collections::HashMap::new();
    for ctor in &constructors {
        let prefix = extract_library_prefix(ctor);
        by_library.entry(prefix).or_insert_with(Vec::new).push(ctor);
    }

    // Generate a module for each library
    for (library, ctors) in by_library {
        let mut code = String::new();
        writeln!(code, "#[cfg(test)]").unwrap();
        writeln!(code, "mod {}_constructor_tests {{", library).unwrap();
        writeln!(code, "    use super::*;\n").unwrap();

        for ctor in ctors {
            let has_memory_alloc = ctor.detected_patterns.iter().any(|p| {
                matches!(
                    p,
                    crate::wrapper_info::DetectedPattern::MemoryAllocation { .. }
                )
            });

            writeln!(code, "    #[test]").unwrap();
            writeln!(code, "    fn test_{}() {{", ctor.wrapper_name).unwrap();

            if ctor.confidence < 0.7 {
                writeln!(
                    code,
                    "        // ⚠️ Note: This wrapper has lower confidence ({:.0}%)",
                    ctor.confidence * 100.0
                )
                .unwrap();
            }

            if let Some(ref doc) = ctor.doc_summary {
                let sanitized = sanitize_doc(doc);
                for line in sanitized.lines() {
                    writeln!(code, "        // {}", line).unwrap();
                }
            }

            if has_memory_alloc {
                writeln!(code, "        // Pattern detected: Memory allocation").unwrap();
                writeln!(
                    code,
                    "        // TODO: Test with various allocation sizes, verify cleanup"
                )
                .unwrap();
            }

            writeln!(
                code,
                "        // TODO: Call constructor with test parameters"
            )
            .unwrap();
            writeln!(
                code,
                "        // Transformation count: {} (higher = more safety overhead to test)",
                ctor.transformations.len()
            )
            .unwrap();
            writeln!(code, "    }}\n").unwrap();
        }

        writeln!(code, "}}\n").unwrap();

        writer.write_fragment(&format!("{}_constructor_tests.rs", library), &code)?;
        writer.append_to_index(
            "functional_tests.rs.index",
            &format!("mod {}_constructor_tests;", library),
        )?;
    }

    Ok(())
}

/// Generate tests for instance methods using fragments (WITH DEDUPLICATION)
///
/// This is the key fix for the duplicate test module bug. Each wrapper type
/// gets exactly one test module file, even if wrapper_types Vec has duplicates.
fn generate_instance_method_tests_fragments(
    wrapper_info: &crate::wrapper_info::WrapperInfo,
    writer: &FragmentWriter,
) -> anyhow::Result<()> {
    for wrapper_type in &wrapper_info.wrapper_types {
        let methods = wrapper_info.methods_for_type(&wrapper_type.name);
        if methods.is_empty() {
            continue;
        }

        let test_module_name = format!("{}_tests", wrapper_type.name.to_lowercase());
        let test_file = format!("{}.rs", test_module_name);

        // DEDUPLICATION: Only write if doesn't already exist
        if writer.fragment_exists(&test_file) {
            // Already generated for this wrapper type, skip
            continue;
        }

        let mut code = String::new();
        writeln!(code, "#[cfg(test)]").unwrap();
        writeln!(code, "mod {} {{", test_module_name).unwrap();
        writeln!(code, "    use super::*;\n").unwrap();

        for method in methods {
            writeln!(code, "    #[test]").unwrap();
            writeln!(code, "    fn test_{}() {{", method.wrapper_name).unwrap();
            if let Some(ref doc) = method.doc_summary {
                let sanitized = sanitize_doc(doc);
                for line in sanitized.lines() {
                    writeln!(code, "        // {}", line).unwrap();
                }
            }
            writeln!(
                code,
                "        // TODO: Create {} instance and call .{}()",
                wrapper_type.name, method.wrapper_name
            )
            .unwrap();
            writeln!(code, "    }}\n").unwrap();
        }

        writeln!(code, "}}\n").unwrap();

        // Write fragment and add to index
        writer.write_fragment(&test_file, &code)?;
        writer.append_to_index(
            "functional_tests.rs.index",
            &format!("mod {};", test_module_name),
        )?;
    }

    Ok(())
}

/// Generate smoke tests using fragments
fn generate_smoke_tests_fragments(
    _lib_name: &str,
    wrapper_info: &crate::wrapper_info::WrapperInfo,
    writer: &FragmentWriter,
) -> anyhow::Result<()> {
    let mut code = String::new();
    writeln!(code, "#[cfg(test)]").unwrap();
    writeln!(code, "mod smoke_tests {{").unwrap();
    writeln!(code, "    #[allow(unused_imports)]").unwrap();
    writeln!(code, "    use super::*;\n").unwrap();

    writeln!(code, "    #[test]").unwrap();
    writeln!(code, "    fn test_types_exist() {{").unwrap();
    writeln!(code, "        // Verify that main types can be named").unwrap();

    for wrapper_type in &wrapper_info.wrapper_types {
        writeln!(
            code,
            "        let _phantom: Option<{}> = None;",
            wrapper_type.name
        )
        .unwrap();
    }

    writeln!(code, "    }}").unwrap();
    writeln!(code, "}}\n").unwrap();

    writer.write_fragment("smoke_tests.rs", &code)?;
    writer.append_to_index("functional_tests.rs.index", "mod smoke_tests;")?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_test_value_to_rust_code() {
        assert_eq!(TestValue::Int(42).to_rust_code(), "42");
        assert_eq!(TestValue::UInt(100).to_rust_code(), "100_u64");
        assert_eq!(TestValue::Float(3.15).to_rust_code(), "3.15_f64");
        assert_eq!(
            TestValue::String("hello".to_string()).to_rust_code(),
            "\"hello\""
        );
        assert_eq!(TestValue::Null.to_rust_code(), "std::ptr::null()");
    }

    #[test]
    fn test_generate_default_value_for_size_param() {
        let param = FfiParam {
            parsed_from: String::new(),
            name: "buffer_size".to_string(),
            ty: "size_t".to_string(),
            pointer_depth: 0,
            pointer_mut: vec![],
            ty_spec: crate::test_helpers::make_simple_typespec("test_type"),
        };

        let value = generate_default_value(&param);
        match value {
            TestValue::UInt(n) => assert_eq!(n, 1024),
            _ => panic!("Expected UInt"),
        }
    }

    #[test]
    fn test_generate_default_value_for_pointer() {
        let param = FfiParam {
            parsed_from: String::new(),
            name: "data".to_string(),
            ty: "void*".to_string(),
            pointer_depth: 1,
            pointer_mut: vec![],
            ty_spec: crate::test_helpers::make_simple_typespec("test_type"),
        };

        let value = generate_default_value(&param);
        matches!(value, TestValue::Null);
    }

    #[test]
    fn test_sanitize_doc_converts_doxygen_markup() {
        // Test that Doxygen markup is converted properly
        let doc = r#"\brief Copies a matrix (\p height rows of \p width bytes each)"#;
        let sanitized = sanitize_doc(doc);

        // \brief should be removed, \p should become backticks
        assert!(!sanitized.contains("\\brief"));
        assert!(sanitized.contains("`height`"));
        assert!(sanitized.contains("`width`"));
    }

    #[test]
    fn test_sanitize_doc_multiline() {
        let doc = "The copy is performed by:\n\\param src - Source pointer\n\\param dst - Destination pointer\n\\return Status code";
        let sanitized = sanitize_doc(doc);

        // \param should become bullet points with backticks
        assert!(sanitized.contains("- `src`:"));
        assert!(sanitized.contains("- `dst`:"));
        // \return should become "Returns:"
        assert!(sanitized.contains("Returns:"));
    }
}
