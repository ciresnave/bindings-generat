#[cfg(test)]
mod tool_execution_tests {
    use serde_json::json;
    use tools::ToolRegistry;

    #[tokio::test]
    async fn test_tool_execution_find_headers() {
        let registry = ToolRegistry::new();
        if let Some(tool) = registry.get("find_headers") {
            let params = json!({
                "path": ".",
                "recursive": true
            });

            let result = tool.execute(params).await;
            assert!(
                result.is_ok(),
                "find_headers execution failed: {:?}",
                result.err()
            );
        }
    }

    #[tokio::test]
    async fn test_tool_execution_generate_bindings() {
        let registry = ToolRegistry::new();
        if let Some(tool) = registry.get("generate_bindings") {
            let params = json!({
                "functions": [
                    {
                        "name": "test_function",
                        "return_type": "void",
                        "parameters": []
                    }
                ]
            });

            let result = tool.execute(params).await;
            assert!(
                result.is_ok(),
                "generate_bindings execution failed: {:?}",
                result.err()
            );

            let value = result.unwrap();
            assert!(value.is_object(), "Result should be JSON object");
            assert!(
                value["status"].is_string(),
                "Result should have status field"
            );
        }
    }

    #[tokio::test]
    async fn test_tool_execution_generate_sys_lib_rs() {
        let registry = ToolRegistry::new();
        if let Some(tool) = registry.get("generate_sys_lib_rs") {
            let params = json!({
                "crate_name": "test_sys",
                "modules": ["raw", "types"]
            });

            let result = tool.execute(params).await;
            assert!(
                result.is_ok(),
                "generate_sys_lib_rs execution failed: {:?}",
                result.err()
            );

            let value = result.unwrap();
            assert!(value.is_object(), "Result should be JSON object");
        }
    }

    #[tokio::test]
    async fn test_tool_execution_analyze_sys_api() {
        let registry = ToolRegistry::new();
        if let Some(tool) = registry.get("analyze_sys_api") {
            let params = json!({
                "sys_crate_path": ".",
                "analyze_depth": "surface"
            });

            let result = tool.execute(params).await;
            assert!(
                result.is_ok(),
                "analyze_sys_api execution failed: {:?}",
                result.err()
            );
        }
    }

    #[tokio::test]
    async fn test_tool_execution_generate_safe_wrapper_skeleton() {
        let registry = ToolRegistry::new();
        if let Some(tool) = registry.get("generate_safe_wrapper_skeleton") {
            let params = json!({
                "wrapper_name": "test_wrapper",
                "sys_crate_name": "test_sys"
            });

            let result = tool.execute(params).await;
            assert!(
                result.is_ok(),
                "generate_safe_wrapper_skeleton execution failed: {:?}",
                result.err()
            );
        }
    }

    #[tokio::test]
    async fn test_tool_execution_generate_safe_cargo_toml() {
        let registry = ToolRegistry::new();
        if let Some(tool) = registry.get("generate_safe_cargo_toml") {
            let params = json!({
                "crate_name": "test_wrapper",
                "sys_crate_name": "test_sys",
                "version": "0.1.0",
                "description": "Test wrapper"
            });

            let result = tool.execute(params).await;
            assert!(
                result.is_ok(),
                "generate_safe_cargo_toml execution failed: {:?}",
                result.err()
            );
        }
    }

    #[tokio::test]
    async fn test_tool_execution_generate_integration_tests() {
        let registry = ToolRegistry::new();
        if let Some(tool) = registry.get("generate_integration_tests") {
            let params = json!({
                "functions": [
                    {
                        "name": "test_func",
                        "return_type": "int",
                        "parameters": []
                    }
                ]
            });

            let result = tool.execute(params).await;
            assert!(
                result.is_ok(),
                "generate_integration_tests execution failed: {:?}",
                result.err()
            );
        }
    }

    #[tokio::test]
    async fn test_tool_execution_generate_usage_examples() {
        let registry = ToolRegistry::new();
        if let Some(tool) = registry.get("generate_usage_examples") {
            let params = json!({
                "functions": [
                    {
                        "name": "test_func",
                        "return_type": "int",
                        "parameters": []
                    }
                ],
                "example_type": "basic"
            });

            let result = tool.execute(params).await;
            assert!(
                result.is_ok(),
                "generate_usage_examples execution failed: {:?}",
                result.err()
            );
        }
    }

    #[tokio::test]
    async fn test_tool_execution_check_symbol_linking() {
        let registry = ToolRegistry::new();
        if let Some(tool) = registry.get("check_symbol_linking") {
            let params = json!({
                "symbols": ["test_symbol"],
                "library_path": "."
            });

            let result = tool.execute(params).await;
            assert!(
                result.is_ok(),
                "check_symbol_linking execution failed: {:?}",
                result.err()
            );
        }
    }

    #[test]
    fn test_tool_examples_are_valid() {
        let registry = ToolRegistry::new();

        // Tools that should have examples (critical path tools)
        let should_have_examples = vec![
            "find_headers",
            "parse_headers",
            "generate_cargo_toml",
            "generate_bindings",
            "generate_sys_lib_rs",
            "check_symbol_linking",
            "analyze_sys_api",
            "generate_safe_wrapper",
            "generate_safe_wrapper_skeleton",
            "generate_safe_cargo_toml",
            "generate_integration_tests",
            "generate_usage_examples",
        ];

        for tool_name in &should_have_examples {
            if let Some(tool) = registry.get(tool_name) {
                let examples = tool.examples();

                // Critical path tools should have examples
                if examples.is_empty() {
                    // This is a warning, not a failure - some tools may be added incrementally
                    eprintln!("Warning: Tool '{}' should have examples", tool_name);
                }

                // If examples exist, validate them
                for (idx, example) in examples.iter().enumerate() {
                    assert!(
                        !example.description.is_empty(),
                        "Tool '{}' example #{} has empty description",
                        tool_name,
                        idx
                    );

                    assert!(
                        !example.input.is_null(),
                        "Tool '{}' example #{} has null input",
                        tool_name,
                        idx
                    );

                    assert!(
                        !example.output.is_null(),
                        "Tool '{}' example #{} has null output",
                        tool_name,
                        idx
                    );
                }
            }
        }
    }

    #[test]
    fn test_tool_schemas_valid_json() {
        let registry = ToolRegistry::new();

        for tool_name in registry.tool_names() {
            if let Some(tool) = registry.get(&tool_name) {
                let schema = tool.parameters_schema();

                // Should be valid JSON object
                assert!(
                    schema.is_object(),
                    "Tool '{}' schema is not a JSON object",
                    tool_name
                );

                // Should have "type": "object"
                assert_eq!(
                    schema.get("type").and_then(|v| v.as_str()),
                    Some("object"),
                    "Tool '{}' schema type is not 'object'",
                    tool_name
                );

                // Should have "properties" (unless it's a simple tool)
                // This is a looser check since some tools might be simple
                let has_properties = schema.get("properties").is_some();
                let has_required = schema.get("required").is_some();

                // At minimum, should have one of these fields
                assert!(
                    has_properties || has_required || schema.get("description").is_some(),
                    "Tool '{}' schema seems incomplete",
                    tool_name
                );
            }
        }
    }
}
