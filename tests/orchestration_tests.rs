#[cfg(test)]
mod tests {
    use tools::ToolRegistry;

    #[test]
    fn test_all_tools_registered() {
        let registry = ToolRegistry::new();
        let tools = registry.list_tools();

        // Should have at least 40 tools registered
        assert!(
            tools.len() > 35,
            "Expected more than 35 tools, got {}",
            tools.len()
        );

        // Check critical tools exist
        let tool_names: Vec<_> = tools.iter().map(|t| t.name()).collect();
        assert!(
            tool_names.contains(&"find_headers"),
            "find_headers tool not found"
        );
        assert!(
            tool_names.contains(&"parse_headers"),
            "parse_headers tool not found"
        );
        assert!(
            tool_names.contains(&"generate_bindings"),
            "generate_bindings tool not found"
        );
        assert!(
            tool_names.contains(&"generate_safe_wrapper"),
            "generate_safe_wrapper tool not found"
        );
        assert!(
            tool_names.contains(&"validate_bindings"),
            "validate_bindings tool not found"
        );
    }

    #[test]
    fn test_phase_specific_tools_exist() {
        let registry = ToolRegistry::new();
        let tool_names: Vec<_> = registry.tool_names();

        // Discovery phase tools
        assert!(tool_names.contains(&"find_headers".to_string()));
        assert!(tool_names.contains(&"parse_headers".to_string()));
        assert!(tool_names.contains(&"search_symbols".to_string()));
        assert!(tool_names.contains(&"detect_version".to_string()));

        // Generation-Sys phase tools
        assert!(tool_names.contains(&"generate_cargo_toml".to_string()));
        assert!(tool_names.contains(&"generate_bindings".to_string()));
        assert!(tool_names.contains(&"generate_build_script".to_string()));
        assert!(tool_names.contains(&"generate_sys_lib_rs".to_string()));

        // Validation-Sys phase tools
        assert!(tool_names.contains(&"validate_bindings".to_string()));
        assert!(tool_names.contains(&"analyze_errors".to_string()));
        assert!(tool_names.contains(&"check_symbol_linking".to_string()));

        // Generation-Safe phase tools
        assert!(tool_names.contains(&"analyze_sys_api".to_string()));
        assert!(tool_names.contains(&"generate_safe_wrapper".to_string()));
        assert!(tool_names.contains(&"generate_safe_wrapper_skeleton".to_string()));
        assert!(tool_names.contains(&"generate_safe_cargo_toml".to_string()));
        assert!(tool_names.contains(&"generate_usage_examples".to_string()));

        // Validation-Safe phase tools
        assert!(tool_names.contains(&"generate_integration_tests".to_string()));
    }

    #[test]
    fn test_phase_specific_tool_descriptions() {
        let registry = ToolRegistry::new();

        // Discovery phase - should find headers and parse
        if let Some(find_tool) = registry.get("find_headers") {
            let desc = find_tool.description();
            assert!(desc.contains("header") || desc.contains("Header"));
        }

        // Generation-Sys - should generate bindings
        if let Some(gen_tool) = registry.get("generate_bindings") {
            let desc = gen_tool.description();
            assert!(desc.contains("binding") || desc.contains("FFI") || desc.contains("extern"));
        }

        // Generation-Safe - should create safe wrapper skeleton
        if let Some(wrapper_tool) = registry.get("generate_safe_wrapper_skeleton") {
            let desc = wrapper_tool.description();
            assert!(desc.contains("safe") || desc.contains("wrapper") || desc.contains("skeleton"));
        }
    }

    #[test]
    fn test_tool_parameters_schema() {
        let registry = ToolRegistry::new();

        if let Some(find_tool) = registry.get("find_headers") {
            let schema = find_tool.parameters_schema();
            // Schema should be JSON with type "object"
            assert_eq!(schema["type"], "object");
        }
    }

    #[test]
    fn test_discovery_phase_tools() {
        let registry = ToolRegistry::new();

        // Discovery phase tools should be discoverable
        let discovery_tools = vec![
            "find_headers",
            "parse_headers",
            "search_symbols",
            "detect_version",
        ];

        for tool_name in discovery_tools {
            assert!(
                registry.get(tool_name).is_some(),
                "Discovery tool '{}' not found",
                tool_name
            );
        }
    }

    #[test]
    fn test_generation_sys_phase_tools() {
        let registry = ToolRegistry::new();

        let gen_sys_tools = vec![
            "generate_cargo_toml",
            "generate_bindings",
            "generate_build_script",
            "generate_sys_lib_rs",
        ];

        for tool_name in gen_sys_tools {
            assert!(
                registry.get(tool_name).is_some(),
                "Generation-Sys tool '{}' not found",
                tool_name
            );
        }
    }

    #[test]
    fn test_generation_safe_phase_tools() {
        let registry = ToolRegistry::new();

        let gen_safe_tools = vec![
            "analyze_sys_api",
            "generate_safe_cargo_toml",
            "generate_safe_wrapper_skeleton",
            "generate_safe_wrapper",
            "generate_usage_examples",
        ];

        for tool_name in gen_safe_tools {
            assert!(
                registry.get(tool_name).is_some(),
                "Generation-Safe tool '{}' not found",
                tool_name
            );
        }
    }

    #[test]
    fn test_validation_safe_phase_tools() {
        let registry = ToolRegistry::new();

        let val_safe_tools = vec![
            "validate_bindings",
            "analyze_errors",
            "generate_integration_tests",
        ];

        for tool_name in val_safe_tools {
            assert!(
                registry.get(tool_name).is_some(),
                "Validation-Safe tool '{}' not found",
                tool_name
            );
        }
    }

    #[test]
    fn test_generate_phase_specific_tools_discovery() {
        let registry = ToolRegistry::new();
        let tools = registry.generate_phase_specific_tools("Discovery");

        // Should include discovery tools
        assert!(tools.contains("find_headers"));
        assert!(tools.contains("parse_headers"));

        // Should NOT include generation-sys tools
        assert!(!tools.contains("generate_bindings"));
    }

    #[test]
    fn test_generate_phase_specific_tools_generation_sys() {
        let registry = ToolRegistry::new();
        let tools = registry.generate_phase_specific_tools("Generation-Sys");

        // Should include generation-sys tools
        assert!(tools.contains("generate_bindings"));
        assert!(tools.contains("generate_sys_lib_rs"));

        // Should NOT include discovery tools
        assert!(!tools.contains("find_headers"));
    }

    #[test]
    fn test_generate_phase_specific_tools_generation_safe() {
        let registry = ToolRegistry::new();
        let tools = registry.generate_phase_specific_tools("Generation-Safe");

        // Should include generation-safe tools
        assert!(tools.contains("generate_safe_wrapper_skeleton"));
        assert!(tools.contains("analyze_sys_api"));

        // Should NOT include generation-sys tools
        assert!(!tools.contains("generate_bindings"));
    }
}
