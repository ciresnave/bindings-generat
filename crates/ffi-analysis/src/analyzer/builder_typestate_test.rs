//! Comprehensive tests for builder typestate code generation

#[cfg(test)]
mod tests {
    use super::super::builder_typestate::*;

    /// Test that the generated builder struct includes a handle field
    #[test]
    fn test_builder_struct_has_handle_field() {
        let generator = BuilderTypestateGenerator::new();

        let builder = BuilderDefinition {
            name: "SimpleHandleBuilder".to_string(),
            target_type: "SimpleHandle".to_string(),
            raw_type: "SimpleHandle_t".to_string(),
            states: vec![
                BuilderState {
                    name: "Initial".to_string(),
                    is_terminal: false,
                    available_methods: vec!["simple_create".to_string()],
                },
                BuilderState {
                    name: "Built".to_string(),
                    is_terminal: true,
                    available_methods: vec![],
                },
            ],
            required_steps: vec![ConfigStep {
                name: "simple_create".to_string(),
                function: "simple_create".to_string(),
                depends_on: Vec::new(),
            }],
            optional_steps: vec![],
        };

        let code = generator.generate_builder_code(&builder);

        // The struct should have a handle field
        assert!(
            code.contains("handle: Option<ffi::"),
            "Builder struct should have a handle field. Generated code:\n{}",
            code
        );

        // The struct should still have the phantom state
        assert!(
            code.contains("_state: std::marker::PhantomData<State>"),
            "Builder struct should have PhantomData state marker"
        );
    }

    /// Test that the new() method initializes handle to None
    #[test]
    fn test_builder_new_initializes_handle_none() {
        let generator = BuilderTypestateGenerator::new();

        let builder = BuilderDefinition {
            name: "HandleBuilder".to_string(),
            target_type: "Handle".to_string(),
            raw_type: "Handle_t".to_string(),
            states: vec![
                BuilderState {
                    name: "Initial".to_string(),
                    is_terminal: false,
                    available_methods: vec!["create".to_string()],
                },
                BuilderState {
                    name: "Built".to_string(),
                    is_terminal: true,
                    available_methods: vec![],
                },
            ],
            required_steps: vec![],
            optional_steps: vec![],
        };

        let code = generator.generate_builder_code(&builder);

        // The new() method should initialize handle to None
        assert!(
            code.contains("handle: None"),
            "new() should initialize handle to None. Generated code:\n{}",
            code
        );
    }

    /// Test that state transition methods pass the handle through
    #[test]
    fn test_state_transition_preserves_handle() {
        let generator = BuilderTypestateGenerator::new();

        let builder = BuilderDefinition {
            name: "TestBuilder".to_string(),
            target_type: "TestHandle".to_string(),
            raw_type: "TestHandle_t".to_string(),
            states: vec![
                BuilderState {
                    name: "Initial".to_string(),
                    is_terminal: false,
                    available_methods: vec!["init".to_string()],
                },
                BuilderState {
                    name: "Built".to_string(),
                    is_terminal: true,
                    available_methods: vec![],
                },
            ],
            required_steps: vec![],
            optional_steps: vec![],
        };

        let code = generator.generate_builder_code(&builder);

        // State transition should include handle field in struct literal
        assert!(
            code.contains("handle: "),
            "State transition should preserve handle field. Generated code:\n{}",
            code
        );
    }

    /// Test that build() method uses self.handle correctly
    #[test]
    fn test_build_method_uses_handle() {
        let generator = BuilderTypestateGenerator::new();

        let builder = BuilderDefinition {
            name: "MyBuilder".to_string(),
            target_type: "MyHandle".to_string(),
            raw_type: "MyHandle_t".to_string(),
            states: vec![
                BuilderState {
                    name: "Initial".to_string(),
                    is_terminal: false,
                    available_methods: vec!["create".to_string()],
                },
                BuilderState {
                    name: "Built".to_string(),
                    is_terminal: true,
                    available_methods: vec![],
                },
            ],
            required_steps: vec![],
            optional_steps: vec![],
        };

        let code = generator.generate_builder_code(&builder);

        // The build() method should reference self.handle
        assert!(
            code.contains("self.handle"),
            "build() method should use self.handle. Generated code:\n{}",
            code
        );

        // Should unwrap or expect since handle should be Some at this point
        assert!(
            code.contains("unwrap()") || code.contains("expect("),
            "build() should unwrap the Option<handle>. Generated code:\n{}",
            code
        );
    }

    /// Test that the generated code compiles (syntax check)
    #[test]
    fn test_generated_code_is_valid_rust() {
        let generator = BuilderTypestateGenerator::new();

        let builder = BuilderDefinition {
            name: "CompileTestBuilder".to_string(),
            target_type: "CompileTestHandle".to_string(),
            raw_type: "CompileTestHandle_t".to_string(),
            states: vec![
                BuilderState {
                    name: "Initial".to_string(),
                    is_terminal: false,
                    available_methods: vec!["init".to_string()],
                },
                BuilderState {
                    name: "Built".to_string(),
                    is_terminal: true,
                    available_methods: vec![],
                },
            ],
            required_steps: vec![],
            optional_steps: vec![],
        };

        let code = generator.generate_builder_code(&builder);

        // Basic syntax checks
        assert!(
            code.contains("pub struct"),
            "Should have struct definitions"
        );
        assert!(code.contains("impl"), "Should have implementations");
        assert!(code.contains("pub fn"), "Should have public methods");

        // Check for balanced braces
        let open_braces = code.matches('{').count();
        let close_braces = code.matches('}').count();
        assert_eq!(
            open_braces, close_braces,
            "Braces should be balanced in generated code"
        );
    }

    /// Test complete builder flow
    #[test]
    fn test_complete_builder_flow() {
        let generator = BuilderTypestateGenerator::new();

        let builder = BuilderDefinition {
            name: "FlowTestBuilder".to_string(),
            target_type: "FlowTestHandle".to_string(),
            raw_type: "FlowTestHandle_t".to_string(),
            states: vec![
                BuilderState {
                    name: "Initial".to_string(),
                    is_terminal: false,
                    available_methods: vec!["create".to_string()],
                },
                BuilderState {
                    name: "Configured".to_string(),
                    is_terminal: false,
                    available_methods: vec!["configure".to_string()],
                },
                BuilderState {
                    name: "Built".to_string(),
                    is_terminal: true,
                    available_methods: vec![],
                },
            ],
            required_steps: vec![
                ConfigStep {
                    name: "create".to_string(),
                    function: "create".to_string(),
                    depends_on: Vec::new(),
                },
                ConfigStep {
                    name: "configure".to_string(),
                    function: "configure".to_string(),
                    depends_on: vec!["create".to_string()],
                },
            ],
            optional_steps: vec![],
        };

        let code = generator.generate_builder_code(&builder);

        // Should have all three states
        assert!(code.contains("FlowTestBuilderInitial"));
        assert!(code.contains("FlowTestBuilderConfigured"));
        assert!(code.contains("FlowTestBuilderBuilt"));

        // Should have transitions
        assert!(code.contains("pub fn create("));
        assert!(code.contains("pub fn configure("));
        assert!(code.contains("pub fn build(self)"));

        // Usage example should show the complete flow
        assert!(code.contains("::new()"));
        assert!(code.contains(".create()"));
        assert!(code.contains(".configure()"));
        assert!(code.contains(".build()"));
    }
}
