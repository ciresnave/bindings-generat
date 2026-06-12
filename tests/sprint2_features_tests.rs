//! Comprehensive tests for new Sprint 2 features

use bindings_generat::discovery::doc_fetcher::*;
use bindings_generat::discovery::runtime_loading::*;
use bindings_generat::generator::traits::*;

#[cfg(test)]
mod doc_fetcher_tests {
    use super::*;

    #[test]
    fn test_documentation_fetcher_creation() {
        let _fetcher = DocumentationFetcher::new();
        // Should create without errors
    }

    #[test]
    fn test_documentation_content_structure() {
        let content = DocumentationContent {
            url: "https://example.com/docs".to_string(),
            title: Some("Test Documentation".to_string()),
            content: "This is test content".to_string(),
            code_examples: vec![],
            related_links: vec![],
        };

        assert_eq!(content.url, "https://example.com/docs");
        assert_eq!(content.title.unwrap(), "Test Documentation");
        assert!(!content.content.is_empty());
    }

    #[test]
    fn test_fetch_documentation_invalid_urls() {
        let fetcher = DocumentationFetcher::new();
        let invalid_urls = vec!["not-a-url".to_string()];

        // Should handle invalid URLs gracefully
        let result = fetcher.fetch_documentation(&invalid_urls);
        // Either error or empty results
        assert!(result.is_err() || result.unwrap().is_empty());
    }

    #[test]
    fn test_fetch_documentation_empty_list() {
        let fetcher = DocumentationFetcher::new();
        let empty_urls: Vec<String> = vec![];

        let result = fetcher.fetch_documentation(&empty_urls);
        assert!(result.is_ok());
        assert!(result.unwrap().is_empty());
    }
}

#[cfg(test)]
mod runtime_loading_tests {
    use super::*;

    #[test]
    fn test_runtime_loading_config_default() {
        let config = RuntimeLoadingConfig::default();

        assert!(config.library_name.is_empty());
        assert!(config.required_symbols.is_empty());
        assert!(config.require_consent);
        assert!(!config.offline_mode);
        assert!(config.search_paths.is_empty());
    }

    #[test]
    fn test_runtime_loading_config_creation() {
        let config = RuntimeLoadingConfig {
            library_name: "test_lib".to_string(),
            required_symbols: vec!["init".to_string(), "cleanup".to_string()],
            require_consent: false,
            offline_mode: true,
            search_paths: vec![],
            expected_version: None,
        };

        assert_eq!(config.library_name, "test_lib");
        assert_eq!(config.required_symbols.len(), 2);
        assert!(!config.require_consent);
        assert!(config.offline_mode);
    }

    #[test]
    fn test_runtime_loader_generator_creation() {
        let config = RuntimeLoadingConfig::default();

        let _generator = RuntimeLoaderGenerator::new(config);
        // Should create successfully
    }

    #[test]
    fn test_generate_loader_empty_symbols() {
        let config = RuntimeLoadingConfig {
            library_name: "empty_lib".to_string(),
            required_symbols: vec![],
            require_consent: true,
            offline_mode: false,
            search_paths: vec![],
            expected_version: None,
        };

        let generator = RuntimeLoaderGenerator::new(config);

        let result = generator.generate_loader();
        assert!(
            result.is_ok(),
            "Should generate loader even with no symbols"
        );

        let code = result.unwrap();
        assert!(!code.is_empty(), "Should generate some loader code");
        assert!(
            code.contains("empty_lib") || code.contains("Library") || code.contains("load"),
            "Generated code should contain loading-related content"
        );
    }

    #[test]
    fn test_generate_loader_with_symbols() {
        let config = RuntimeLoadingConfig {
            library_name: "test_lib".to_string(),
            required_symbols: vec![
                "test_init".to_string(),
                "test_process".to_string(),
                "test_cleanup".to_string(),
            ],
            expected_version: Some("1.0.0".to_string()),
            require_consent: true,
            offline_mode: false,
            search_paths: vec![],
        };

        let generator = RuntimeLoaderGenerator::new(config);

        let result = generator.generate_loader();
        assert!(result.is_ok());

        let code = result.unwrap();
        assert!(!code.is_empty());

        // Verify symbols appear in generated code
        assert!(
            code.contains("test_init") || code.contains("Symbol"),
            "Generated code should reference required symbols"
        );
    }
}

#[cfg(test)]
mod integration_tests {
    use super::*;

    #[test]
    fn test_all_features_can_coexist() {
        // Test that creating all feature components together doesn't conflict

        let _doc_fetcher = DocumentationFetcher::new();
        let _trait_gen = TraitGenerator::new();

        let config = RuntimeLoadingConfig::default();
        let _loader_gen = RuntimeLoaderGenerator::new(config);

        // If we get here without panicking, components can coexist
    }
}
