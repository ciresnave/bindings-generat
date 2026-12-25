//! Pattern extraction from successful bindings
//!
//! Analyzes code to identify successful patterns that can be reused
//! in future binding generations.

use super::{LearnedPattern, PatternType};
use tracing::debug;

pub struct PatternExtractor;

impl PatternExtractor {
    pub fn new() -> Self {
        Self
    }

    /// Extract patterns from successful code
    pub async fn extract_patterns(&self, code: &str) -> Result<Vec<LearnedPattern>, String> {
        let mut patterns = Vec::new();

        // Safe wrapper patterns
        if code.contains("impl") && code.contains("fn ") {
            patterns.push(LearnedPattern {
                name: "safe_wrapper_impl".to_string(),
                pattern_type: PatternType::SafeWrapper,
                confidence: self.calculate_confidence(code, "impl"),
                frequency: code.matches("impl ").count(),
                examples: self.extract_examples(code, "impl"),
                effectiveness_score: 0.85,
            });
        }

        // Error handling patterns
        if code.contains("Result<") {
            patterns.push(LearnedPattern {
                name: "result_error_handling".to_string(),
                pattern_type: PatternType::ErrorHandling,
                confidence: self.calculate_confidence(code, "Result<"),
                frequency: code.matches("Result<").count(),
                examples: self.extract_examples(code, "Result<"),
                effectiveness_score: 0.9,
            });
        }

        // RAII patterns (Drop implementation)
        if code.contains("impl Drop") {
            patterns.push(LearnedPattern {
                name: "raii_drop_impl".to_string(),
                pattern_type: PatternType::RaiiPair,
                confidence: 0.95,
                frequency: 1,
                examples: self.extract_examples(code, "impl Drop"),
                effectiveness_score: 0.95,
            });
        }

        // Module organization patterns
        if code.contains("mod ") && code.contains("pub use") {
            patterns.push(LearnedPattern {
                name: "organized_modules".to_string(),
                pattern_type: PatternType::ModuleOrganization,
                confidence: 0.8,
                frequency: code.matches("mod ").count(),
                examples: self.extract_examples(code, "mod "),
                effectiveness_score: 0.8,
            });
        }

        // Documentation patterns
        if code.contains("///") || code.contains("//!") {
            let doc_count = code.matches("///").count() + code.matches("//!").count();
            patterns.push(LearnedPattern {
                name: "comprehensive_docs".to_string(),
                pattern_type: PatternType::Documentation,
                confidence: self.calculate_confidence(code, "///"),
                frequency: doc_count,
                examples: self.extract_examples(code, "///"),
                effectiveness_score: 0.85,
            });
        }

        // Testing patterns
        if code.contains("#[test]") || code.contains("#[tokio::test]") {
            patterns.push(LearnedPattern {
                name: "test_coverage".to_string(),
                pattern_type: PatternType::Testing,
                confidence: 0.85,
                frequency: code.matches("#[test]").count() + code.matches("#[tokio::test]").count(),
                examples: self.extract_examples(code, "#[test]"),
                effectiveness_score: 0.8,
            });
        }

        // Naming convention patterns
        if code.contains("pub fn new(") {
            patterns.push(LearnedPattern {
                name: "constructor_pattern".to_string(),
                pattern_type: PatternType::NamingConvention,
                confidence: 0.9,
                frequency: code.matches("pub fn new(").count(),
                examples: self.extract_examples(code, "pub fn new("),
                effectiveness_score: 0.9,
            });
        }

        // Design patterns
        if code.contains("Builder") {
            patterns.push(LearnedPattern {
                name: "builder_pattern".to_string(),
                pattern_type: PatternType::DesignPattern,
                confidence: 0.85,
                frequency: code.matches("Builder").count(),
                examples: self.extract_examples(code, "Builder"),
                effectiveness_score: 0.85,
            });
        }

        debug!("Extracted {} patterns from code", patterns.len());
        Ok(patterns)
    }

    /// Identify anti-patterns (things that failed)
    pub async fn identify_anti_patterns(
        &self,
        code: &str,
        error: &str,
    ) -> Result<Vec<String>, String> {
        let mut issues = Vec::new();

        if error.contains("unsafe") && code.contains("unsafe") {
            issues.push("excessive_unsafe".to_string());
        }

        if error.contains("unwrap") && code.contains(".unwrap()") {
            issues.push("unwrap_panics".to_string());
        }

        if error.contains("panic") && code.contains("panic!") {
            issues.push("panic_usage".to_string());
        }

        if error.contains("borrow") || error.contains("lifetime") {
            issues.push("lifetime_issues".to_string());
        }

        if error.contains("trait") {
            issues.push("trait_impl_issues".to_string());
        }

        debug!("Identified {} anti-patterns", issues.len());
        Ok(issues)
    }

    /// Calculate confidence score based on code patterns
    fn calculate_confidence(&self, code: &str, pattern: &str) -> f32 {
        let occurrences = code.matches(pattern).count() as f32;
        let base_score = (occurrences / (occurrences + 1.0)).min(0.99); // Asymptotic to 0.99
        (base_score * 0.5 + 0.5).min(1.0) // Scale to 0.5-1.0 range
    }

    /// Extract example code snippets for a pattern
    fn extract_examples(&self, code: &str, pattern: &str) -> Vec<String> {
        let mut examples = Vec::new();

        for line in code.lines() {
            if line.contains(pattern) {
                // Get some context around the pattern
                let trimmed = line.trim().to_string();
                if !trimmed.is_empty() && examples.len() < 3 {
                    examples.push(trimmed);
                }
            }
        }

        examples
    }
}

impl Default for PatternExtractor {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extractor_creation() {
        let _extractor = PatternExtractor::new();
    }

    #[tokio::test]
    async fn test_extract_patterns_empty() {
        let extractor = PatternExtractor::new();
        let patterns = extractor.extract_patterns("").await.unwrap();
        assert_eq!(patterns.len(), 0);
    }

    #[tokio::test]
    async fn test_extract_impl_pattern() {
        let extractor = PatternExtractor::new();
        let code = "impl MyStruct { fn test() {} }";
        let patterns = extractor.extract_patterns(code).await.unwrap();
        assert!(!patterns.is_empty());
        assert!(
            patterns
                .iter()
                .any(|p| p.pattern_type == PatternType::SafeWrapper)
        );
    }

    #[tokio::test]
    async fn test_extract_result_pattern() {
        let extractor = PatternExtractor::new();
        let code = "fn test() -> Result<i32, String> { Ok(42) }";
        let patterns = extractor.extract_patterns(code).await.unwrap();
        assert!(
            patterns
                .iter()
                .any(|p| p.pattern_type == PatternType::ErrorHandling)
        );
    }

    #[tokio::test]
    async fn test_identify_anti_patterns() {
        let extractor = PatternExtractor::new();
        let issues = extractor
            .identify_anti_patterns("unsafe { panic!(); }", "unsafe block error")
            .await
            .unwrap();
        assert!(!issues.is_empty());
    }
}
