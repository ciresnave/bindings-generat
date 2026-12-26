//! Code validation with quality metrics and issue detection
//!
//! Evaluates generated Rust code for correctness, safety, idiomatic style,
//! and compilation potential.

use tracing::debug;

pub struct RefinementValidator;

impl RefinementValidator {
    pub fn new() -> Self {
        Self
    }

    /// Validate code and return quality score (0.0-1.0) and list of issues
    pub async fn validate_code(&self, code: &str) -> Result<(f32, Vec<String>), String> {
        let mut issues = Vec::new();
        let mut score = 1.0f32;

        // Check for basic syntax issues
        if code.is_empty() {
            return Ok((0.0, vec!["Code is empty".to_string()]));
        }

        // Check for unsafe blocks
        if code.contains("unsafe") {
            let unsafe_count = code.matches("unsafe").count();
            if unsafe_count > 10 {
                issues.push(format!("Too many unsafe blocks: {}", unsafe_count));
                score -= 0.2;
            }
        }

        // Check for TODO/FIXME comments
        if code.contains("TODO") || code.contains("FIXME") {
            let todo_count = code.matches("TODO").count() + code.matches("FIXME").count();
            issues.push(format!("Found {} TODO/FIXME comments", todo_count));
            score -= 0.1 * (todo_count as f32).min(0.3);
        }

        // Check for unwrap usage
        if code.contains(".unwrap()") {
            let unwrap_count = code.matches(".unwrap()").count();
            if unwrap_count > 5 {
                issues.push(format!("Excessive unwrap() calls: {}", unwrap_count));
                score -= 0.15;
            }
        }

        // Check for panic usage
        if code.contains("panic!") {
            issues
                .push("Found panic!() macro calls - should use Result/Error handling".to_string());
            score -= 0.25;
        }

        // Check for proper documentation
        let doc_comments = code.matches("///").count() + code.matches("//!").count();
        if code.lines().count() > 20 && doc_comments == 0 {
            issues.push("Missing documentation comments".to_string());
            score -= 0.1;
        }

        // Check for proper error handling
        if code.contains("fn ") && !code.contains("Result") && code.lines().count() > 50 {
            issues.push("Consider using Result types for error handling".to_string());
            score -= 0.05;
        }

        score = score.clamp(0.0, 1.0);
        debug!("Validation score: {:.2}, {} issues", score, issues.len());

        Ok((score, issues))
    }

    /// Check specific patterns in code
    pub async fn check_pattern(
        &self,
        code: &str,
        pattern: &str,
    ) -> Result<(usize, Vec<usize>), String> {
        let count = code.matches(pattern).count();
        let mut positions = Vec::new();

        for (line_num, line) in code.lines().enumerate() {
            if line.contains(pattern) {
                positions.push(line_num);
            }
        }

        Ok((count, positions))
    }

    /// Calculate comprehensive quality metrics
    pub async fn calculate_metrics(&self, code: &str) -> Result<CodeMetrics, String> {
        let lines = code.lines().count();
        let (quality_score, _) = self.validate_code(code).await?;

        let unsafe_count = code.matches("unsafe").count();
        let functions = code.matches("fn ").count();
        let structs = code.matches("struct ").count();
        let traits = code.matches("trait ").count();
        let impls = code.matches("impl ").count();

        let (result_count, _) = self.check_pattern(code, "Result<").await?;
        let (option_count, _) = self.check_pattern(code, "Option<").await?;

        Ok(CodeMetrics {
            total_lines: lines,
            quality_score,
            function_count: functions,
            struct_count: structs,
            trait_count: traits,
            impl_count: impls,
            unsafe_blocks: unsafe_count,
            result_types: result_count,
            option_types: option_count,
        })
    }
}

impl Default for RefinementValidator {
    fn default() -> Self {
        Self::new()
    }
}

/// Code quality metrics
#[derive(Debug, Clone)]
pub struct CodeMetrics {
    pub total_lines: usize,
    pub quality_score: f32,
    pub function_count: usize,
    pub struct_count: usize,
    pub trait_count: usize,
    pub impl_count: usize,
    pub unsafe_blocks: usize,
    pub result_types: usize,
    pub option_types: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_validator_creation() {
        let _validator = RefinementValidator::new();
    }

    #[tokio::test]
    async fn test_validate_empty_code() {
        let validator = RefinementValidator::new();
        let (score, issues) = validator.validate_code("").await.unwrap();
        assert_eq!(score, 0.0);
        assert!(!issues.is_empty());
    }

    #[tokio::test]
    async fn test_validate_good_code() {
        let validator = RefinementValidator::new();
        let code =
            "/// This is documented\nfn add(a: i32, b: i32) -> Result<i32, String> { Ok(a + b) }";
        let (score, _issues) = validator.validate_code(code).await.unwrap();
        assert!(score > 0.5);
    }

    #[tokio::test]
    async fn test_check_pattern() {
        let validator = RefinementValidator::new();
        let code = "fn foo() {}\nfn bar() {}";
        let (count, _positions) = validator.check_pattern(code, "fn ").await.unwrap();
        assert_eq!(count, 2);
    }

    #[tokio::test]
    async fn test_calculate_metrics() {
        let validator = RefinementValidator::new();
        let code = "fn test() { let x = 42; }";
        let metrics = validator.calculate_metrics(code).await.unwrap();
        assert!(metrics.total_lines > 0);
    }
}
