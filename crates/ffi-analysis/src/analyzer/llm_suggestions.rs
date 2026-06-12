//! LLM suggestions structures for code enhancement
//!
//! These structures capture LLM recommendations based on WrapperInfo analysis

use serde::{Deserialize, Serialize};

/// Complete set of LLM suggestions for a function/method
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmSuggestions {
    /// Function name this applies to
    pub function_name: String,
    
    /// Better naming suggestions
    pub naming_improvements: Vec<NamingImprovement>,
    
    /// Async conversion recommendation
    pub async_recommendation: Option<AsyncRecommendation>,
    
    /// Memory pool recommendation
    pub memory_pool_suggestion: Option<MemoryPoolSuggestion>,
    
    /// Additional safety checks to add
    pub safety_checks: Vec<SafetyCheck>,
    
    /// Enhanced documentation
    pub enhanced_docs: String,
    
    /// Code examples
    pub examples: Vec<CodeExample>,
    
    /// Parameter improvements
    pub parameter_improvements: Vec<ParameterImprovement>,
}

/// Naming improvement suggestion
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NamingImprovement {
    /// What to rename (function, parameter, type)
    pub target: String,
    
    /// Current name
    pub current_name: String,
    
    /// Suggested better name
    pub suggested_name: String,
    
    /// Reasoning for the change
    pub reasoning: String,
    
    /// Confidence (0.0-1.0)
    pub confidence: f32,
}

/// Async conversion recommendation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AsyncRecommendation {
    /// Should convert to async
    pub should_convert: bool,
    
    /// Confidence in recommendation (0.0-1.0)
    pub confidence: f32,
    
    /// Reasoning
    pub reasoning: String,
    
    /// Suggested async function name
    pub suggested_name: String,
    
    /// Example async implementation
    pub example_code: String,
    
    /// Dependencies needed (e.g., "tokio", "async-std")
    pub dependencies: Vec<String>,
}

/// Memory pool suggestion
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryPoolSuggestion {
    /// Type of pool recommended
    pub pool_type: PoolType,
    
    /// Reasoning
    pub reasoning: String,
    
    /// Estimated benefit description
    pub estimated_benefit: String,
    
    /// Implementation approach
    pub implementation_notes: String,
}

/// Type of memory pool
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PoolType {
    /// Fixed-size pool
    Fixed,
    
    /// Growing pool
    Growing,
    
    /// Per-thread pool
    PerThread,
    
    /// Arena allocator
    Arena,
}

/// Safety check recommendation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SafetyCheck {
    /// Parameter to check
    pub parameter: String,
    
    /// Type of check
    pub check_type: SafetyCheckType,
    
    /// Description
    pub description: String,
    
    /// Code snippet for the check
    pub code: String,
}

/// Type of safety check
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SafetyCheckType {
    /// Null pointer check
    NullCheck,
    
    /// Range validation
    RangeCheck,
    
    /// Alignment check
    AlignmentCheck,
    
    /// Size validation
    SizeCheck,
    
    /// State validation
    StateCheck,
}

/// Code example
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeExample {
    /// Example title
    pub title: String,
    
    /// Code snippet
    pub code: String,
    
    /// Explanation
    pub explanation: String,
    
    /// Difficulty level
    pub level: ExampleLevel,
}

/// Example difficulty level
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExampleLevel {
    Basic,
    Intermediate,
    Advanced,
}

/// Parameter improvement suggestion
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParameterImprovement {
    /// Parameter name
    pub parameter_name: String,
    
    /// Better type suggestion
    pub suggested_type: Option<String>,
    
    /// Better name suggestion
    pub suggested_name: Option<String>,
    
    /// Additional validation needed
    pub validation_needed: Vec<String>,
    
    /// Reasoning
    pub reasoning: String,
}

impl Default for LlmSuggestions {
    fn default() -> Self {
        Self {
            function_name: String::new(),
            naming_improvements: Vec::new(),
            async_recommendation: None,
            memory_pool_suggestion: None,
            safety_checks: Vec::new(),
            enhanced_docs: String::new(),
            examples: Vec::new(),
            parameter_improvements: Vec::new(),
        }
    }
}

impl LlmSuggestions {
    /// Create empty suggestions for a function
    pub fn empty(function_name: impl Into<String>) -> Self {
        Self {
            function_name: function_name.into(),
            ..Default::default()
        }
    }
    
    /// Check if there are any suggestions
    pub fn has_suggestions(&self) -> bool {
        !self.naming_improvements.is_empty()
            || self.async_recommendation.is_some()
            || self.memory_pool_suggestion.is_some()
            || !self.safety_checks.is_empty()
            || !self.examples.is_empty()
            || !self.parameter_improvements.is_empty()
    }
    
    /// Get high-confidence naming improvements (>= 80%)
    pub fn high_confidence_naming(&self) -> Vec<&NamingImprovement> {
        self.naming_improvements
            .iter()
            .filter(|n| n.confidence >= 0.8)
            .collect()
    }
    
    /// Should generate async version?
    pub fn should_generate_async(&self) -> bool {
        self.async_recommendation
            .as_ref()
            .map(|r| r.should_convert && r.confidence >= 0.7)
            .unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_suggestions() {
        let suggestions = LlmSuggestions::empty("test_func");
        assert_eq!(suggestions.function_name, "test_func");
        assert!(!suggestions.has_suggestions());
    }

    #[test]
    fn test_high_confidence_naming() {
        let mut suggestions = LlmSuggestions::empty("test");
        suggestions.naming_improvements.push(NamingImprovement {
            target: "function".to_string(),
            current_name: "test".to_string(),
            suggested_name: "better_test".to_string(),
            reasoning: "More descriptive".to_string(),
            confidence: 0.9,
        });
        suggestions.naming_improvements.push(NamingImprovement {
            target: "param".to_string(),
            current_name: "x".to_string(),
            suggested_name: "value".to_string(),
            reasoning: "Clearer".to_string(),
            confidence: 0.5,
        });

        let high_conf = suggestions.high_confidence_naming();
        assert_eq!(high_conf.len(), 1);
        assert_eq!(high_conf[0].suggested_name, "better_test");
    }

    #[test]
    fn test_should_generate_async() {
        let mut suggestions = LlmSuggestions::empty("test");
        assert!(!suggestions.should_generate_async());

        suggestions.async_recommendation = Some(AsyncRecommendation {
            should_convert: true,
            confidence: 0.85,
            reasoning: "Callback pattern".to_string(),
            suggested_name: "test_async".to_string(),
            example_code: String::new(),
            dependencies: vec!["tokio".to_string()],
        });

        assert!(suggestions.should_generate_async());
    }
}
