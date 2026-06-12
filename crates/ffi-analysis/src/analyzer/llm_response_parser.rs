//! Parse JSON responses from LLM into structured suggestions

use crate::analyzer::llm_suggestions::*;
use serde_json::Value;

/// Grouped LLM suggestions for multiple functions
#[derive(Debug, Clone, Default)]
pub struct GroupedLlmSuggestions {
    pub async_recommendations: Vec<AsyncRecommendation>,
    pub memory_pool_suggestions: Vec<MemoryPoolSuggestion>,
    pub naming_improvements: Vec<NamingImprovement>,
    pub safety_concerns: Vec<SafetyConcern>,
    pub abstraction_opportunities: Vec<AbstractionOpportunity>,
}

/// Safety concern identified by LLM
#[derive(Debug, Clone)]
pub struct SafetyConcern {
    pub function_name: String,
    pub concern: String,
    pub severity: String,
    pub mitigation: Option<String>,
}

/// Abstraction opportunity
#[derive(Debug, Clone)]
pub struct AbstractionOpportunity {
    pub name: String,
    pub combines: Vec<String>,
    pub description: String,
    pub benefits: String,
    pub confidence: f32,
}

impl GroupedLlmSuggestions {
    pub fn has_suggestions(&self) -> bool {
        !self.async_recommendations.is_empty()
            || !self.memory_pool_suggestions.is_empty()
            || !self.naming_improvements.is_empty()
            || !self.safety_concerns.is_empty()
            || !self.abstraction_opportunities.is_empty()
    }

    pub fn high_confidence_naming(&self) -> Vec<&NamingImprovement> {
        self.naming_improvements
            .iter()
            .filter(|n| n.confidence >= 0.8)
            .collect()
    }

    pub fn should_generate_async(&self, threshold: f32) -> bool {
        self.async_recommendations
            .iter()
            .any(|r| r.should_convert && r.confidence >= threshold)
    }
}

/// Additional async recommendation structure for grouped suggestions
#[derive(Debug, Clone)]
pub struct AsyncRecommendation {
    pub function_name: String,
    pub reason: String,
    pub pattern_detected: String,
    pub confidence: f32,
    pub implementation_notes: Option<String>,
    pub should_convert: bool,
}

/// Additional memory pool suggestion structure
#[derive(Debug, Clone)]
pub struct MemoryPoolSuggestion {
    pub functions: Vec<String>,
    pub allocation_pattern: String,
    pub estimated_benefit: String,
    pub confidence: f32,
}

/// Parse LLM JSON response into structured suggestions
pub fn parse_llm_response(json_response: &str) -> Result<GroupedLlmSuggestions, String> {
    let value: Value =
        serde_json::from_str(json_response).map_err(|e| format!("Failed to parse JSON: {}", e))?;

    Ok(GroupedLlmSuggestions {
        async_recommendations: parse_async_recommendations(&value)?,
        memory_pool_suggestions: parse_memory_pool_suggestions(&value)?,
        naming_improvements: parse_naming_improvements(&value)?,
        safety_concerns: parse_safety_concerns(&value)?,
        abstraction_opportunities: parse_abstraction_opportunities(&value)?,
    })
}

fn parse_async_recommendations(value: &Value) -> Result<Vec<AsyncRecommendation>, String> {
    let mut recommendations = Vec::new();

    if let Some(async_array) = value
        .get("async_recommendations")
        .and_then(|v| v.as_array())
    {
        for item in async_array {
            recommendations.push(AsyncRecommendation {
                function_name: item
                    .get("function_name")
                    .and_then(|v| v.as_str())
                    .ok_or("Missing function_name")?
                    .to_string(),
                reason: item
                    .get("reason")
                    .and_then(|v| v.as_str())
                    .ok_or("Missing reason")?
                    .to_string(),
                pattern_detected: item
                    .get("pattern_detected")
                    .and_then(|v| v.as_str())
                    .ok_or("Missing pattern_detected")?
                    .to_string(),
                confidence: item
                    .get("confidence")
                    .and_then(|v| v.as_f64())
                    .ok_or("Missing confidence")? as f32,
                implementation_notes: item
                    .get("implementation_notes")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                should_convert: item
                    .get("should_convert")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true), // Default to true if not specified
            });
        }
    }

    Ok(recommendations)
}

fn parse_memory_pool_suggestions(value: &Value) -> Result<Vec<MemoryPoolSuggestion>, String> {
    let mut suggestions = Vec::new();

    if let Some(pool_array) = value
        .get("memory_pool_suggestions")
        .and_then(|v| v.as_array())
    {
        for item in pool_array {
            let functions = item
                .get("functions")
                .and_then(|v| v.as_array())
                .ok_or("Missing functions")?
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect();

            suggestions.push(MemoryPoolSuggestion {
                functions,
                allocation_pattern: item
                    .get("allocation_pattern")
                    .and_then(|v| v.as_str())
                    .ok_or("Missing allocation_pattern")?
                    .to_string(),
                estimated_benefit: item
                    .get("estimated_benefit")
                    .and_then(|v| v.as_str())
                    .ok_or("Missing estimated_benefit")?
                    .to_string(),
                confidence: item
                    .get("confidence")
                    .and_then(|v| v.as_f64())
                    .ok_or("Missing confidence")? as f32,
            });
        }
    }

    Ok(suggestions)
}

fn parse_naming_improvements(value: &Value) -> Result<Vec<NamingImprovement>, String> {
    let mut improvements = Vec::new();

    if let Some(naming_array) = value.get("naming_improvements").and_then(|v| v.as_array()) {
        for item in naming_array {
            improvements.push(NamingImprovement {
                target: item
                    .get("target")
                    .and_then(|v| v.as_str())
                    .unwrap_or("function")
                    .to_string(),
                current_name: item
                    .get("original_name")
                    .or_else(|| item.get("current_name"))
                    .and_then(|v| v.as_str())
                    .ok_or("Missing original_name/current_name")?
                    .to_string(),
                suggested_name: item
                    .get("suggested_name")
                    .and_then(|v| v.as_str())
                    .ok_or("Missing suggested_name")?
                    .to_string(),
                reasoning: item
                    .get("rationale")
                    .or_else(|| item.get("reasoning"))
                    .and_then(|v| v.as_str())
                    .ok_or("Missing rationale/reasoning")?
                    .to_string(),
                confidence: item
                    .get("confidence")
                    .and_then(|v| v.as_f64())
                    .ok_or("Missing confidence")? as f32,
            });
        }
    }

    Ok(improvements)
}

fn parse_safety_concerns(value: &Value) -> Result<Vec<SafetyConcern>, String> {
    let mut concerns = Vec::new();

    if let Some(safety_array) = value.get("safety_concerns").and_then(|v| v.as_array()) {
        for item in safety_array {
            concerns.push(SafetyConcern {
                function_name: item
                    .get("function_name")
                    .and_then(|v| v.as_str())
                    .ok_or("Missing function_name")?
                    .to_string(),
                concern: item
                    .get("concern")
                    .and_then(|v| v.as_str())
                    .ok_or("Missing concern")?
                    .to_string(),
                severity: item
                    .get("severity")
                    .and_then(|v| v.as_str())
                    .ok_or("Missing severity")?
                    .to_string(),
                mitigation: item
                    .get("mitigation")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
            });
        }
    }

    Ok(concerns)
}

fn parse_abstraction_opportunities(value: &Value) -> Result<Vec<AbstractionOpportunity>, String> {
    let mut opportunities = Vec::new();

    if let Some(abstraction_array) = value
        .get("abstraction_opportunities")
        .and_then(|v| v.as_array())
    {
        for item in abstraction_array {
            let combines = item
                .get("combines")
                .and_then(|v| v.as_array())
                .ok_or("Missing combines")?
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect();

            opportunities.push(AbstractionOpportunity {
                name: item
                    .get("name")
                    .and_then(|v| v.as_str())
                    .ok_or("Missing name")?
                    .to_string(),
                combines,
                description: item
                    .get("description")
                    .and_then(|v| v.as_str())
                    .ok_or("Missing description")?
                    .to_string(),
                benefits: item
                    .get("benefits")
                    .and_then(|v| v.as_str())
                    .ok_or("Missing benefits")?
                    .to_string(),
                confidence: item
                    .get("confidence")
                    .and_then(|v| v.as_f64())
                    .ok_or("Missing confidence")? as f32,
            });
        }
    }

    Ok(opportunities)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_complete_response() {
        let json = r#"{
            "async_recommendations": [
                {
                    "function_name": "cudnnConvolutionForward",
                    "reason": "Long-running GPU operation suitable for async",
                    "pattern_detected": "LongRunning",
                    "confidence": 0.85,
                    "should_convert": true,
                    "implementation_notes": "Use tokio::task::spawn_blocking"
                }
            ],
            "memory_pool_suggestions": [
                {
                    "functions": ["cudnnCreate", "cudnnCreateTensor"],
                    "allocation_pattern": "Frequent small allocations",
                    "estimated_benefit": "30% reduction in allocation overhead",
                    "confidence": 0.75
                }
            ],
            "naming_improvements": [
                {
                    "current_name": "cudnn_create",
                    "suggested_name": "new",
                    "reasoning": "Rust convention for constructors",
                    "confidence": 0.95
                }
            ],
            "safety_concerns": [
                {
                    "function_name": "cudnnGetConvolutionForwardWorkspaceSize",
                    "concern": "Output pointer may be null",
                    "severity": "High",
                    "mitigation": "Add null check before dereferencing"
                }
            ],
            "abstraction_opportunities": [
                {
                    "name": "ConvolutionBuilder",
                    "combines": ["cudnnSetConvolution2dDescriptor", "cudnnGetConvolutionForwardAlgorithm"],
                    "description": "Builder pattern for convolution configuration",
                    "benefits": "Type-safe configuration, better ergonomics",
                    "confidence": 0.80
                }
            ]
        }"#;

        let result = parse_llm_response(json).unwrap();

        assert_eq!(result.async_recommendations.len(), 1);
        assert_eq!(
            result.async_recommendations[0].function_name,
            "cudnnConvolutionForward"
        );
        assert_eq!(result.async_recommendations[0].confidence, 0.85);

        assert_eq!(result.memory_pool_suggestions.len(), 1);
        assert_eq!(result.memory_pool_suggestions[0].functions.len(), 2);

        assert_eq!(result.naming_improvements.len(), 1);
        assert_eq!(result.naming_improvements[0].suggested_name, "new");

        assert_eq!(result.safety_concerns.len(), 1);
        assert_eq!(result.safety_concerns[0].severity, "High");

        assert_eq!(result.abstraction_opportunities.len(), 1);
        assert_eq!(
            result.abstraction_opportunities[0].name,
            "ConvolutionBuilder"
        );
    }

    #[test]
    fn test_parse_empty_response() {
        let json = r#"{
            "async_recommendations": [],
            "memory_pool_suggestions": [],
            "naming_improvements": [],
            "safety_concerns": [],
            "abstraction_opportunities": []
        }"#;

        let result = parse_llm_response(json).unwrap();
        assert_eq!(result.async_recommendations.len(), 0);
        assert!(!result.has_suggestions());
    }

    #[test]
    fn test_parse_partial_response() {
        let json = r#"{
            "naming_improvements": [
                {
                    "current_name": "old_name",
                    "suggested_name": "new_name",
                    "reasoning": "Better convention",
                    "confidence": 0.90
                }
            ]
        }"#;

        let result = parse_llm_response(json).unwrap();
        assert_eq!(result.naming_improvements.len(), 1);
        assert_eq!(result.async_recommendations.len(), 0);
    }

    #[test]
    fn test_parse_invalid_json() {
        let json = "not valid json";
        let result = parse_llm_response(json);
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_missing_required_field() {
        let json = r#"{
            "async_recommendations": [
                {
                    "function_name": "test_func"
                }
            ]
        }"#;

        let result = parse_llm_response(json);
        assert!(result.is_err());
    }
}
