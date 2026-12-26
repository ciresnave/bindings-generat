//! Search for similar libraries in the database
//!
//! Finds libraries with similar functionality, naming, or API patterns.

use crate::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub struct SearchSimilarTool;

#[derive(Debug, Deserialize)]
struct SearchSimilarParams {
    library_name: String,
    #[serde(default)]
    max_results: Option<usize>,
}

#[derive(Debug, Serialize, Clone)]
struct SimilarLibrary {
    name: String,
    similarity_score: f32,
    reason: String,
}

#[derive(Debug, Serialize)]
struct SearchSimilarResult {
    libraries: Vec<SimilarLibrary>,
    total: usize,
}

impl SearchSimilarTool {
    pub fn new() -> Self {
        Self
    }

    fn calculate_similarity(&self, query: &str, candidate: &str) -> f32 {
        // Simple similarity: character overlap
        let mut score: f32 = 0.0;
        let query_lower = query.to_lowercase();
        let candidate_lower = candidate.to_lowercase();

        if candidate_lower.contains(&query_lower) {
            score = 0.9;
        } else {
            // Count matching characters
            for c in query_lower.chars() {
                if candidate_lower.contains(c) {
                    score += 0.05;
                }
            }
        }

        score.min(1.0)
    }

    fn get_similarity_reason(&self, score: f32) -> String {
        if score > 0.8 {
            "Name match".to_string()
        } else if score > 0.5 {
            "Partial name similarity".to_string()
        } else {
            "Related functionality".to_string()
        }
    }

    fn find_similar_libraries(&self, library_name: &str, max: usize) -> Vec<SimilarLibrary> {
        let all_libraries = vec![
            "cuda",
            "cudnn",
            "curand",
            "cublas",
            "cusparse",
            "cufft",
            "opencl",
            "openmpi",
            "mpich",
            "boost",
            "openssl",
            "mbedtls",
            "zlib",
            "brotli",
            "lz4",
            "zstd",
            "opengl",
            "vulkan",
            "metal",
            "tensorflow",
            "pytorch",
            "onnx",
            "xgboost",
            "scikit-learn",
        ];

        let mut results: Vec<_> = all_libraries
            .iter()
            .filter(|lib| lib != &&library_name.to_lowercase())
            .map(|lib| {
                let score = self.calculate_similarity(library_name, lib);
                SimilarLibrary {
                    name: lib.to_string(),
                    similarity_score: score,
                    reason: self.get_similarity_reason(score),
                }
            })
            .filter(|lib| lib.similarity_score > 0.1)
            .collect();

        // Sort by score descending
        results.sort_by(|a, b| b.similarity_score.partial_cmp(&a.similarity_score).unwrap());
        results.truncate(max);

        results
    }
}

impl Default for SearchSimilarTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for SearchSimilarTool {
    fn name(&self) -> &str {
        "search_similar"
    }

    fn description(&self) -> &str {
        "Find libraries similar to the given library by functionality or naming"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "library_name": {
                    "type": "string",
                    "description": "Library name to search for similar libraries"
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results to return",
                    "default": 10
                }
            },
            "required": ["library_name"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: SearchSimilarParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

        let max = params.max_results.unwrap_or(10);
        let libraries = self.find_similar_libraries(&params.library_name, max);
        let total = libraries.len();

        let result = SearchSimilarResult { libraries, total };

        Ok(serde_json::to_value(result).map_err(|e| ToolError::ExecutionFailed(e.to_string()))?)
    }

    fn examples(&self) -> Vec<crate::trait_def::ToolExample> {
        vec![crate::trait_def::ToolExample {
            description: "Find libraries similar to CUDA".into(),
            input: json!({
                "library_name": "cuda",
                "max_results": Some(5)
            }),
            output: json!({
                "libraries": [],
                "total": 0
            }),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_metadata() {
        let tool = SearchSimilarTool::new();
        assert_eq!(tool.name(), "search_similar");
        assert!(!tool.description().is_empty());
        assert!(!tool.examples().is_empty());
    }

    #[test]
    fn test_calculate_similarity() {
        let tool = SearchSimilarTool::new();
        let score1 = tool.calculate_similarity("cuda", "cuda");
        let score2 = tool.calculate_similarity("cuda", "cudnn");
        assert!(score1 > score2);
        assert!(score1 > 0.8);
    }
}
