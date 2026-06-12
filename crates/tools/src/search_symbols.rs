//! Search for symbols in the library database

use crate::trait_def::{Tool, ToolError, ToolResult};
use async_trait::async_trait;
use library_db::LibraryDb;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub struct SearchSymbolsTool {
    db: LibraryDb,
}

#[derive(Debug, Deserialize)]
struct SearchSymbolsParams {
    query: String,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Serialize)]
struct SearchSymbolsResult {
    matches: Vec<MatchedLibrary>,
    total_symbols: usize,
}

#[derive(Debug, Serialize)]
struct MatchedLibrary {
    name: String,
    description: Option<String>,
    matched_symbols: Vec<String>,
    confidence: f64,
}

impl SearchSymbolsTool {
    pub fn new() -> Self {
        // Try to load default database, fallback to empty
        let db = LibraryDb::load_from_file("library_db.json")
            .unwrap_or_else(|_| LibraryDb { entries: Vec::new() });
        Self { db }
    }
}

impl Default for SearchSymbolsTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for SearchSymbolsTool {
    fn name(&self) -> &str {
        "search_symbols"
    }
    
    fn description(&self) -> &str {
        "Search the library database for symbols (function names, types, etc.). \
         Returns matching libraries and their metadata. Use this to identify which \
         library a set of symbols belongs to."
    }
    
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Symbol name or pattern to search for (e.g., 'cudnnCreate', 'SDL_', 'glVertex')"
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results to return (default: 10)",
                    "default": 10
                }
            },
            "required": ["query"]
        })
    }
    
    async fn execute(&self, params: Value) -> ToolResult<Value> {
        let params: SearchSymbolsParams = serde_json::from_value(params)
            .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;
        
        // Search the database
        let symbols = vec![params.query.clone()];
        let matches = self.db.suggest_libraries_for_symbols(&symbols);
        
        let limit = params.limit.unwrap_or(10);
        
        // Convert to result format
        let matched_libraries: Vec<MatchedLibrary> = matches
            .into_iter()
            .take(limit)
            .map(|(entry, matched)| {
                MatchedLibrary {
                    name: entry.name.clone(),
                    description: entry.description.clone(),
                    matched_symbols: matched.clone(),
                    confidence: (matched.len() as f64 / symbols.len() as f64).min(1.0),
                }
            })
            .collect();
        
        let result = SearchSymbolsResult {
            total_symbols: matched_libraries.iter().map(|m| m.matched_symbols.len()).sum(),
            matches: matched_libraries,
        };
        
        Ok(serde_json::to_value(result)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[tokio::test]
    async fn test_search_symbols() {
        let tool = SearchSymbolsTool::new();
        
        let params = json!({
            "query": "cudnn",
            "limit": 5
        });
        
        let result = tool.execute(params).await;
        assert!(result.is_ok());
    }
}
