//! Configuration for LLM-enhanced code generation

use serde::{Deserialize, Serialize};

/// LLM enhancement configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmConfig {
    /// Enable LLM enhancements
    pub enabled: bool,
    
    /// LLM provider ("anthropic", "openai", or "mock")
    pub provider: String,
    
    /// Model name (e.g., "claude-3-5-sonnet-20241022", "gpt-4-turbo")
    pub model: String,
    
    /// API key (can be environment variable name)
    pub api_key_env: String,
    
    /// Maximum tokens per request
    pub max_tokens: u32,
    
    /// Temperature (0.0-1.0, lower = more deterministic)
    pub temperature: f32,
    
    /// Feature flags for what to enhance
    pub features: LlmFeatures,
    
    /// Confidence thresholds
    pub thresholds: LlmThresholds,
}

/// LLM feature flags
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmFeatures {
    /// Generate async wrappers for callback patterns
    pub async_conversion: bool,
    
    /// Suggest memory pool implementations
    pub memory_pool_suggestions: bool,
    
    /// Improve naming
    pub naming_improvements: bool,
    
    /// Enhance documentation
    pub documentation_enhancement: bool,
    
    /// Add safety checks
    pub safety_checks: bool,
}

/// LLM confidence thresholds
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmThresholds {
    /// Minimum confidence to convert to async (0.0-1.0)
    pub async_confidence_min: f32,
    
    /// Minimum confidence to apply naming suggestions (0.0-1.0)
    pub naming_confidence_min: f32,
    
    /// Minimum confidence to add safety checks (0.0-1.0)
    pub safety_check_confidence_min: f32,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            enabled: false, // Disabled by default
            provider: "mock".to_string(),
            model: "claude-3-5-sonnet-20241022".to_string(),
            api_key_env: "ANTHROPIC_API_KEY".to_string(),
            max_tokens: 4096,
            temperature: 0.3,
            features: LlmFeatures::default(),
            thresholds: LlmThresholds::default(),
        }
    }
}

impl Default for LlmFeatures {
    fn default() -> Self {
        Self {
            async_conversion: true,
            memory_pool_suggestions: true,
            naming_improvements: true,
            documentation_enhancement: true,
            safety_checks: true,
        }
    }
}

impl Default for LlmThresholds {
    fn default() -> Self {
        Self {
            async_confidence_min: 0.7,
            naming_confidence_min: 0.8,
            safety_check_confidence_min: 0.75,
        }
    }
}

impl LlmConfig {
    /// Load from TOML file
    pub fn from_toml_file(path: &std::path::Path) -> anyhow::Result<Self> {
        let contents = std::fs::read_to_string(path)?;
        let config: Self = toml::from_str(&contents)?;
        Ok(config)
    }
    
    /// Load from environment or use defaults
    pub fn from_env() -> Self {
        let mut config = Self::default();
        
        // Check if LLM is enabled via environment
        if let Ok(enabled) = std::env::var("LLM_ENABLED") {
            config.enabled = enabled.to_lowercase() == "true" || enabled == "1";
        }
        
        // Check for API key
        if let Ok(key) = std::env::var(&config.api_key_env) {
            if !key.is_empty() {
                config.enabled = true; // Auto-enable if API key is present
            }
        }
        
        config
    }
    
    /// Create config for testing (mock provider)
    pub fn mock() -> Self {
        Self {
            enabled: true,
            provider: "mock".to_string(),
            ..Default::default()
        }
    }
    
    /// Create config for Anthropic Claude
    pub fn anthropic(api_key_env: impl Into<String>) -> Self {
        Self {
            enabled: true,
            provider: "anthropic".to_string(),
            model: "claude-3-5-sonnet-20241022".to_string(),
            api_key_env: api_key_env.into(),
            ..Default::default()
        }
    }
    
    /// Create config for OpenAI GPT-4
    pub fn openai(api_key_env: impl Into<String>) -> Self {
        Self {
            enabled: true,
            provider: "openai".to_string(),
            model: "gpt-4-turbo".to_string(),
            api_key_env: api_key_env.into(),
            ..Default::default()
        }
    }
    
    /// Generate example configuration file
    pub fn example_toml() -> String {
        r#"# LLM Enhancement Configuration for bindings-generat

[llm]
# Enable LLM-powered enhancements
enabled = true

# Provider: "anthropic", "openai", or "mock"
provider = "anthropic"

# Model to use
model = "claude-3-5-sonnet-20241022"

# Environment variable containing API key
api_key_env = "ANTHROPIC_API_KEY"

# Maximum tokens per request
max_tokens = 4096

# Temperature (0.0-1.0, lower = more deterministic)
temperature = 0.3

[llm.features]
# Generate async wrappers for callback patterns
async_conversion = true

# Suggest memory pool implementations
memory_pool_suggestions = true

# Improve naming
naming_improvements = true

# Enhance documentation
documentation_enhancement = true

# Add safety checks
safety_checks = true

[llm.thresholds]
# Only convert to async if confidence >= 70%
async_confidence_min = 0.7

# Only rename if confidence >= 80%
naming_confidence_min = 0.8

# Only add safety checks if confidence >= 75%
safety_check_confidence_min = 0.75
"#.to_string()
    }
}
