//! LLM client implementation for AI-powered code generation
//!
//! Supports multiple LLM providers (Anthropic Claude, OpenAI GPT-4)

use anyhow::{Context, Result};
use reqwest::Client;
use serde::Deserialize;
use serde_json::json;
use std::time::Duration;
use tracing::{debug, warn};

/// LLM provider configuration
#[derive(Debug, Clone)]
pub enum LlmProvider {
    /// Anthropic Claude (recommended)
    Anthropic {
        api_key: String,
        model: String, // e.g., "claude-3-5-sonnet-20241022"
    },
    /// OpenAI GPT-4
    OpenAI {
        api_key: String,
        model: String, // e.g., "gpt-4-turbo"
    },
    /// Mock provider for testing (returns empty/placeholder responses)
    Mock,
}

impl Default for LlmProvider {
    fn default() -> Self {
        Self::Mock
    }
}

/// LLM client for making API requests
pub struct LlmClient {
    provider: LlmProvider,
    client: Client,
    max_tokens: u32,
    temperature: f32,
    request_count: std::sync::Arc<std::sync::Mutex<usize>>,
}

impl LlmClient {
    /// Create a new LLM client
    pub fn new(provider: LlmProvider) -> Self {
        Self {
            provider,
            client: Client::builder()
                .timeout(Duration::from_secs(60))
                .build()
                .expect("Failed to create HTTP client"),
            max_tokens: 4096,
            temperature: 0.3, // Lower temperature for more deterministic output
            request_count: std::sync::Arc::new(std::sync::Mutex::new(0)),
        }
    }

    /// Set maximum tokens for responses
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = max_tokens;
        self
    }

    /// Set temperature for response diversity
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = temperature;
        self
    }

    /// Query the LLM with a prompt
    pub async fn query(&self, prompt: &str) -> Result<String> {
        // Increment request count
        {
            let mut count = self.request_count.lock().unwrap();
            *count += 1;
            debug!("LLM request #{}: {} chars", *count, prompt.len());
        }

        match &self.provider {
            LlmProvider::Anthropic { api_key, model } => {
                self.query_anthropic(api_key, model, prompt).await
            }
            LlmProvider::OpenAI { api_key, model } => {
                self.query_openai(api_key, model, prompt).await
            }
            LlmProvider::Mock => Ok(self.mock_response(prompt)),
        }
    }

    /// Query Anthropic's Claude API
    async fn query_anthropic(&self, api_key: &str, model: &str, prompt: &str) -> Result<String> {
        let response = self
            .client
            .post("https://api.anthropic.com/v1/messages")
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json")
            .json(&json!({
                "model": model,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "messages": [{
                    "role": "user",
                    "content": prompt
                }]
            }))
            .send()
            .await
            .context("Failed to send request to Anthropic API")?;

        let status = response.status();
        let body = response.text().await?;

        if !status.is_success() {
            warn!("Anthropic API error {}: {}", status, body);
            anyhow::bail!("Anthropic API returned error: {}", status);
        }

        let data: AnthropicResponse =
            serde_json::from_str(&body).context("Failed to parse Anthropic response")?;

        data.content
            .first()
            .and_then(|c| c.text.clone())
            .ok_or_else(|| anyhow::anyhow!("No content in Anthropic response"))
    }

    /// Query OpenAI's GPT-4 API
    async fn query_openai(&self, api_key: &str, model: &str, prompt: &str) -> Result<String> {
        let response = self
            .client
            .post("https://api.openai.com/v1/chat/completions")
            .header("Authorization", format!("Bearer {}", api_key))
            .header("content-type", "application/json")
            .json(&json!({
                "model": model,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "messages": [{
                    "role": "user",
                    "content": prompt
                }]
            }))
            .send()
            .await
            .context("Failed to send request to OpenAI API")?;

        let status = response.status();
        let body = response.text().await?;

        if !status.is_success() {
            warn!("OpenAI API error {}: {}", status, body);
            anyhow::bail!("OpenAI API returned error: {}", status);
        }

        let data: OpenAIResponse =
            serde_json::from_str(&body).context("Failed to parse OpenAI response")?;

        data.choices
            .first()
            .and_then(|c| c.message.content.clone())
            .ok_or_else(|| anyhow::anyhow!("No content in OpenAI response"))
    }

    /// Mock response for testing
    fn mock_response(&self, prompt: &str) -> String {
        if prompt.contains("async") {
            json!({
                "async_recommendation": {
                    "should_convert": true,
                    "confidence": 0.85,
                    "reasoning": "Callback pattern detected with high confidence"
                }
            })
            .to_string()
        } else {
            "{}".to_string()
        }
    }

    /// Get total request count
    pub fn request_count(&self) -> usize {
        *self.request_count.lock().unwrap()
    }
}

#[derive(Debug, Deserialize)]
struct AnthropicResponse {
    content: Vec<AnthropicContent>,
}

#[derive(Debug, Deserialize)]
struct AnthropicContent {
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAIResponse {
    choices: Vec<OpenAIChoice>,
}

#[derive(Debug, Deserialize)]
struct OpenAIChoice {
    message: OpenAIMessage,
}

#[derive(Debug, Deserialize)]
struct OpenAIMessage {
    content: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_mock_client() {
        let client = LlmClient::new(LlmProvider::Mock);
        let response = client.query("test async pattern").await.unwrap();
        assert!(response.contains("async_recommendation"));
    }

    #[test]
    fn test_client_configuration() {
        let client = LlmClient::new(LlmProvider::Mock)
            .with_max_tokens(2048)
            .with_temperature(0.5);

        assert_eq!(client.max_tokens, 2048);
        assert_eq!(client.temperature, 0.5);
    }
}
