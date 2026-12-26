use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tracing::{debug, error, info, warn};

use super::cache::Cache;

/// Ollama API endpoint
const OLLAMA_BASE_URL: &str = "http://localhost:11434";

/// Ollama generate request
#[derive(Debug, Serialize)]
struct GenerateRequest {
    model: String,
    prompt: String,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    format: Option<String>,
    options: GenerateOptions,
}

/// Generation options
#[derive(Debug, Serialize)]
struct GenerateOptions {
    temperature: f32,
    top_p: f32,
    top_k: i32,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
        }
    }
}

/// Ollama generate response
#[derive(Debug, Deserialize)]
struct GenerateResponse {
    response: String,
    /// Completion flag from Ollama API
    /// Currently not checked as we use blocking requests, but part of API contract.
    /// Would be useful for streaming responses.
    #[allow(dead_code)] // Part of Ollama API schema, reserved for future streaming support
    done: bool,
}

/// Ollama client with retry logic and caching
pub struct OllamaClient {
    client: reqwest::blocking::Client,
    base_url: String,
    cache: Option<Cache>,
    max_retries: u32,
}

impl OllamaClient {
    /// Create a new Ollama client
    pub fn new(cache_dir: Option<std::path::PathBuf>) -> Result<Self> {
        Self::with_base_url(OLLAMA_BASE_URL, cache_dir)
    }

    /// Create a client with a custom base URL (for portable installations)
    pub fn with_base_url(base_url: &str, cache_dir: Option<std::path::PathBuf>) -> Result<Self> {
        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(120)) // 2 minute timeout for LLM responses
            .build()
            .context("Failed to create HTTP client")?;

        let cache = if let Some(dir) = cache_dir {
            Some(Cache::new(Some(dir))?)
        } else {
            Some(Cache::new(None)?)
        };

        Ok(Self {
            client,
            base_url: base_url.to_string(),
            cache,
            max_retries: 3,
        })
    }

    /// Create a client without caching
    pub fn without_cache() -> Result<Self> {
        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .context("Failed to create HTTP client")?;

        Ok(Self {
            client,
            base_url: OLLAMA_BASE_URL.to_string(),
            cache: None,
            max_retries: 3,
        })
    }

    /// Check if Ollama is available
    pub fn is_available(&self) -> bool {
        debug!("Checking if Ollama is available");

        let result = self
            .client
            .get(format!("{}/api/version", self.base_url))
            .timeout(Duration::from_secs(2))
            .send();

        match result {
            Ok(response) if response.status().is_success() => {
                info!("Ollama is available");
                true
            }
            Ok(response) => {
                warn!("Ollama returned status: {}", response.status());
                false
            }
            Err(e) => {
                debug!("Ollama is not available: {}", e);
                false
            }
        }
    }

    /// Generate completion with retry logic
    pub fn generate(&self, model: &str, prompt: &str) -> Result<String> {
        self.generate_internal(model, prompt, None)
    }

    /// Generate completion with JSON format constraint
    pub fn generate_json(&self, model: &str, prompt: &str) -> Result<String> {
        self.generate_internal(model, prompt, Some("json".to_string()))
    }

    /// Internal generate with optional format constraint
    fn generate_internal(
        &self,
        model: &str,
        prompt: &str,
        format: Option<String>,
    ) -> Result<String> {
        // Check cache first
        if let Some(cache) = &self.cache
            && let Some(cached) = cache.get(prompt, model)
        {
            info!("Using cached LLM response");
            return Ok(cached);
        }

        // Generate with retry
        let response = self.generate_with_retry(model, prompt, format)?;

        // Cache the response
        if let Some(cache) = &self.cache
            && let Err(e) = cache.set(prompt, model, response.clone())
        {
            warn!("Failed to cache LLM response: {}", e);
        }

        Ok(response)
    }

    /// Generate with exponential backoff retry
    fn generate_with_retry(
        &self,
        model: &str,
        prompt: &str,
        format: Option<String>,
    ) -> Result<String> {
        let mut last_error = None;

        for attempt in 0..self.max_retries {
            if attempt > 0 {
                let delay = Duration::from_secs(2u64.pow(attempt));
                info!(
                    "Retrying after {} seconds... (attempt {})",
                    delay.as_secs(),
                    attempt + 1
                );
                std::thread::sleep(delay);
            }

            match self.generate_once(model, prompt, format.clone()) {
                Ok(response) => return Ok(response),
                Err(e) => {
                    // Show the full error chain
                    let mut error_msg = format!("{}", e);
                    let mut source = e.source();
                    while let Some(cause) = source {
                        error_msg.push_str(&format!(" -> {}", cause));
                        source = cause.source();
                    }
                    warn!(
                        "LLM generation attempt {} failed: {}",
                        attempt + 1,
                        error_msg
                    );
                    last_error = Some(e);
                }
            }
        }

        let final_error =
            last_error.unwrap_or_else(|| anyhow::anyhow!("All retry attempts failed"));
        error!(
            "All {} retry attempts failed. Final error: {:?}",
            self.max_retries, final_error
        );
        Err(final_error)
    }

    /// Single generation attempt
    fn generate_once(&self, model: &str, prompt: &str, format: Option<String>) -> Result<String> {
        debug!("Sending request to Ollama (model: {})", model);

        let request = GenerateRequest {
            model: model.to_string(),
            prompt: prompt.to_string(),
            stream: false,
            format,
            options: GenerateOptions::default(),
        };

        let response = self
            .client
            .post(format!("{}/api/generate", self.base_url))
            .json(&request)
            .send()?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response
                .text()
                .unwrap_or_else(|_| String::from("(no body)"));

            // Log the actual error for debugging
            warn!("Ollama API error (status {}): {}", status, body);

            // Check if this is a model not found error
            if status.as_u16() == 404 && body.contains("not found") {
                warn!(
                    "Model '{}' not found. Available models: run 'ollama list'",
                    model
                );
                info!("Attempting to pull model '{}'...", model);

                // Try to pull the model
                if let Err(pull_error) = self.pull_model(model) {
                    warn!("Failed to pull model '{}': {}", model, pull_error);
                    anyhow::bail!(
                        "Model '{}' not found and could not be pulled: {}",
                        model,
                        pull_error
                    );
                }

                // Retry the generation request after pulling the model
                info!("Retrying generation with newly pulled model '{}'...", model);
                let retry_response = self
                    .client
                    .post(format!("{}/api/generate", self.base_url))
                    .json(&request)
                    .send()
                    .context("Failed to send retry request to Ollama after pulling model")?;

                if !retry_response.status().is_success() {
                    let status = retry_response.status();
                    let retry_body = retry_response
                        .text()
                        .unwrap_or_else(|_| String::from("(no body)"));
                    warn!(
                        "Retry failed after pulling model '{}': {} - {}",
                        model, status, retry_body
                    );
                    anyhow::bail!(
                        "Model '{}' still not available after pulling: {} - {}",
                        model,
                        status,
                        retry_body
                    );
                }

                let generate_response: GenerateResponse = retry_response
                    .json()
                    .context("Failed to parse Ollama response after model pull")?;

                return Ok(generate_response.response);
            }

            anyhow::bail!("Ollama returned error {}: {}", status, body);
        }

        let generate_response: GenerateResponse =
            response.json().context("Failed to parse Ollama response")?;

        debug!(
            "Received response from Ollama ({} bytes)",
            generate_response.response.len()
        );

        Ok(generate_response.response)
    }

    /// Pull a model from Ollama's library
    fn pull_model(&self, model: &str) -> Result<()> {
        info!("Pulling model '{}' from Ollama library...", model);

        #[derive(Serialize)]
        struct PullRequest {
            name: String,
        }

        let request = PullRequest {
            name: model.to_string(),
        };

        let response = self
            .client
            .post(format!("{}/api/pull", self.base_url))
            .json(&request)
            .timeout(Duration::from_secs(300)) // 5 minutes timeout for model download
            .send()
            .context("Failed to send pull request to Ollama")?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response
                .text()
                .unwrap_or_else(|_| String::from("(no body)"));
            anyhow::bail!("Failed to pull model '{}': {} - {}", model, status, body);
        }

        // Read the streaming response to ensure pull completes
        let response_text = response.text().context("Failed to read pull response")?;
        debug!("Pull response: {}", response_text);

        info!("✓ Successfully pulled model '{}'", model);

        // Give Ollama a moment to index the new model
        std::thread::sleep(std::time::Duration::from_millis(500));

        Ok(())
    }

    /// List available models
    pub fn list_models(&self) -> Result<Vec<String>> {
        #[derive(Deserialize)]
        struct Model {
            name: String,
        }

        #[derive(Deserialize)]
        struct ModelsResponse {
            models: Vec<Model>,
        }

        let response = self
            .client
            .get(format!("{}/api/tags", self.base_url))
            .send()
            .context("Failed to list models")?;

        let models_response: ModelsResponse =
            response.json().context("Failed to parse models response")?;

        Ok(models_response.models.into_iter().map(|m| m.name).collect())
    }
}

/// Check if Ollama is available (convenience function)
pub fn is_ollama_available() -> bool {
    OllamaClient::without_cache()
        .map(|client| client.is_available())
        .unwrap_or(false)
}

/// Query Ollama for documentation enhancement
pub fn enhance_documentation(code: &str, model: &str) -> Result<String> {
    let client = OllamaClient::new(None)?;

    if !client.is_available() {
        anyhow::bail!("Ollama is not available");
    }

    let prompt = super::prompts::documentation_prompt(
        "wrapper_function",
        code,
        "Safe Rust wrapper for C library",
    );

    client.generate(model, &prompt)
}

/// Query Ollama for better naming suggestions
pub fn suggest_names(function_name: &str, context: &str, model: &str) -> Result<Vec<String>> {
    let client = OllamaClient::new(None)?;

    if !client.is_available() {
        anyhow::bail!("Ollama is not available");
    }

    let prompt = super::prompts::naming_prompt(function_name, context, "function");
    let response = client.generate(model, &prompt)?;

    // Parse JSON array response
    let names: Vec<String> =
        serde_json::from_str(&response).context("Failed to parse naming suggestions as JSON")?;

    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ollama_client_creation() {
        let client = OllamaClient::without_cache();
        assert!(client.is_ok());
    }

    #[test]
    fn test_is_available_does_not_panic() {
        // Should not panic even if Ollama is not running
        let _ = is_ollama_available();
    }
}
