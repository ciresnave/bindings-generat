//! Web documentation fetching and parsing for enhanced LLM-powered documentation.
//!
//! This module fetches documentation URLs discovered during library search,
//! parses HTML/Markdown content, and feeds it to the LLM for better documentation.

use anyhow::{Context, Result, bail};
use reqwest::blocking::Client;
use scraper::{Html, Selector};
use std::time::Duration;
use tracing::{debug, info, warn};

/// Fetched documentation content
#[derive(Debug, Clone)]
pub struct DocumentationContent {
    /// URL where content was fetched from
    pub url: String,

    /// Page title
    pub title: Option<String>,

    /// Main content (extracted from HTML)
    pub content: String,

    /// Code examples found in the documentation
    pub code_examples: Vec<CodeExample>,

    /// Links to other related pages
    pub related_links: Vec<String>,
}

/// Code example extracted from documentation
#[derive(Debug, Clone)]
pub struct CodeExample {
    /// Programming language (if specified)
    pub language: Option<String>,

    /// Example code
    pub code: String,

    /// Optional description/caption
    pub description: Option<String>,
}

/// Documentation fetcher
pub struct DocumentationFetcher {
    client: Client,
    max_pages: usize,
    timeout_seconds: u64,
}

impl DocumentationFetcher {
    /// Create a new documentation fetcher with default settings
    pub fn new() -> Self {
        Self::with_timeout(30)
    }

    /// Create a new documentation fetcher with custom timeout
    pub fn with_timeout(timeout_seconds: u64) -> Self {
        let client = Client::builder()
            .timeout(Duration::from_secs(timeout_seconds))
            .user_agent("bindings-generat/0.1.0 (documentation fetcher)")
            .build()
            .expect("Failed to create HTTP client");

        Self {
            client,
            max_pages: 10,
            timeout_seconds,
        }
    }

    /// Set maximum pages to fetch
    pub fn with_max_pages(mut self, max_pages: usize) -> Self {
        self.max_pages = max_pages;
        self
    }

    /// Get current timeout setting
    pub fn timeout(&self) -> u64 {
        self.timeout_seconds
    }

    /// Fetch documentation from multiple URLs
    pub fn fetch_documentation(&self, urls: &[String]) -> Result<Vec<DocumentationContent>> {
        let mut docs = Vec::new();
        let limit = self.max_pages.min(urls.len());

        info!(
            "Fetching documentation from {} URLs (limit: {})",
            urls.len(),
            limit
        );

        for url in urls.iter().take(limit) {
            match self.fetch_url(url) {
                Ok(content) => {
                    info!("✓ Fetched documentation from {}", url);
                    docs.push(content);
                }
                Err(e) => {
                    warn!("Failed to fetch {}: {}", url, e);
                }
            }
        }

        Ok(docs)
    }

    /// Fetch a single URL
    fn fetch_url(&self, url: &str) -> Result<DocumentationContent> {
        debug!("Fetching {}", url);

        let response = self
            .client
            .get(url)
            .send()
            .with_context(|| format!("Failed to fetch {}", url))?;

        if !response.status().is_success() {
            bail!("HTTP error {}: {}", response.status(), url);
        }

        let html = response.text()?;
        self.parse_html(url, &html)
    }

    /// Parse HTML content
    fn parse_html(&self, url: &str, html: &str) -> Result<DocumentationContent> {
        let document = Html::parse_document(html);

        // Extract title
        let title = self.extract_title(&document);

        // Extract main content
        let content = self.extract_main_content(&document);

        // Extract code examples
        let code_examples = self.extract_code_examples(&document);

        // Extract related links
        let related_links = self.extract_related_links(&document, url);

        Ok(DocumentationContent {
            url: url.to_string(),
            title,
            content,
            code_examples,
            related_links,
        })
    }

    /// Extract page title
    fn extract_title(&self, document: &Html) -> Option<String> {
        let title_selector = Selector::parse("title").ok()?;
        document
            .select(&title_selector)
            .next()
            .map(|el| el.text().collect::<String>().trim().to_string())
    }

    /// Extract main content from common documentation layouts
    fn extract_main_content(&self, document: &Html) -> String {
        // Try common content selectors in order of preference
        let selectors = vec![
            "article",
            "main",
            ".documentation",
            ".content",
            "#content",
            ".markdown-body",
            ".doc-content",
            "body",
        ];

        for selector_str in selectors {
            if let Ok(selector) = Selector::parse(selector_str) {
                if let Some(element) = document.select(&selector).next() {
                    let text = element.text().collect::<Vec<_>>().join(" ");
                    if !text.trim().is_empty() {
                        return self.clean_text(&text);
                    }
                }
            }
        }

        // Fallback: get all text
        document.root_element().text().collect::<Vec<_>>().join(" ")
    }

    /// Extract code examples
    fn extract_code_examples(&self, document: &Html) -> Vec<CodeExample> {
        let mut examples = Vec::new();

        // Try to find code blocks
        if let Ok(selector) = Selector::parse("pre code, .highlight code, code.language-") {
            for element in document.select(&selector) {
                let code = element.text().collect::<String>();

                // Try to detect language from class
                let language = element.value().attr("class").and_then(|classes| {
                    classes
                        .split_whitespace()
                        .find(|c| c.starts_with("language-"))
                        .map(|c| c.strip_prefix("language-").unwrap().to_string())
                });

                // Try to find description (previous sibling or parent caption)
                let description = None; // TODO: Implement description extraction

                if !code.trim().is_empty() {
                    examples.push(CodeExample {
                        language,
                        code: code.trim().to_string(),
                        description,
                    });
                }
            }
        }

        examples
    }

    /// Extract related documentation links
    fn extract_related_links(&self, document: &Html, base_url: &str) -> Vec<String> {
        let mut links = Vec::new();

        if let Ok(selector) = Selector::parse("a[href]") {
            let base = url::Url::parse(base_url).ok();

            for element in document.select(&selector) {
                if let Some(href) = element.value().attr("href") {
                    // Resolve relative URLs
                    if let Some(ref base_url) = base {
                        if let Ok(absolute) = base_url.join(href) {
                            let url_str = absolute.to_string();

                            // Only include documentation-like URLs
                            if self.is_documentation_url(&url_str) && !links.contains(&url_str) {
                                links.push(url_str);
                            }
                        }
                    }
                }
            }
        }

        links
    }

    /// Clean up extracted text
    fn clean_text(&self, text: &str) -> String {
        // Remove excessive whitespace
        text.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// Check if URL looks like documentation
    fn is_documentation_url(&self, url: &str) -> bool {
        let url_lower = url.to_lowercase();
        url_lower.contains("/doc")
            || url_lower.contains("/api")
            || url_lower.contains("/reference")
            || url_lower.contains("/guide")
            || url_lower.contains("/manual")
            || url_lower.contains("/tutorial")
    }
}

impl Default for DocumentationFetcher {
    fn default() -> Self {
        Self::new()
    }
}

/// LLM documentation enhancer
pub struct LlmDocumentationEnhancer {
    llm_client: Option<Box<dyn LlmClient>>,
}

/// Trait for LLM clients
pub trait LlmClient: Send + Sync {
    fn enhance_documentation(
        &self,
        function_name: &str,
        signature: &str,
        web_docs: &[DocumentationContent],
    ) -> Result<String>;
}

impl LlmDocumentationEnhancer {
    /// Create a new enhancer
    pub fn new(llm_client: Option<Box<dyn LlmClient>>) -> Self {
        Self { llm_client }
    }

    /// Enhance function documentation with web content
    pub fn enhance_function_docs(
        &self,
        function_name: &str,
        signature: &str,
        web_docs: &[DocumentationContent],
    ) -> Result<String> {
        if let Some(client) = &self.llm_client {
            // Use LLM to synthesize documentation
            client.enhance_documentation(function_name, signature, web_docs)
        } else {
            // Fallback: Combine documentation snippets
            self.fallback_enhancement(function_name, signature, web_docs)
        }
    }

    /// Fallback documentation enhancement without LLM
    fn fallback_enhancement(
        &self,
        function_name: &str,
        _signature: &str,
        web_docs: &[DocumentationContent],
    ) -> Result<String> {
        let mut doc = format!("Documentation for `{}`\n\n", function_name);

        // Find relevant sections
        for web_doc in web_docs {
            if web_doc
                .content
                .to_lowercase()
                .contains(&function_name.to_lowercase())
            {
                // Extract relevant paragraph
                if let Some(excerpt) =
                    self.extract_relevant_excerpt(&web_doc.content, function_name)
                {
                    doc.push_str(&format!("From {}:\n{}\n\n", web_doc.url, excerpt));
                }
            }

            // Include relevant code examples
            for example in &web_doc.code_examples {
                if example.code.contains(function_name) {
                    doc.push_str("Example:\n```");
                    if let Some(lang) = &example.language {
                        doc.push_str(lang);
                    }
                    doc.push_str(&format!("\n{}\n```\n\n", example.code));
                }
            }
        }

        Ok(doc)
    }

    /// Extract relevant excerpt around function name
    fn extract_relevant_excerpt(&self, content: &str, function_name: &str) -> Option<String> {
        let content_lower = content.to_lowercase();
        let function_lower = function_name.to_lowercase();

        if let Some(pos) = content_lower.find(&function_lower) {
            // Extract context around the match
            let start = pos.saturating_sub(200);
            let end = (pos + function_name.len() + 200).min(content.len());

            Some(content[start..end].to_string())
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clean_text() {
        let fetcher = DocumentationFetcher::new();
        let text = "This   has   excessive    whitespace\n\n\n  and newlines";
        let cleaned = fetcher.clean_text(text);
        assert_eq!(cleaned, "This has excessive whitespace and newlines");
    }

    #[test]
    fn test_is_documentation_url() {
        let fetcher = DocumentationFetcher::new();
        assert!(fetcher.is_documentation_url("https://example.com/docs/api"));
        assert!(fetcher.is_documentation_url("https://example.com/reference/guide"));
        assert!(!fetcher.is_documentation_url("https://example.com/blog/post"));
    }
}
