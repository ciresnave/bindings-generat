//! GitHub code search implementation.

use super::searcher::PlatformSearcher;
use super::types::{CodeSearchResult, PlatformSource};
use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::PathBuf;

/// GitHub API code search implementation
pub struct GitHubSearcher {
    client: reqwest::blocking::Client,
    token: Option<String>,
    api_base: String,
    raw_base: String,
}

#[derive(Debug, Deserialize)]
struct GitHubSearchResponse {
    #[allow(dead_code)]
    total_count: usize,
    items: Vec<GitHubCodeItem>,
}

#[derive(Debug, Deserialize)]
struct GitHubCodeItem {
    name: String,
    path: String,
    repository: GitHubRepository,
    html_url: String,
}

#[derive(Debug, Deserialize)]
struct GitHubRepository {
    full_name: String,
    stargazers_count: usize,
    updated_at: String,
}

impl GitHubSearcher {
    /// Create a new GitHub searcher
    pub fn new() -> Result<Self> {
        Self::with_base_urls(
            "https://api.github.com",
            "https://raw.githubusercontent.com",
        )
    }

    /// Create a searcher against custom API and raw-content hosts (a GitHub
    /// Enterprise instance, or a local server in tests)
    pub fn with_base_urls(api_base: &str, raw_base: &str) -> Result<Self> {
        let client = reqwest::blocking::Client::builder()
            .user_agent("bindings-generat")
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .context("Failed to create HTTP client")?;

        // Try to get GitHub token from environment
        let token = std::env::var("GITHUB_TOKEN").ok();

        Ok(Self {
            client,
            token,
            api_base: api_base.trim_end_matches('/').to_string(),
            raw_base: raw_base.trim_end_matches('/').to_string(),
        })
    }

    /// Search GitHub for code containing a function
    fn search_code(&self, query: &str) -> Result<GitHubSearchResponse> {
        let url = format!(
            "{}/search/code?q={}&per_page=30",
            self.api_base,
            urlencoding::encode(query)
        );

        let mut request = self.client.get(&url);

        if let Some(token) = &self.token {
            request = request.header("Authorization", format!("token {}", token));
        }

        let response = request
            .send()
            .context("Failed to send GitHub API request")?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().unwrap_or_default();
            anyhow::bail!("GitHub API error {}: {}", status, body);
        }

        let search_response: GitHubSearchResponse = response
            .json()
            .context("Failed to parse GitHub API response")?;

        Ok(search_response)
    }

    /// Fetch the actual code content from a file
    fn fetch_file_content(&self, repo: &str, path: &str) -> Result<String> {
        let url = format!(
            "{}/{}/main/{}",
            self.raw_base,
            repo,
            urlencoding::encode(path)
        );

        let response = self
            .client
            .get(&url)
            .send()
            .context("Failed to fetch file content")?;

        if !response.status().is_success() {
            // Try master branch if main doesn't exist
            let url = format!(
                "{}/{}/master/{}",
                self.raw_base,
                repo,
                urlencoding::encode(path)
            );

            let response = self
                .client
                .get(&url)
                .send()
                .context("Failed to fetch file content")?;

            if !response.status().is_success() {
                anyhow::bail!("Failed to fetch file: {}", path);
            }

            return response.text().context("Failed to read response text");
        }

        response.text().context("Failed to read response text")
    }

    /// Extract code snippet and context around a function call
    fn extract_snippet(
        &self,
        content: &str,
        function_name: &str,
    ) -> Option<(usize, String, String)> {
        for (line_num, line) in content.lines().enumerate() {
            if line.contains(function_name) && line.contains('(') {
                // Found the function call
                let lines: Vec<&str> = content.lines().collect();
                let start = line_num.saturating_sub(3);
                let end = (line_num + 4).min(lines.len());

                let context = lines[start..end].join("\n");
                let snippet = line.trim().to_string();

                return Some((line_num + 1, snippet, context));
            }
        }
        None
    }
}

impl PlatformSearcher for GitHubSearcher {
    fn search_function(
        &self,
        function_name: &str,
        _library_name: &str,
    ) -> Result<Vec<CodeSearchResult>> {
        // Construct search query: function name + library context
        let query = format!("{} language:C language:C++", function_name);

        let search_response = self.search_code(&query)?;
        let mut results = Vec::new();

        for item in search_response.items.into_iter().take(10) {
            // Fetch file content to get actual code snippet
            match self.fetch_file_content(&item.repository.full_name, &item.path) {
                Ok(content) => {
                    if let Some((line_number, snippet, context)) =
                        self.extract_snippet(&content, function_name)
                    {
                        results.push(CodeSearchResult {
                            platform: PlatformSource::GitHub,
                            repository: item.repository.full_name.clone(),
                            stars: item.repository.stargazers_count,
                            file_path: PathBuf::from(item.path),
                            line_number,
                            code_snippet: snippet,
                            context,
                            url: item.html_url,
                            last_updated: Some(item.repository.updated_at),
                        });
                    }
                }
                Err(e) => {
                    tracing::debug!("Failed to fetch file {}: {}", item.path, e);
                    // Create result without snippet
                    results.push(CodeSearchResult {
                        platform: PlatformSource::GitHub,
                        repository: item.repository.full_name.clone(),
                        stars: item.repository.stargazers_count,
                        file_path: PathBuf::from(item.path),
                        line_number: 1,
                        code_snippet: format!("// {} usage in {}", function_name, item.name),
                        context: String::new(),
                        url: item.html_url,
                        last_updated: Some(item.repository.updated_at),
                    });
                }
            }
        }

        Ok(results)
    }

    fn platform_name(&self) -> &str {
        "GitHub"
    }
}

impl Default for GitHubSearcher {
    fn default() -> Self {
        Self::new().expect("Failed to create GitHub searcher")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_snippet() {
        let searcher = GitHubSearcher::new().unwrap();
        let content = r#"
#include <cuda_runtime.h>

int main() {
    void* ptr;
    cudaMalloc(&ptr, 1024);
    cudaFree(ptr);
    return 0;
}
"#;

        let result = searcher.extract_snippet(content, "cudaMalloc");
        assert!(result.is_some());

        let (line_num, snippet, context) = result.unwrap();
        assert!(snippet.contains("cudaMalloc"));
        assert!(context.contains("cudaMalloc"));
        assert!(line_num > 0);
    }

    /// Serve a canned response per request path prefix on a local port, until `count`
    /// requests have been answered; returns the base URL and the request lines seen.
    fn mock_server(
        routes: Vec<(&'static str, u16, String)>,
        count: usize,
    ) -> (String, std::thread::JoinHandle<Vec<String>>) {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let mut seen = Vec::new();
            for _ in 0..count {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let line = line.trim().to_string();
                loop {
                    let mut h = String::new();
                    reader.read_line(&mut h).unwrap();
                    if h == "\r\n" || h.is_empty() {
                        break;
                    }
                }
                let path = line.split(' ').nth(1).unwrap_or("").to_string();
                let (status, body) = routes
                    .iter()
                    .find(|(prefix, _, _)| path.starts_with(prefix))
                    .map(|(_, s, b)| (*s, b.clone()))
                    .unwrap_or((404, "not found".to_string()));
                write!(
                    stream,
                    "HTTP/1.1 {} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    status,
                    body.len(),
                    body
                )
                .unwrap();
                seen.push(line);
            }
            seen
        });
        (base, handle)
    }

    #[test]
    fn test_github_search() {
        let search = r#"{"total_count":1,"items":[{"name":"alloc.c","path":"src/alloc.c","html_url":"https://github.example/o/r/blob/main/src/alloc.c","repository":{"full_name":"o/r","stargazers_count":9,"updated_at":"2026-01-01T00:00:00Z"}}]}"#;
        let file = "int main() {\n  cudaMalloc(&p, 16);\n}".to_string();
        let (base, server) = mock_server(
            vec![
                ("/search/code", 200, search.to_string()),
                ("/o/r/main/", 200, file),
            ],
            2,
        );

        let searcher = GitHubSearcher::with_base_urls(&base, &base).unwrap();
        let results = searcher.search_function("cudaMalloc", "cuda").unwrap();
        let seen = server.join().unwrap();

        assert!(seen[0].starts_with("GET /search/code?q="));
        assert!(seen[0].contains("cudaMalloc"));
        assert!(seen[1].starts_with("GET /o/r/main/src%2Falloc.c"));
        assert_eq!(results.len(), 1);
        let r = &results[0];
        assert_eq!(r.repository, "o/r");
        assert_eq!(r.stars, 9);
        assert_eq!(r.line_number, 2);
        assert!(r.code_snippet.contains("cudaMalloc"));
        assert_eq!(r.url, "https://github.example/o/r/blob/main/src/alloc.c");
    }

    #[test]
    fn test_github_search_api_error_is_an_error() {
        let (base, server) =
            mock_server(vec![("/search/code", 403, "rate limited".to_string())], 1);
        let searcher = GitHubSearcher::with_base_urls(&base, &base).unwrap();
        let err = searcher.search_function("cudaMalloc", "cuda").unwrap_err();
        server.join().unwrap();
        assert!(err.to_string().contains("403"), "got: {err}");
    }
}
