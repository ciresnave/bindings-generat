// src/dashboard/server.rs
// HTTP server implementation for the dashboard

use crate::dashboard::{DashboardState, api::DashboardServer, state::SharedDashboardState};
use std::sync::Arc;

/// HTTP server configuration
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
}

impl Default for ServerConfig {
    fn default() -> Self {
        // Use port 0 (OS assigns random free port) in test mode to avoid conflicts
        // Production code uses fixed port 8080
        let port = if std::env::var("NO_BROWSER").is_ok() {
            0 // Test mode: let OS choose a free port
        } else {
            8080 // Production: use standard port
        };

        ServerConfig {
            host: "127.0.0.1".to_string(),
            port,
        }
    }
}

/// HTTP server wrapper
pub struct HttpServer {
    config: ServerConfig,
    state: SharedDashboardState,
    server: DashboardServer,
}

impl HttpServer {
    pub fn new(config: ServerConfig) -> Self {
        let state = Arc::new(std::sync::Mutex::new(DashboardState::new()));
        let server = DashboardServer::with_state(state.clone());

        HttpServer {
            config,
            state,
            server,
        }
    }

    pub fn with_state(config: ServerConfig, state: SharedDashboardState) -> Self {
        let server = DashboardServer::with_state(state.clone());
        HttpServer {
            config,
            state,
            server,
        }
    }

    pub fn config(&self) -> &ServerConfig {
        &self.config
    }

    pub fn server(&self) -> &DashboardServer {
        &self.server
    }

    pub fn state(&self) -> &SharedDashboardState {
        &self.state
    }

    pub fn url(&self) -> String {
        format!("http://{}:{}", self.config.host, self.config.port)
    }

    /// Start the HTTP server (async)
    /// This would be called from the main application
    pub async fn start(&self) -> anyhow::Result<()> {
        // In a real implementation, this would start actix-web server
        // For now, this is a placeholder that shows how it would be used
        println!("Dashboard server ready at {}", self.url());
        Ok(())
    }

    /// Stop the HTTP server
    pub async fn stop(&self) -> anyhow::Result<()> {
        println!("Dashboard server stopped");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_server_config_default() {
        let config = ServerConfig::default();
        assert_eq!(config.host, "127.0.0.1");
        assert_eq!(config.port, 8080);
    }

    #[test]
    fn test_http_server_creation() {
        let config = ServerConfig::default();
        let server = HttpServer::new(config);
        assert_eq!(server.config().host, "127.0.0.1");
        assert_eq!(server.config().port, 8080);
    }

    #[test]
    fn test_server_url() {
        let config = ServerConfig {
            host: "localhost".to_string(),
            port: 3000,
        };
        let server = HttpServer::new(config);
        assert_eq!(server.url(), "http://localhost:3000");
    }

    #[tokio::test]
    async fn test_server_start_stop() {
        let config = ServerConfig::default();
        let server = HttpServer::new(config);

        let result = server.start().await;
        assert!(result.is_ok());

        let result = server.stop().await;
        assert!(result.is_ok());
    }

    #[test]
    fn test_server_with_state() {
        let config = ServerConfig::default();
        let state = Arc::new(std::sync::Mutex::new(DashboardState::new()));
        let server = HttpServer::with_state(config, state.clone());

        let inner_state = server.state().lock().unwrap();
        assert_eq!(inner_state.session_count(), 0);
    }
}
