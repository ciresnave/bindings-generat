// src/dashboard/ui/mod.rs
// Web UI components and utilities

use std::path::PathBuf;

pub mod static_files;

pub use static_files::{get_css, get_html, get_javascript};

/// Web UI configuration
#[derive(Debug, Clone)]
pub struct UiConfig {
    pub assets_dir: Option<PathBuf>,
    pub enable_dev_mode: bool,
}

impl Default for UiConfig {
    fn default() -> Self {
        UiConfig {
            assets_dir: None,
            enable_dev_mode: false,
        }
    }
}

/// UI route handlers
pub struct UiHandlers;

impl UiHandlers {
    /// Get dashboard HTML
    pub fn get_dashboard_html() -> String {
        get_html().to_string()
    }

    /// Get dashboard CSS
    pub fn get_dashboard_css() -> String {
        get_css().to_string()
    }

    /// Get dashboard JavaScript
    pub fn get_dashboard_js() -> String {
        get_javascript().to_string()
    }

    /// Get frontend configuration JSON
    pub fn get_frontend_config(server_url: &str) -> String {
        serde_json::json!({
            "serverUrl": server_url,
            "wsUrl": server_url.replace("http", "ws"),
            "version": "0.7.0",
            "features": {
                "phase_visualization": true,
                "real_time_updates": true,
                "code_preview": true,
                "feedback_form": true,
                "configuration_save": true,
            }
        })
        .to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ui_config_default() {
        let config = UiConfig::default();
        assert!(config.assets_dir.is_none());
        assert!(!config.enable_dev_mode);
    }

    #[test]
    fn test_get_dashboard_html() {
        let html = UiHandlers::get_dashboard_html();
        assert!(!html.is_empty());
        assert!(html.contains("<!DOCTYPE html>"));
        assert!(html.contains("bindings-generat"));
    }

    #[test]
    fn test_get_dashboard_css() {
        let css = UiHandlers::get_dashboard_css();
        assert!(!css.is_empty());
        assert!(css.contains(".dashboard") || css.contains("body"));
    }

    #[test]
    fn test_get_dashboard_js() {
        let js = UiHandlers::get_dashboard_js();
        assert!(!js.is_empty());
        assert!(js.contains("class Dashboard") || js.contains("function"));
    }

    #[test]
    fn test_get_frontend_config() {
        let config = UiHandlers::get_frontend_config("http://localhost:8080");
        assert!(config.contains("serverUrl"));
        assert!(config.contains("wsUrl"));
        assert!(config.contains("phase_visualization"));
    }

    #[test]
    fn test_get_html_contains_form() {
        let html = UiHandlers::get_dashboard_html();
        assert!(html.contains("sessionForm"));
        assert!(html.contains("libraryName"));
        assert!(html.contains("feedbackForm"));
    }

    #[test]
    fn test_get_css_contains_dashboard_styles() {
        let css = UiHandlers::get_dashboard_css();
        assert!(css.contains("dashboard"));
        assert!(css.contains("--primary-color"));
        assert!(css.contains(".btn"));
    }

    #[test]
    fn test_get_js_contains_dashboard_class() {
        let js = UiHandlers::get_dashboard_js();
        assert!(js.contains("class Dashboard"));
        assert!(js.contains("init()"));
        assert!(js.contains("handleMessage"));
    }

    #[test]
    fn test_ws_integration_in_js() {
        let js = UiHandlers::get_dashboard_js();
        assert!(js.contains("WebSocket"));
        assert!(js.contains("connectWebSocket"));
    }
}
