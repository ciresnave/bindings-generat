// src/dashboard/routes.rs
// HTTP route handlers for dashboard API

use crate::dashboard::{DashboardServer, ExecutionStatus, GenerationPhase, PhaseOutput, types::*};
use chrono::Utc;

/// HTTP route handlers for the dashboard API
pub struct RouteHandlers;

impl RouteHandlers {
    /// Handle POST /api/generation/start
    pub fn handle_start_generation(
        server: &DashboardServer,
        req: StartGenerationRequest,
    ) -> Result<StartGenerationResponse, ErrorResponse> {
        server.start_generation(req).map_err(|e| ErrorResponse {
            error: "Failed to start generation".to_string(),
            details: Some(e),
        })
    }

    /// Handle GET /api/sessions
    pub fn handle_list_sessions(
        server: &DashboardServer,
    ) -> Result<ListSessionsResponse, ErrorResponse> {
        server.list_sessions().map_err(|e| ErrorResponse {
            error: "Failed to list sessions".to_string(),
            details: Some(e),
        })
    }

    /// Handle GET /api/sessions/{id}
    pub fn handle_get_session(
        server: &DashboardServer,
        session_id: &str,
    ) -> Result<SessionStatusResponse, ErrorResponse> {
        server
            .get_session_status(session_id)
            .map_err(|e| ErrorResponse {
                error: "Failed to get session status".to_string(),
                details: Some(e),
            })
    }

    /// Handle POST /api/sessions/{id}/phase-output
    pub fn handle_add_phase_output(
        server: &DashboardServer,
        session_id: &str,
        phase: GenerationPhase,
        output: String,
        errors: Vec<String>,
        warnings: Vec<String>,
        duration_ms: u64,
    ) -> Result<PhaseOutputResponse, ErrorResponse> {
        let mut metrics = std::collections::HashMap::new();
        metrics.insert("duration_ms".to_string(), serde_json::json!(duration_ms));

        let phase_output = PhaseOutput {
            phase,
            timestamp: Utc::now(),
            status: if errors.is_empty() {
                ExecutionStatus::Success
            } else {
                ExecutionStatus::Failed
            },
            output,
            errors,
            warnings,
            metrics,
            duration_ms,
        };

        server
            .add_phase_output(session_id, phase_output)
            .map_err(|e| ErrorResponse {
                error: "Failed to add phase output".to_string(),
                details: Some(e),
            })
    }

    /// Handle POST /api/sessions/{id}/approve/{phase}
    pub fn handle_approve_phase(
        server: &DashboardServer,
        session_id: &str,
        phase: &str,
    ) -> Result<String, ErrorResponse> {
        server
            .approve_phase(session_id, phase)
            .map_err(|e| ErrorResponse {
                error: "Failed to approve phase".to_string(),
                details: Some(e),
            })
    }

    /// Handle POST /api/sessions/{id}/save-config
    pub fn handle_save_config(
        server: &DashboardServer,
        session_id: &str,
        notes: Option<String>,
    ) -> Result<SaveConfigResponse, ErrorResponse> {
        server
            .save_config(session_id, notes)
            .map_err(|e| ErrorResponse {
                error: "Failed to save configuration".to_string(),
                details: Some(e),
            })
    }

    /// Handle GET /api/health
    pub fn handle_health(server: &DashboardServer) -> Result<HealthResponse, ErrorResponse> {
        server.health_check().map_err(|e| ErrorResponse {
            error: "Health check failed".to_string(),
            details: Some(e),
        })
    }

    /// Handle WebSocket chat message from client
    pub fn handle_chat_message(
        _server: &DashboardServer,
        session_id: &str,
        message: crate::dashboard::ChatMessage,
    ) -> Result<(), ErrorResponse> {
        // TODO: Forward message to ChatManager
        // For now, just acknowledge receipt
        println!("[Chat] Received message from {}: {:?}", session_id, message);
        Ok(())
    }

    /// Handle user action from chat UI
    pub fn handle_user_action(
        _server: &DashboardServer,
        session_id: &str,
        action: crate::dashboard::UserAction,
    ) -> Result<(), ErrorResponse> {
        // TODO: Forward action to ChatManager
        println!("[Chat] Received action from {}: {:?}", session_id, action);
        Ok(())
    }

    /// Serve chat.html for conversational mode
    pub fn serve_chat_html() -> String {
        // Read chat.html from assets
        include_str!("../../assets/chat.html").to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_handle_start_generation() {
        let server = DashboardServer::new();
        let req = StartGenerationRequest {
            library_name: "test".to_string(),
            library_version: "1.0.0".to_string(),
            library_path: "/path".to_string(),
            output_path: "/output".to_string(),
        };

        let result = RouteHandlers::handle_start_generation(&server, req);
        assert!(result.is_ok());
    }

    #[test]
    fn test_handle_list_sessions() {
        let server = DashboardServer::new();
        let result = RouteHandlers::handle_list_sessions(&server);
        assert!(result.is_ok());
        assert_eq!(result.unwrap().sessions.len(), 0);
    }

    #[test]
    fn test_handle_health() {
        let server = DashboardServer::new();
        let result = RouteHandlers::handle_health(&server);
        assert!(result.is_ok());
        let health = result.unwrap();
        assert_eq!(health.status, "healthy");
    }

    #[test]
    fn test_handle_get_session_not_found() {
        let server = DashboardServer::new();
        let result = RouteHandlers::handle_get_session(&server, "nonexistent");
        assert!(result.is_err());
    }

    #[test]
    fn test_handle_add_phase_output() {
        let server = DashboardServer::new();
        let req = StartGenerationRequest {
            library_name: "test".to_string(),
            library_version: "1.0.0".to_string(),
            library_path: "/path".to_string(),
            output_path: "/output".to_string(),
        };

        let resp = server.start_generation(req).unwrap();
        let session_id = resp.session_id;

        let result = RouteHandlers::handle_add_phase_output(
            &server,
            &session_id,
            GenerationPhase::Discovery,
            "Found symbols".to_string(),
            vec![],
            vec![],
            500,
        );
        assert!(result.is_ok());
    }

    #[test]
    fn test_handle_approve_phase() {
        let server = DashboardServer::new();
        let req = StartGenerationRequest {
            library_name: "test".to_string(),
            library_version: "1.0.0".to_string(),
            library_path: "/path".to_string(),
            output_path: "/output".to_string(),
        };

        let resp = server.start_generation(req).unwrap();
        let session_id = resp.session_id;

        let result = RouteHandlers::handle_approve_phase(&server, &session_id, "Discovery");
        assert!(result.is_ok());
    }

    #[test]
    fn test_handle_save_config() {
        let server = DashboardServer::new();
        let req = StartGenerationRequest {
            library_name: "test".to_string(),
            library_version: "1.0.0".to_string(),
            library_path: "/path".to_string(),
            output_path: "/output".to_string(),
        };

        let resp = server.start_generation(req).unwrap();
        let session_id = resp.session_id;

        let result = RouteHandlers::handle_save_config(&server, &session_id, None);
        assert!(result.is_ok());
    }
}
