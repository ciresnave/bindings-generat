// src/dashboard/api.rs
// HTTP API server for dashboard

use crate::dashboard::{
    types::*, LibraryConfig, DashboardState,
    GenerationPhase, ExecutionStatus, PhaseOutput,
};
use crate::dashboard::state::SharedDashboardState;
use std::sync::{Arc, Mutex};
use chrono::Utc;

pub struct DashboardServer {
    state: SharedDashboardState,
}

impl DashboardServer {
    pub fn new() -> Self {
        DashboardServer {
            state: Arc::new(Mutex::new(DashboardState::new())),
        }
    }

    pub fn with_state(state: SharedDashboardState) -> Self {
        DashboardServer { state }
    }

    pub fn start_generation(&self, req: StartGenerationRequest) -> Result<StartGenerationResponse, String> {
        let config = LibraryConfig::new(
            req.library_name,
            req.library_version,
            req.library_path,
            req.output_path,
        );

        let mut state = self.state.lock().map_err(|e| e.to_string())?;
        let session_id = state.create_session(config);

        Ok(StartGenerationResponse {
            session_id,
            message: "Generation session started".to_string(),
        })
    }

    pub fn add_phase_output(&self, session_id: &str, output: PhaseOutput) -> Result<PhaseOutputResponse, String> {
        let mut state = self.state.lock().map_err(|e| e.to_string())?;
        
        if let Some(session) = state.get_session_mut(session_id) {
            session.add_phase_output(output.clone());
            Ok(PhaseOutputResponse {
                session_id: session_id.to_string(),
                phase_output: output,
            })
        } else {
            Err(format!("Session {} not found", session_id))
        }
    }

    pub fn get_session_status(&self, session_id: &str) -> Result<SessionStatusResponse, String> {
        let state = self.state.lock().map_err(|e| e.to_string())?;
        
        if let Some(session) = state.get_session(session_id) {
            let completed_phases: Vec<String> = session
                .phases
                .iter()
                .map(|p| p.phase.as_str().to_string())
                .collect();

            let all_phases = GenerationPhase::all_phases();
            let pending_phases: Vec<String> = all_phases
                .iter()
                .filter(|p| !completed_phases.contains(&p.as_str().to_string()))
                .map(|p| p.as_str().to_string())
                .collect();

            Ok(SessionStatusResponse {
                session_id: session_id.to_string(),
                library_name: session.library_config.library_name.clone(),
                current_phase: session.current_phase.as_str().to_string(),
                completed_phases,
                pending_phases,
                is_complete: session.is_complete(),
            })
        } else {
            Err(format!("Session {} not found", session_id))
        }
    }

    pub fn approve_phase(&self, session_id: &str, phase: &str) -> Result<String, String> {
        let mut state = self.state.lock().map_err(|e| e.to_string())?;
        
        if let Some(session) = state.get_session_mut(session_id) {
            // Parse phase string to enum
            let phase_enum = match phase {
                "Discovery" => GenerationPhase::Discovery,
                "Generation-Sys" => GenerationPhase::GenerationSys,
                "Validation-Sys" => GenerationPhase::ValidationSys,
                "Generation-Safe" => GenerationPhase::GenerationSafe,
                "Validation-Safe" => GenerationPhase::ValidationSafe,
                _ => return Err(format!("Unknown phase: {}", phase)),
            };

            session.approve_phase(phase_enum);
            Ok(format!("Phase {} approved", phase))
        } else {
            Err(format!("Session {} not found", session_id))
        }
    }

    pub fn save_config(&self, session_id: &str, notes: Option<String>) -> Result<SaveConfigResponse, String> {
        let mut state = self.state.lock().map_err(|e| e.to_string())?;
        
        if let Some(session) = state.get_session_mut(session_id) {
            let mut config = session.library_config.clone();
            if let Some(notes) = notes {
                config.notes = notes;
            }
            config.generation_count += 1;
            if session.phases.iter().all(|p| p.status == ExecutionStatus::Success || p.status == ExecutionStatus::Approved) {
                config.success_count += 1;
            }
            config.last_used = Utc::now();

            let config_name = config.config_name();
            state.save_config(config);

            Ok(SaveConfigResponse {
                config_file: config_name,
                message: "Configuration saved successfully".to_string(),
            })
        } else {
            Err(format!("Session {} not found", session_id))
        }
    }

    pub fn list_sessions(&self) -> Result<ListSessionsResponse, String> {
        let state = self.state.lock().map_err(|e| e.to_string())?;
        let sessions: Vec<SessionSummary> = state
            .list_sessions()
            .into_iter()
            .filter_map(|id| {
                state.get_session(&id).map(|session| {
                    SessionSummary {
                        session_id: id,
                        library_name: session.library_config.library_name.clone(),
                        library_version: session.library_config.library_version.clone(),
                        created: session.created.to_rfc3339(),
                        completed: session.completed.map(|c| c.to_rfc3339()),
                        is_complete: session.is_complete(),
                        approval_count: session
                            .approval_status
                            .values()
                            .filter(|&&v| v)
                            .count(),
                        feedback_count: session.user_feedback.len(),
                    }
                })
            })
            .collect();

        Ok(ListSessionsResponse { sessions })
    }

    pub fn health_check(&self) -> Result<HealthResponse, String> {
        let state = self.state.lock().map_err(|e| e.to_string())?;
        Ok(HealthResponse {
            status: "healthy".to_string(),
            version: "0.7.0".to_string(),
            active_sessions: state.session_count(),
        })
    }
}

impl Default for DashboardServer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dashboard_server_creation() {
        let server = DashboardServer::new();
        let health = server.health_check().unwrap();
        assert_eq!(health.status, "healthy");
        assert_eq!(health.active_sessions, 0);
    }

    #[test]
    fn test_start_generation() {
        let server = DashboardServer::new();
        let req = StartGenerationRequest {
            library_name: "cuda".to_string(),
            library_version: "9.16.0".to_string(),
            library_path: "/path".to_string(),
            output_path: "/output".to_string(),
        };

        let resp = server.start_generation(req).unwrap();
        assert!(!resp.session_id.is_empty());
    }

    #[test]
    fn test_get_session_status() {
        let server = DashboardServer::new();
        let req = StartGenerationRequest {
            library_name: "test".to_string(),
            library_version: "1.0.0".to_string(),
            library_path: "/path".to_string(),
            output_path: "/output".to_string(),
        };

        let resp = server.start_generation(req).unwrap();
        let session_id = resp.session_id;

        let status = server.get_session_status(&session_id).unwrap();
        assert_eq!(status.library_name, "test");
        assert!(!status.is_complete);
    }

    #[test]
    fn test_approve_phase() {
        let server = DashboardServer::new();
        let req = StartGenerationRequest {
            library_name: "test".to_string(),
            library_version: "1.0.0".to_string(),
            library_path: "/path".to_string(),
            output_path: "/output".to_string(),
        };

        let resp = server.start_generation(req).unwrap();
        let session_id = resp.session_id;

        let result = server.approve_phase(&session_id, "Discovery");
        assert!(result.is_ok());
    }

    #[test]
    fn test_list_sessions() {
        let server = DashboardServer::new();
        let req1 = StartGenerationRequest {
            library_name: "lib1".to_string(),
            library_version: "1.0.0".to_string(),
            library_path: "/path1".to_string(),
            output_path: "/output1".to_string(),
        };
        let req2 = StartGenerationRequest {
            library_name: "lib2".to_string(),
            library_version: "2.0.0".to_string(),
            library_path: "/path2".to_string(),
            output_path: "/output2".to_string(),
        };

        server.start_generation(req1).unwrap();
        server.start_generation(req2).unwrap();

        let list = server.list_sessions().unwrap();
        assert_eq!(list.sessions.len(), 2);
    }
}
