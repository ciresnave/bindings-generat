// src/dashboard/orchestrator_integration.rs
// Integration between the orchestrator and dashboard
//
// This module enables the generation pipeline to report phase progress
// to the dashboard in real-time via WebSocket messages.

use crate::dashboard::{DashboardMessage, GenerationPhase};
use chrono::Utc;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tracing::{debug, info};

/// Tool results per (session_id, phase_name)
type PhaseToolMap = HashMap<(String, String), Vec<(String, serde_json::Value)>>;

/// Callback trait for orchestrator phase events
pub trait DashboardCallback: Send + Sync {
    /// Called when a phase starts
    fn on_phase_started(&self, session_id: &str, phase: GenerationPhase);

    /// Called when a phase completes successfully
    fn on_phase_output(&self, session_id: &str, phase: GenerationPhase, output: &str);

    /// Called when a phase fails
    fn on_phase_error(
        &self,
        session_id: &str,
        phase: GenerationPhase,
        errors: Vec<String>,
        warnings: Vec<String>,
    );

    /// Called to report progress
    fn on_progress(&self, session_id: &str, current_phase: GenerationPhase, progress: u32);

    /// Called when all phases complete
    fn on_session_completed(&self, session_id: &str, status: &str);

    /// Called to store tool results for verification
    /// Tools executed during a phase are stored so verification can access them
    fn store_phase_tools(
        &self,
        session_id: &str,
        phase: GenerationPhase,
        tools: Vec<(String, serde_json::Value)>,
    ) {
        // Default implementation does nothing
        let _ = (session_id, phase, tools);
    }

    /// Called to retrieve stored tools for verification
    fn get_phase_tools(
        &self,
        session_id: &str,
        phase: GenerationPhase,
    ) -> Vec<(String, serde_json::Value)> {
        let _ = (session_id, phase);
        vec![]
    }
}

/// Default implementation that broadcasts messages via WebSocket
pub struct DashboardBroadcaster {
    tx: mpsc::UnboundedSender<(String, DashboardMessage)>,
    /// Stores tool results per phase for verification: (session_id, phase_name) -> tools
    phase_tools: Arc<Mutex<PhaseToolMap>>,
}

impl DashboardBroadcaster {
    /// Create a new broadcaster with a message channel
    pub fn new(tx: mpsc::UnboundedSender<(String, DashboardMessage)>) -> Self {
        Self {
            tx,
            phase_tools: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Send a message to the dashboard
    fn send_message(&self, session_id: String, message: DashboardMessage) {
        if let Err(e) = self.tx.send((session_id, message)) {
            debug!("Failed to send dashboard message: {}", e);
        }
    }
}

impl DashboardCallback for DashboardBroadcaster {
    fn on_phase_started(&self, session_id: &str, phase: GenerationPhase) {
        let message = DashboardMessage::PhaseStarted {
            session_id: session_id.to_string(),
            phase: phase.as_str().to_string(),
            timestamp: Utc::now(),
        };
        self.send_message(session_id.to_string(), message);
        info!(
            "Phase started: {} (session: {})",
            phase.as_str(),
            session_id
        );
    }

    fn on_phase_output(&self, session_id: &str, phase: GenerationPhase, output: &str) {
        let message = DashboardMessage::PhaseOutput {
            session_id: session_id.to_string(),
            phase: phase.as_str().to_string(),
            status: "Success".to_string(),
            output: output.to_string(),
            metrics: serde_json::json!({}),
            timestamp: Utc::now(),
        };
        self.send_message(session_id.to_string(), message);
        info!(
            "Phase output received: {} (session: {})",
            phase.as_str(),
            session_id
        );
    }

    fn on_phase_error(
        &self,
        session_id: &str,
        phase: GenerationPhase,
        errors: Vec<String>,
        warnings: Vec<String>,
    ) {
        let message = DashboardMessage::PhaseError {
            session_id: session_id.to_string(),
            phase: phase.as_str().to_string(),
            errors,
            warnings,
            timestamp: Utc::now(),
        };
        self.send_message(session_id.to_string(), message);
        info!("Phase error: {} (session: {})", phase.as_str(), session_id);
    }

    fn on_progress(&self, session_id: &str, current_phase: GenerationPhase, progress: u32) {
        let message = DashboardMessage::Progress {
            session_id: session_id.to_string(),
            current_phase: current_phase.as_str().to_string(),
            completed_phases: vec![],
            pending_phases: vec![],
            progress_percent: progress.min(100),
            timestamp: Utc::now(),
        };
        self.send_message(session_id.to_string(), message);
        debug!(
            "Progress update: {}% (phase: {}, session: {})",
            progress,
            current_phase.as_str(),
            session_id
        );
    }

    fn on_session_completed(&self, session_id: &str, status: &str) {
        let message = DashboardMessage::SessionCompleted {
            session_id: session_id.to_string(),
            status: status.to_string(),
            timestamp: Utc::now(),
        };
        self.send_message(session_id.to_string(), message);
        info!("Session completed: {} (session: {})", status, session_id);
    }

    fn store_phase_tools(
        &self,
        session_id: &str,
        phase: GenerationPhase,
        tools: Vec<(String, serde_json::Value)>,
    ) {
        let key = (session_id.to_string(), phase.as_str().to_string());
        if let Ok(mut storage) = self.phase_tools.lock() {
            storage.insert(key, tools);
        }
    }

    fn get_phase_tools(
        &self,
        session_id: &str,
        phase: GenerationPhase,
    ) -> Vec<(String, serde_json::Value)> {
        let key = (session_id.to_string(), phase.as_str().to_string());
        if let Ok(storage) = self.phase_tools.lock() {
            storage.get(&key).cloned().unwrap_or_default()
        } else {
            vec![]
        }
    }
}

/// Wrapper around the orchestrator to add dashboard integration
pub struct DashboardOrchestrator {
    callback: Arc<dyn DashboardCallback>,
    session_id: String,
}

impl DashboardOrchestrator {
    /// Create a new dashboard-integrated orchestrator
    pub fn new(callback: Arc<dyn DashboardCallback>, session_id: String) -> Self {
        Self {
            callback,
            session_id,
        }
    }

    /// Report phase start to dashboard
    pub fn report_phase_start(&self, phase: GenerationPhase) {
        self.callback.on_phase_started(&self.session_id, phase);
    }

    /// Report phase completion to dashboard
    pub fn report_phase_output(&self, phase: GenerationPhase, output: &str) {
        self.callback
            .on_phase_output(&self.session_id, phase, output);
    }

    /// Report phase error to dashboard
    pub fn report_phase_error(
        &self,
        phase: GenerationPhase,
        errors: Vec<String>,
        warnings: Vec<String>,
    ) {
        self.callback
            .on_phase_error(&self.session_id, phase, errors, warnings);
    }

    /// Report progress to dashboard
    pub fn report_progress(&self, current_phase: GenerationPhase, progress: u32) {
        self.callback
            .on_progress(&self.session_id, current_phase, progress);
    }

    /// Report session completion to dashboard
    pub fn report_session_complete(&self, status: &str) {
        self.callback.on_session_completed(&self.session_id, status);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct MockCallback {
        calls: Mutex<Vec<String>>,
    }

    impl MockCallback {
        fn new() -> Self {
            Self {
                calls: Mutex::new(Vec::new()),
            }
        }

        fn get_calls(&self) -> Vec<String> {
            self.calls.lock().unwrap().clone()
        }
    }

    impl DashboardCallback for MockCallback {
        fn on_phase_started(&self, session_id: &str, phase: GenerationPhase) {
            self.calls.lock().unwrap().push(format!(
                "phase_started: {} ({})",
                phase.as_str(),
                session_id
            ));
        }

        fn on_phase_output(&self, session_id: &str, phase: GenerationPhase, _output: &str) {
            self.calls.lock().unwrap().push(format!(
                "phase_output: {} ({})",
                phase.as_str(),
                session_id
            ));
        }

        fn on_phase_error(
            &self,
            session_id: &str,
            phase: GenerationPhase,
            errors: Vec<String>,
            _warnings: Vec<String>,
        ) {
            self.calls.lock().unwrap().push(format!(
                "phase_error: {} ({}) - {} errors",
                phase.as_str(),
                session_id,
                errors.len()
            ));
        }

        fn on_progress(&self, session_id: &str, current_phase: GenerationPhase, progress: u32) {
            self.calls.lock().unwrap().push(format!(
                "progress: {}% {} ({})",
                progress,
                current_phase.as_str(),
                session_id
            ));
        }

        fn on_session_completed(&self, session_id: &str, status: &str) {
            self.calls
                .lock()
                .unwrap()
                .push(format!("session_completed: {} ({})", status, session_id));
        }
    }

    #[test]
    fn test_dashboard_orchestrator_creation() {
        let callback = Arc::new(MockCallback::new());
        let orchestrator = DashboardOrchestrator::new(callback, "test-session".to_string());
        assert_eq!(orchestrator.session_id, "test-session");
    }

    #[test]
    fn test_report_phase_start() {
        let callback = Arc::new(MockCallback::new());
        let orchestrator = DashboardOrchestrator::new(callback.clone(), "session-1".to_string());

        orchestrator.report_phase_start(GenerationPhase::Discovery);

        let calls = callback.get_calls();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].contains("phase_started"));
        assert!(calls[0].contains("Discovery"));
    }

    #[test]
    fn test_report_phase_output() {
        let callback = Arc::new(MockCallback::new());
        let orchestrator = DashboardOrchestrator::new(callback.clone(), "session-2".to_string());

        orchestrator.report_phase_output(GenerationPhase::GenerationSys, "generated code");

        let calls = callback.get_calls();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].contains("phase_output"));
        assert!(calls[0].contains("Generation"));
    }

    #[test]
    fn test_report_phase_error() {
        let callback = Arc::new(MockCallback::new());
        let orchestrator = DashboardOrchestrator::new(callback.clone(), "session-3".to_string());

        orchestrator.report_phase_error(
            GenerationPhase::ValidationSys,
            vec!["error1".to_string(), "error2".to_string()],
            vec!["warning1".to_string()],
        );

        let calls = callback.get_calls();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].contains("phase_error"));
        assert!(calls[0].contains("2 errors"));
    }

    #[test]
    fn test_report_progress() {
        let callback = Arc::new(MockCallback::new());
        let orchestrator = DashboardOrchestrator::new(callback.clone(), "session-4".to_string());

        orchestrator.report_progress(GenerationPhase::Discovery, 50);

        let calls = callback.get_calls();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].contains("progress"));
        assert!(calls[0].contains("50%"));
    }

    #[test]
    fn test_report_session_complete() {
        let callback = Arc::new(MockCallback::new());
        let orchestrator = DashboardOrchestrator::new(callback.clone(), "session-5".to_string());

        orchestrator.report_session_complete("Success");

        let calls = callback.get_calls();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].contains("session_completed"));
        assert!(calls[0].contains("Success"));
    }

    #[test]
    fn test_multiple_reports() {
        let callback = Arc::new(MockCallback::new());
        let orchestrator = DashboardOrchestrator::new(callback.clone(), "session-6".to_string());

        orchestrator.report_phase_start(GenerationPhase::Discovery);
        orchestrator.report_progress(GenerationPhase::Discovery, 25);
        orchestrator.report_phase_output(GenerationPhase::Discovery, "discovery output");
        orchestrator.report_phase_start(GenerationPhase::GenerationSys);
        orchestrator.report_progress(GenerationPhase::GenerationSys, 50);
        orchestrator.report_session_complete("Success");

        let calls = callback.get_calls();
        assert_eq!(calls.len(), 6);
        assert!(calls.iter().all(|c| c.contains("session-6")));
    }

    #[test]
    fn test_dashboard_broadcaster_creation() {
        let (tx, _rx) = mpsc::unbounded_channel();
        let broadcaster = DashboardBroadcaster::new(tx);
        broadcaster.on_phase_started("test-id", GenerationPhase::Discovery);
        // If this doesn't panic, the test passes
    }
}
