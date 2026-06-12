// src/dashboard/state.rs
// Dashboard state management

use crate::dashboard::{GenerationSession, LibraryConfig};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use uuid::Uuid;

pub type SharedDashboardState = Arc<Mutex<DashboardState>>;

#[derive(Debug)]
pub struct DashboardState {
    pub active_sessions: HashMap<String, GenerationSession>,
    pub library_configs: HashMap<String, LibraryConfig>,
}

impl DashboardState {
    pub fn new() -> Self {
        DashboardState {
            active_sessions: HashMap::new(),
            library_configs: HashMap::new(),
        }
    }

    pub fn create_session(&mut self, config: LibraryConfig) -> String {
        let session_id = Uuid::new_v4().to_string();
        let session = GenerationSession::new(session_id.clone(), config.clone());
        self.active_sessions.insert(session_id.clone(), session);
        session_id
    }

    pub fn get_session(&self, session_id: &str) -> Option<&GenerationSession> {
        self.active_sessions.get(session_id)
    }

    pub fn get_session_mut(&mut self, session_id: &str) -> Option<&mut GenerationSession> {
        self.active_sessions.get_mut(session_id)
    }

    pub fn save_config(&mut self, config: LibraryConfig) {
        let key = config.config_name();
        self.library_configs.insert(key, config);
    }

    pub fn load_config(&self, config_name: &str) -> Option<&LibraryConfig> {
        self.library_configs.get(config_name)
    }

    pub fn list_sessions(&self) -> Vec<String> {
        self.active_sessions.keys().cloned().collect()
    }

    pub fn list_configs(&self) -> Vec<String> {
        self.library_configs.keys().cloned().collect()
    }

    pub fn session_count(&self) -> usize {
        self.active_sessions.len()
    }

    pub fn config_count(&self) -> usize {
        self.library_configs.len()
    }

    pub fn complete_session(&mut self, session_id: &str) {
        if let Some(session) = self.active_sessions.get_mut(session_id) {
            session.mark_complete();
        }
    }

    pub fn remove_session(&mut self, session_id: &str) -> Option<GenerationSession> {
        self.active_sessions.remove(session_id)
    }

    pub fn clear_old_sessions(&mut self, max_age_minutes: i64) {
        use chrono::Utc;
        let cutoff = Utc::now() - chrono::Duration::minutes(max_age_minutes);
        self.active_sessions.retain(|_, session| {
            if let Some(completed) = session.completed {
                completed > cutoff
            } else {
                true
            }
        });
    }
}

impl Default for DashboardState {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // Unused imports removed - will be needed when tests are implemented
    // use crate::dashboard::ExecutionStatus;
    // use chrono::Utc;

    #[test]
    fn test_dashboard_state_creation() {
        let state = DashboardState::new();
        assert_eq!(state.session_count(), 0);
        assert_eq!(state.config_count(), 0);
    }

    #[test]
    fn test_create_and_get_session() {
        let mut state = DashboardState::new();
        let config = LibraryConfig::new(
            "test".to_string(),
            "1.0.0".to_string(),
            "/path".to_string(),
            "/output".to_string(),
        );

        let session_id = state.create_session(config.clone());
        assert!(state.get_session(&session_id).is_some());
        assert_eq!(state.session_count(), 1);
    }

    #[test]
    fn test_save_and_load_config() {
        let mut state = DashboardState::new();
        let config = LibraryConfig::new(
            "cuda".to_string(),
            "9.16.0".to_string(),
            "/path".to_string(),
            "/output".to_string(),
        );

        let config_name = config.config_name();
        state.save_config(config.clone());

        let loaded = state.load_config(&config_name);
        assert!(loaded.is_some());
        assert_eq!(loaded.unwrap().library_name, "cuda");
    }

    #[test]
    fn test_list_sessions() {
        let mut state = DashboardState::new();
        let config1 = LibraryConfig::new(
            "lib1".to_string(),
            "1.0.0".to_string(),
            "/path1".to_string(),
            "/output1".to_string(),
        );
        let config2 = LibraryConfig::new(
            "lib2".to_string(),
            "2.0.0".to_string(),
            "/path2".to_string(),
            "/output2".to_string(),
        );

        state.create_session(config1);
        state.create_session(config2);

        let sessions = state.list_sessions();
        assert_eq!(sessions.len(), 2);
    }

    #[test]
    fn test_complete_session() {
        let mut state = DashboardState::new();
        let config = LibraryConfig::new(
            "test".to_string(),
            "1.0.0".to_string(),
            "/path".to_string(),
            "/output".to_string(),
        );

        let session_id = state.create_session(config);
        let session = state.get_session(&session_id).unwrap();
        assert!(!session.is_complete());

        state.complete_session(&session_id);
        let session = state.get_session(&session_id).unwrap();
        assert!(session.is_complete());
    }

    #[test]
    fn test_remove_session() {
        let mut state = DashboardState::new();
        let config = LibraryConfig::new(
            "test".to_string(),
            "1.0.0".to_string(),
            "/path".to_string(),
            "/output".to_string(),
        );

        let session_id = state.create_session(config);
        assert_eq!(state.session_count(), 1);

        let removed = state.remove_session(&session_id);
        assert!(removed.is_some());
        assert_eq!(state.session_count(), 0);
    }
}
