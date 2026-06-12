// src/dashboard/event_manager.rs
// Dashboard event management and broadcasting system
//
// Manages phase events from the orchestrator and broadcasts them to
// connected WebSocket clients via the dashboard server.

use crate::dashboard::{DashboardMessage, GenerationPhase};
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::{mpsc, RwLock};
use tracing::debug;

/// Type alias for session event subscriber
pub type SessionSubscriber = mpsc::UnboundedSender<DashboardMessage>;

/// Event manager for dashboard message distribution
pub struct DashboardEventManager {
    /// Active subscriptions: session_id -> list of subscribers
    subscriptions: Arc<RwLock<HashMap<String, Vec<SessionSubscriber>>>>,
}

impl DashboardEventManager {
    /// Create a new event manager
    pub fn new() -> Self {
        Self {
            subscriptions: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Subscribe to a session's events
    ///
    /// Returns a receiver for messages related to this session
    pub async fn subscribe(&self, session_id: String) -> mpsc::UnboundedReceiver<DashboardMessage> {
        let (tx, rx) = mpsc::unbounded_channel();
        
        let mut subs = self.subscriptions.write().await;
        subs.entry(session_id).or_insert_with(Vec::new).push(tx);
        
        rx
    }

    /// Unsubscribe from a session
    pub async fn unsubscribe(&self, session_id: &str) {
        let mut subs = self.subscriptions.write().await;
        subs.remove(session_id);
    }

    /// Broadcast a message to all subscribers of a session
    pub async fn broadcast(&self, session_id: &str, message: DashboardMessage) {
        let subs = self.subscriptions.read().await;
        
        if let Some(subscribers) = subs.get(session_id) {
            for subscriber in subscribers {
                // Ignore send errors (subscriber disconnected)
                let _ = subscriber.send(message.clone());
            }
            debug!("Broadcast to {} subscribers for session {}", subscribers.len(), session_id);
        }
    }

    /// Broadcast a message to multiple sessions
    pub async fn broadcast_multiple(&self, session_ids: &[String], message: DashboardMessage) {
        for session_id in session_ids {
            self.broadcast(session_id, message.clone()).await;
        }
    }

    /// Get count of active subscriptions
    pub async fn subscription_count(&self) -> usize {
        self.subscriptions.read().await.len()
    }

    /// Clear all subscriptions for testing
    #[cfg(test)]
    pub async fn clear_subscriptions(&self) {
        self.subscriptions.write().await.clear();
    }
}

impl Default for DashboardEventManager {
    fn default() -> Self {
        Self::new()
    }
}

/// Helper struct for broadcasting phase events
pub struct PhaseEventBroadcaster {
    event_manager: Arc<DashboardEventManager>,
}

impl PhaseEventBroadcaster {
    /// Create a new phase event broadcaster
    pub fn new(event_manager: Arc<DashboardEventManager>) -> Self {
        Self { event_manager }
    }

    /// Broadcast phase started event
    pub async fn broadcast_phase_started(
        &self,
        session_id: &str,
        phase: GenerationPhase,
    ) {
        let message = DashboardMessage::PhaseStarted {
            session_id: session_id.to_string(),
            phase: phase.as_str().to_string(),
            timestamp: chrono::Utc::now(),
        };
        self.event_manager.broadcast(session_id, message).await;
    }

    /// Broadcast phase output event
    pub async fn broadcast_phase_output(
        &self,
        session_id: &str,
        phase: GenerationPhase,
        status: &str,
        output: &str,
    ) {
        let message = DashboardMessage::PhaseOutput {
            session_id: session_id.to_string(),
            phase: phase.as_str().to_string(),
            status: status.to_string(),
            output: output.to_string(),
            metrics: serde_json::json!({}),
            timestamp: chrono::Utc::now(),
        };
        self.event_manager.broadcast(session_id, message).await;
    }

    /// Broadcast phase error event
    pub async fn broadcast_phase_error(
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
            timestamp: chrono::Utc::now(),
        };
        self.event_manager.broadcast(session_id, message).await;
    }

    /// Broadcast progress event
    pub async fn broadcast_progress(
        &self,
        session_id: &str,
        current_phase: GenerationPhase,
        completed: Vec<String>,
        pending: Vec<String>,
        progress_percent: u32,
    ) {
        let message = DashboardMessage::Progress {
            session_id: session_id.to_string(),
            current_phase: current_phase.as_str().to_string(),
            completed_phases: completed,
            pending_phases: pending,
            progress_percent: progress_percent.min(100),
            timestamp: chrono::Utc::now(),
        };
        self.event_manager.broadcast(session_id, message).await;
    }

    /// Broadcast session completed event
    pub async fn broadcast_session_completed(
        &self,
        session_id: &str,
        status: &str,
    ) {
        let message = DashboardMessage::SessionCompleted {
            session_id: session_id.to_string(),
            status: status.to_string(),
            timestamp: chrono::Utc::now(),
        };
        self.event_manager.broadcast(session_id, message).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_event_manager_creation() {
        let manager = DashboardEventManager::new();
        assert_eq!(manager.subscription_count().await, 0);
    }

    #[tokio::test]
    async fn test_subscribe_creates_receiver() {
        let manager = DashboardEventManager::new();
        let session_id = "test-session".to_string();
        
        let _receiver = manager.subscribe(session_id.clone()).await;
        assert_eq!(manager.subscription_count().await, 1);
    }

    #[tokio::test]
    async fn test_broadcast_to_subscriber() {
        let manager = Arc::new(DashboardEventManager::new());
        let session_id = "test-session".to_string();
        
        let mut receiver = manager.subscribe(session_id.clone()).await;
        
        let message = DashboardMessage::PhaseStarted {
            session_id: session_id.clone(),
            phase: "Discovery".to_string(),
            timestamp: chrono::Utc::now(),
        };
        
        manager.broadcast(&session_id, message.clone()).await;
        
        let received = receiver.recv().await;
        assert!(received.is_some());
    }

    #[tokio::test]
    async fn test_multiple_subscribers() {
        let manager = Arc::new(DashboardEventManager::new());
        let session_id = "test-session".to_string();
        
        let mut receiver1 = manager.subscribe(session_id.clone()).await;
        let mut receiver2 = manager.subscribe(session_id.clone()).await;
        
        assert_eq!(manager.subscription_count().await, 1); // Same session, one entry
        
        let message = DashboardMessage::PhaseStarted {
            session_id: session_id.clone(),
            phase: "Discovery".to_string(),
            timestamp: chrono::Utc::now(),
        };
        
        manager.broadcast(&session_id, message.clone()).await;
        
        assert!(receiver1.recv().await.is_some());
        assert!(receiver2.recv().await.is_some());
    }

    #[tokio::test]
    async fn test_unsubscribe() {
        let manager = DashboardEventManager::new();
        let session_id = "test-session".to_string();
        
        let _receiver = manager.subscribe(session_id.clone()).await;
        assert_eq!(manager.subscription_count().await, 1);
        
        manager.unsubscribe(&session_id).await;
        assert_eq!(manager.subscription_count().await, 0);
    }

    #[tokio::test]
    async fn test_broadcast_multiple_sessions() {
        let manager = Arc::new(DashboardEventManager::new());
        
        let session_ids = vec!["session-1".to_string(), "session-2".to_string()];
        let mut receivers = Vec::new();
        
        for session_id in &session_ids {
            let receiver = manager.subscribe(session_id.clone()).await;
            receivers.push(receiver);
        }
        
        assert_eq!(manager.subscription_count().await, 2);
        
        let message = DashboardMessage::PhaseStarted {
            session_id: "broadcast".to_string(),
            phase: "Discovery".to_string(),
            timestamp: chrono::Utc::now(),
        };
        
        manager.broadcast_multiple(&session_ids, message.clone()).await;
        
        for mut receiver in receivers {
            assert!(receiver.recv().await.is_some());
        }
    }

    #[tokio::test]
    async fn test_phase_event_broadcaster() {
        let event_manager = Arc::new(DashboardEventManager::new());
        let broadcaster = PhaseEventBroadcaster::new(event_manager.clone());
        
        let session_id = "test-session";
        let mut receiver = event_manager.subscribe(session_id.to_string()).await;
        
        broadcaster
            .broadcast_phase_started(session_id, GenerationPhase::Discovery)
            .await;
        
        let received = receiver.recv().await;
        assert!(received.is_some());
    }

    #[tokio::test]
    async fn test_phase_output_broadcast() {
        let event_manager = Arc::new(DashboardEventManager::new());
        let broadcaster = PhaseEventBroadcaster::new(event_manager.clone());
        
        let session_id = "test-session";
        let mut receiver = event_manager.subscribe(session_id.to_string()).await;
        
        broadcaster
            .broadcast_phase_output(
                session_id,
                GenerationPhase::GenerationSys,
                "Success",
                "generated output",
            )
            .await;
        
        let received = receiver.recv().await;
        assert!(received.is_some());
    }

    #[tokio::test]
    async fn test_progress_broadcast() {
        let event_manager = Arc::new(DashboardEventManager::new());
        let broadcaster = PhaseEventBroadcaster::new(event_manager.clone());
        
        let session_id = "test-session";
        let mut receiver = event_manager.subscribe(session_id.to_string()).await;
        
        broadcaster
            .broadcast_progress(
                session_id,
                GenerationPhase::ValidationSys,
                vec!["Discovery".to_string()],
                vec!["GenerationSys".to_string()],
                33,
            )
            .await;
        
        let received = receiver.recv().await;
        assert!(received.is_some());
    }

    #[tokio::test]
    async fn test_session_completed_broadcast() {
        let event_manager = Arc::new(DashboardEventManager::new());
        let broadcaster = PhaseEventBroadcaster::new(event_manager.clone());
        
        let session_id = "test-session";
        let mut receiver = event_manager.subscribe(session_id.to_string()).await;
        
        broadcaster
            .broadcast_session_completed(session_id, "Success")
            .await;
        
        let received = receiver.recv().await;
        assert!(received.is_some());
    }
}
