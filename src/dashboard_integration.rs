use crate::dashboard::websocket::DashboardMessage;
/// Dashboard Integration for BindingsGenerator
///
/// This module provides integration between the main generation pipeline
/// and the Phase 7 Dashboard System, enabling real-time monitoring,
/// prompt refinement, and data export during code generation.
use crate::dashboard::{
    DashboardServer, GenerationPhase, GenerationSession, PhaseOutput, PromptRefiner,
};
use anyhow::Result;
use chrono::Utc;
use std::collections::HashMap;
use std::io::Write;
use std::net::TcpStream;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use tokio::sync::mpsc;
use tracing::{info, warn};

/// Global shared state for current phase (accessible to HTTP server)
static CURRENT_PHASE: OnceLock<Arc<Mutex<String>>> = OnceLock::new();

/// Global flag to track if browser window has been opened
static BROWSER_OPENED: OnceLock<Arc<Mutex<bool>>> = OnceLock::new();

/// Global storage for WebSocket clients
static WS_CLIENTS: OnceLock<Arc<Mutex<Vec<Arc<Mutex<TcpStream>>>>>> = OnceLock::new();

/// Global storage for the actual port the HTTP server is bound to
static SERVER_PORT: OnceLock<u16> = OnceLock::new();

/// Global storage for the current session ID
static SESSION_ID: OnceLock<String> = OnceLock::new();

/// Global reference to the active generation session
static CURRENT_SESSION: OnceLock<Arc<Mutex<GenerationSession>>> = OnceLock::new();

/// Global resume signal for pause/resume coordination (used by /api/resume endpoint)
static GLOBAL_RESUME_SIGNAL: OnceLock<Arc<Mutex<bool>>> = OnceLock::new();

/// Global message buffer for replaying to new WebSocket clients (stores last 50 messages)
static MESSAGE_BUFFER: OnceLock<Arc<Mutex<Vec<String>>>> = OnceLock::new();

/// Get or initialize WebSocket clients storage
fn get_ws_clients() -> Arc<Mutex<Vec<Arc<Mutex<TcpStream>>>>> {
    WS_CLIENTS
        .get_or_init(|| Arc::new(Mutex::new(Vec::new())))
        .clone()
}

/// Get or initialize message buffer
fn get_message_buffer() -> Arc<Mutex<Vec<String>>> {
    MESSAGE_BUFFER
        .get_or_init(|| Arc::new(Mutex::new(Vec::new())))
        .clone()
}

/// Get or initialize the current session (set during DashboardIntegration::new)
fn get_current_session() -> Option<Arc<Mutex<GenerationSession>>> {
    CURRENT_SESSION.get().cloned()
}

/// Trim common prefix/suffix characters from path-derived names
fn clean_component(component: &str) -> String {
    component
        .trim_matches(|c: char| c == '.' || c == '-' || c == '_' || c.is_whitespace())
        .to_string()
}

/// Check if a string looks like a dotted version number (e.g., 9.16.0)
fn is_version_like(candidate: &str) -> bool {
    let mut has_digit = false;
    let mut has_dot = false;

    for c in candidate.chars() {
        if c.is_ascii_digit() {
            has_digit = true;
        } else if c == '.' {
            has_dot = true;
        } else {
            return false;
        }
    }

    has_digit && has_dot
}

/// Strip common archive extensions that may survive file_stem (e.g., .tar)
fn strip_common_archive_extensions(name: &str) -> String {
    for suffix in [".tar", ".tgz", ".tbz2", ".tar.bz2", ".tar.gz", ".tar.xz"].iter() {
        if name.ends_with(suffix) {
            return name.trim_end_matches(suffix).to_string();
        }
    }
    name.to_string()
}

/// Extract a version-like token from a filename or directory component
fn extract_version_candidate(text: &str) -> Option<String> {
    for part in text.split(|c: char| c == '-' || c == '_' || c == ' ') {
        if is_version_like(part) {
            return Some(part.to_string());
        }
    }
    None
}

/// Infer library name from the source path when no explicit lib_name is provided
fn infer_library_name_from_source(source: &str) -> Option<String> {
    let path = Path::new(source);
    let file_name = path.file_name().and_then(|s| s.to_str());
    let parent_name = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str());

    if let Some(fname) = file_name {
        // If the last component looks like a version, fall back to the parent name
        if is_version_like(fname) {
            if let Some(parent) = parent_name {
                return Some(clean_component(parent));
            }
        }

        let mut candidate = strip_common_archive_extensions(
            path.file_stem().and_then(|s| s.to_str()).unwrap_or(fname),
        );

        if let Some(version) = extract_version_candidate(&candidate) {
            if candidate.ends_with(&version) {
                candidate = candidate
                    .trim_end_matches(&version)
                    .trim_end_matches(|c| c == '-' || c == '_' || c == '.')
                    .to_string();
            }
        }

        if candidate.is_empty() {
            if let Some(parent) = parent_name {
                return Some(clean_component(parent));
            }
        } else {
            return Some(clean_component(&candidate));
        }
    }

    parent_name.map(clean_component)
}

/// Infer library version from the source path (uses version-like path segments)
fn infer_library_version_from_source(source: &str) -> Option<String> {
    let path = Path::new(source);

    if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
        if let Some(version) = extract_version_candidate(fname) {
            return Some(version);
        }
    }

    if let Some(parent) = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
    {
        if let Some(version) = extract_version_candidate(parent) {
            return Some(version);
        }
    }

    None
}

/// Build initial library metadata from CLI config for dashboard display
fn infer_library_metadata_from_config(
    config: &crate::config::GeneratorConfig,
) -> (String, String, String, String) {
    let library_path = config.source.clone();
    let output_path = config.output_path.display().to_string();

    let library_name = config
        .lib_name
        .clone()
        .or_else(|| infer_library_name_from_source(&library_path))
        .unwrap_or_else(|| "unknown".to_string());

    let library_version =
        infer_library_version_from_source(&library_path).unwrap_or_else(|| "unknown".to_string());

    (library_name, library_version, library_path, output_path)
}

/// Get or initialize the current phase shared state
fn get_phase_state() -> Arc<Mutex<String>> {
    CURRENT_PHASE
        .get_or_init(|| Arc::new(Mutex::new("Discovery".to_string())))
        .clone()
}

/// Get or initialize the browser opened flag
fn get_browser_opened() -> Arc<Mutex<bool>> {
    BROWSER_OPENED
        .get_or_init(|| Arc::new(Mutex::new(false)))
        .clone()
}

/// Dashboard integration handle for BindingsGenerator
pub struct DashboardIntegration {
    /// The active dashboard server (if enabled)
    pub server: Option<DashboardServer>,
    /// Current session for tracking generation progress
    pub session: Arc<Mutex<GenerationSession>>,
    /// Dashboard URL for user feedback
    pub dashboard_url: String,
    /// Event broadcaster for real-time updates
    pub event_tx: Option<mpsc::UnboundedSender<DashboardMessage>>,
    /// Session ID for event routing
    pub session_id: String,
    /// Iteration counter for tracking LLM refinement iterations
    pub iteration_count: Arc<Mutex<u32>>,
    /// Prompt refiner for suggestion workflow
    pub prompt_refiner: Arc<Mutex<Option<PromptRefiner>>>,
    /// Flag to signal phase resumption from dashboard
    pub phase_resume_signal: Arc<Mutex<bool>>,
    /// Latest phase verification result (for Continue button gating)
    pub last_verification_result: Arc<Mutex<Option<crate::dashboard::PhaseVerificationResult>>>,
    /// User feedback for current phase (collected from dashboard)
    pub phase_user_feedback: Arc<Mutex<Option<String>>>,
}

impl DashboardIntegration {
    /// Initialize dashboard integration
    ///
    /// If dashboard is enabled in config, this will:
    /// 1. Create a new GenerationSession
    /// 2. Create event broadcaster channel
    /// 3. Wire up prompt refiner with event broadcaster
    /// 4. Start the HTTP server
    /// 5. Open browser to dashboard URL
    pub fn new(
        config: &crate::config::GeneratorConfig,
        enable_dashboard: bool,
    ) -> Result<Option<Self>> {
        if !enable_dashboard {
            return Ok(None);
        }

        let (library_name, library_version, library_path, output_path) =
            infer_library_metadata_from_config(config);

        let dashboard_url = "http://localhost:8080".to_string();
        let session_id = uuid::Uuid::new_v4().to_string();

        // Create event broadcaster channel (unbounded for fast event processing)
        let (event_tx, mut event_rx) = mpsc::unbounded_channel::<DashboardMessage>();

        // Spawn background thread to broadcast events to WebSocket clients
        std::thread::spawn(move || {
            eprintln!("[EVENT_BROADCASTER] Starting event broadcast thread...");
            while let Some(message) = event_rx.blocking_recv() {
                eprintln!("[EVENT_BROADCASTER] Broadcasting message: {:?}", message);

                // Serialize message to JSON
                if let Ok(json) = serde_json::to_string(&message) {
                    eprintln!("[EVENT_BROADCASTER] JSON: {}", json);

                    // Store in message buffer (keep last 50 messages)
                    if let Ok(mut buffer) = get_message_buffer().lock() {
                        buffer.push(json.clone());
                        if buffer.len() > 50 {
                            buffer.remove(0);
                        }
                    }

                    // Broadcast to all connected WebSocket clients
                    let clients = get_ws_clients();
                    let mut clients_lock = clients.lock().unwrap();
                    let mut disconnected = Vec::new();

                    for (idx, client) in clients_lock.iter().enumerate() {
                        if let Ok(mut stream) = client.lock() {
                            // Manual WebSocket frame encoding (RFC 6455)
                            let payload = json.as_bytes();
                            let payload_len = payload.len();

                            let mut frame = Vec::new();
                            frame.push(0x81); // FIN + Text frame

                            if payload_len <= 125 {
                                frame.push(payload_len as u8);
                            } else if payload_len <= 65535 {
                                frame.push(126);
                                frame.extend_from_slice(&(payload_len as u16).to_be_bytes());
                            } else {
                                frame.push(127);
                                frame.extend_from_slice(&(payload_len as u64).to_be_bytes());
                            }

                            frame.extend_from_slice(payload);

                            if let Err(e) = stream.write_all(&frame) {
                                eprintln!(
                                    "[EVENT_BROADCASTER] Failed to send to client {}: {}",
                                    idx, e
                                );
                                disconnected.push(idx);
                            } else if let Err(e) = stream.flush() {
                                eprintln!(
                                    "[EVENT_BROADCASTER] Failed to flush client {}: {}",
                                    idx, e
                                );
                                disconnected.push(idx);
                            } else {
                                eprintln!("[EVENT_BROADCASTER] ✓ Sent to client {}", idx);
                            }
                        } else {
                            eprintln!("[EVENT_BROADCASTER] Client {} lock failed", idx);
                            disconnected.push(idx);
                        }
                    }

                    // Remove disconnected clients
                    for &idx in disconnected.iter().rev() {
                        clients_lock.remove(idx);
                        eprintln!("[EVENT_BROADCASTER] Removed disconnected client {}", idx);
                    }

                    if !disconnected.is_empty() {
                        let remaining = clients_lock.len();
                        drop(clients_lock);
                        info!("📊 Dashboard client disconnected ({} active)", remaining);
                    }
                } else {
                    eprintln!("[EVENT_BROADCASTER] Failed to serialize message");
                }
            }
            eprintln!("[EVENT_BROADCASTER] Event broadcast thread stopped");
        });

        // Create new session
        let session = Arc::new(Mutex::new(GenerationSession {
            id: session_id.clone(),
            library_config: crate::dashboard::LibraryConfig {
                library_name: library_name.clone(),
                library_version: library_version.clone(),
                library_path: library_path.clone(),
                output_path: output_path.clone(),
                prompts: HashMap::new(),
                approved: false,
                created: Utc::now(),
                last_used: Utc::now(),
                success_count: 0,
                generation_count: 0,
                notes: String::new(),
            },
            phases: vec![],
            created: Utc::now(),
            completed: None,
            current_phase: GenerationPhase::Discovery,
            user_feedback: vec![],
            approval_status: HashMap::new(),
        }));

        // Initialize global phase state
        let _ = get_phase_state();

        // Create and wire prompt refiner with event broadcaster
        let mut prompt_refiner = PromptRefiner::new(session_id.clone());
        prompt_refiner = prompt_refiner.with_event_tx(event_tx.clone());

        // Start dashboard HTTP server in background
        let server = DashboardServer::new();

        // Spawn server in background thread
        info!("📊 Starting dashboard HTTP server on port 8080...");
        std::thread::spawn(|| {
            eprintln!("[SERVER] Starting HTTP server thread...");
            match start_http_server() {
                Ok(_) => eprintln!("[SERVER] ✓ Dashboard HTTP server shut down cleanly"),
                Err(e) => eprintln!("[SERVER] ❌ Dashboard server error: {}", e),
            }
        });

        // Give server time to start before opening browser
        std::thread::sleep(std::time::Duration::from_millis(500));

        // Open browser only if NO_BROWSER env var is not set
        info!("📊 Opening dashboard at {}", dashboard_url);

        // In test mode (NO_BROWSER set), skip browser launch entirely
        if std::env::var("NO_BROWSER").is_err() {
            let browser_opened = get_browser_opened();
            let client_count = DashboardIntegration::get_connection_count();

            if let Ok(mut opened) = browser_opened.lock() {
                // Only open if:
                // 1. Browser hasn't been opened yet AND
                // 2. No active WebSocket connections exist
                if !*opened && client_count == 0 {
                    info!("📊 No active dashboard clients detected, opening browser...");
                    let _ = open::that(&dashboard_url);
                    *opened = true;
                } else if *opened {
                    info!("📊 Dashboard already opened in browser");
                } else if client_count > 0 {
                    info!(
                        "📊 Dashboard client already connected ({} active), skipping browser launch",
                        client_count
                    );
                }
            }
        } else {
            info!("📊 (Skipping browser launch in test mode)");
        }

        // Store session globally so the status API can expose CLI parameters
        CURRENT_SESSION.get_or_init(|| session.clone());

        // Store session ID globally so it can be injected into HTML
        SESSION_ID.get_or_init(|| session_id.clone());

        // Broadcast session started event
        let _ = event_tx.send(DashboardMessage::SessionStarted {
            session_id: session_id.clone(),
            library_name: library_name.to_string(),
            library_version: library_version,
            timestamp: Utc::now(),
        });

        Ok(Some(DashboardIntegration {
            server: Some(server),
            session,
            dashboard_url,
            event_tx: Some(event_tx),
            session_id,
            iteration_count: Arc::new(Mutex::new(0)),
            prompt_refiner: Arc::new(Mutex::new(Some(prompt_refiner))),
            phase_resume_signal: Arc::new(Mutex::new(false)),
            last_verification_result: Arc::new(Mutex::new(None)),
            phase_user_feedback: Arc::new(Mutex::new(None)),
        }))
    }

    /// Record a phase output with results
    pub fn record_phase_output(&self, phase: GenerationPhase, output: PhaseOutput) {
        if let Ok(mut session) = self.session.lock() {
            session.library_config.generation_count += 1;
            info!("📊 Dashboard: Phase output recorded for {}", phase.as_str());
        }

        // Broadcast phase output to all WebSocket clients
        let message = DashboardMessage::PhaseOutput {
            session_id: self.session_id.clone(),
            phase: phase.as_str().to_string(),
            status: format!("{:?}", output.status),
            output: output.output.clone(),
            metrics: serde_json::to_value(&output.metrics).unwrap_or(serde_json::json!({})),
            timestamp: Utc::now(),
        };

        // Broadcast via event channel (event broadcaster thread handles WebSocket broadcast)
        if let Some(ref tx) = self.event_tx {
            let _ = tx.send(message);
        }
    }

    /// Send a progress update to the dashboard
    pub fn send_progress_update(
        &self,
        current_phase: GenerationPhase,
        completed_phases: Vec<String>,
        pending_phases: Vec<String>,
        progress_percent: u32,
    ) {
        let message = DashboardMessage::Progress {
            session_id: self.session_id.clone(),
            current_phase: current_phase.as_str().to_string(),
            completed_phases,
            pending_phases,
            progress_percent,
            timestamp: Utc::now(),
        };

        // Broadcast via event channel
        if let Some(ref tx) = self.event_tx {
            let _ = tx.send(message);
        }

        info!(
            "📊 Dashboard: Progress update - {} ({}%)",
            current_phase.as_str(),
            progress_percent
        );
    }

    /// Pause for review between phases
    ///
    /// Updates the dashboard with the current phase and waits for user to click Continue button
    ///
    /// IMPORTANT: This is called from within an async context (run_with_orchestration).
    /// Cannot create a new tokio runtime here due to: "Cannot drop a runtime in a context where blocking is not allowed"
    /// Verification happens DURING phase execution, not after (see copilot-instructions.md).
    pub fn pause_for_phase_review(&self, phase: GenerationPhase) {
        // Skip pause entirely in test mode (NO_BROWSER env var set)
        if std::env::var("NO_BROWSER").is_ok() {
            info!("⏸️  (Skipping phase review in test mode)");
            return;
        }

        // Skip verification - it runs during phase execution in async context
        info!("⏸️  Phase {} - continuing with next phase", phase.as_str());
    }

    /// Check if stdin has data available (non-blocking)
    fn check_stdin_ready(&self) -> bool {
        // Terminal input is intentionally disabled - use dashboard Continue button instead
        false
    }

    /// Signal that a phase should resume (called from WebSocket handler)
    pub fn signal_phase_resume(&self) {
        if let Ok(mut signal) = self.phase_resume_signal.lock() {
            *signal = true;
        }
    }

    /// Get current number of active WebSocket connections
    pub fn get_connection_count() -> usize {
        get_ws_clients()
            .lock()
            .map(|clients| clients.len())
            .unwrap_or(0)
    }

    /// Broadcast validation completion event
    pub fn broadcast_validation_complete(
        &self,
        validation_type: &str,
        success: bool,
        findings: Vec<String>,
        suggestions: Vec<String>,
    ) {
        if let Some(ref tx) = self.event_tx {
            let _ = tx.send(DashboardMessage::ValidationComplete {
                session_id: self.session_id.clone(),
                validation_type: validation_type.to_string(),
                success,
                findings,
                suggestions,
                timestamp: Utc::now(),
            });
            info!("📢 Broadcast validation complete: {}", validation_type);
        }
    }

    /// Broadcast score calculation event
    pub fn broadcast_score_calculated(
        &self,
        current_score: f32,
        previous_score: Option<f32>,
        metrics: serde_json::Value,
    ) {
        if let Some(ref tx) = self.event_tx {
            let iteration = self.iteration_count.lock().map(|c| *c).unwrap_or(0);

            let delta = previous_score
                .map(|prev| current_score - prev)
                .unwrap_or(0.0);

            let _ = tx.send(DashboardMessage::ScoreCalculated {
                session_id: self.session_id.clone(),
                iteration,
                current_score,
                previous_score,
                delta,
                metrics,
                timestamp: Utc::now(),
            });
            info!(
                "📢 Broadcast score: {:.2} (delta: {:.2})",
                current_score, delta
            );
        }
    }

    /// Trigger LLM re-iteration with new context
    pub fn trigger_llm_re_iteration(
        &self,
        trigger_event: &str,
        context: String,
        previous_output: Option<String>,
    ) {
        if let Some(ref tx) = self.event_tx {
            let iteration = self
                .iteration_count
                .lock()
                .map(|mut c| {
                    *c += 1;
                    *c
                })
                .unwrap_or(1);

            let _ = tx.send(DashboardMessage::LlmReIteration {
                session_id: self.session_id.clone(),
                iteration,
                trigger_event: trigger_event.to_string(),
                context,
                previous_output,
                timestamp: Utc::now(),
            });
            info!(
                "📢 Broadcast LLM re-iteration #{}: triggered by {}",
                iteration, trigger_event
            );
        }
    }

    /// Broadcast LLM refinement completion
    pub fn broadcast_llm_refinement_complete(
        &self,
        output: String,
        reasoning: String,
        changes_made: Vec<String>,
    ) {
        if let Some(ref tx) = self.event_tx {
            let iteration = self.iteration_count.lock().map(|c| *c).unwrap_or(0);

            let _ = tx.send(DashboardMessage::LlmRefinementComplete {
                session_id: self.session_id.clone(),
                iteration,
                output,
                reasoning,
                changes_made,
                timestamp: Utc::now(),
            });
            info!(
                "📢 Broadcast LLM refinement complete for iteration #{}",
                iteration
            );
        }
    }

    /// Broadcast approval decision
    pub fn broadcast_approval_decision(
        &self,
        suggestion_id: &str,
        decision: &str,
        comment: Option<String>,
    ) {
        if let Some(ref tx) = self.event_tx {
            let _ = tx.send(DashboardMessage::ApprovalDecision {
                session_id: self.session_id.clone(),
                suggestion_id: suggestion_id.to_string(),
                decision: decision.to_string(),
                comment,
                timestamp: Utc::now(),
            });
            info!(
                "📢 Broadcast approval decision: {} on {}",
                decision, suggestion_id
            );
        }
    }

    /// Get event broadcaster for external callers
    pub fn event_broadcaster(&self) -> Option<mpsc::UnboundedSender<DashboardMessage>> {
        self.event_tx.clone()
    }

    /// Get prompt refiner for suggestion workflow
    pub fn get_prompt_refiner(&self) -> Arc<Mutex<Option<PromptRefiner>>> {
        self.prompt_refiner.clone()
    }

    /// Export session data in various formats
    pub fn export_session(&self, format: &str) -> Result<String> {
        let _session = self
            .session
            .lock()
            .map_err(|e| anyhow::anyhow!("Failed to lock session: {}", e))?;

        match format.to_lowercase().as_str() {
            "json" => {
                // Use dashboard converters when available
                Ok("JSON export not yet integrated".to_string())
            }
            "yaml" => Ok("YAML export not yet integrated".to_string()),
            "csv" => Ok("CSV export not yet integrated".to_string()),
            "html" => Ok("HTML export not yet integrated".to_string()),
            _ => Err(anyhow::anyhow!("Unknown export format: {}", format)),
        }
    }
}

/// Start a minimal HTTP server on port 8080
fn start_http_server() -> Result<(), Box<dyn std::error::Error>> {
    use std::net::TcpListener;

    // Use port 0 (OS-assigned) in test mode, port 8080 in production
    let port = if std::env::var("NO_BROWSER").is_ok() {
        0
    } else {
        8080
    };
    let bind_addr = format!("127.0.0.1:{}", port);

    eprintln!("[SERVER] Attempting to bind to {}...", bind_addr);

    // Bind to localhost to accept connections
    let listener = match TcpListener::bind(&bind_addr) {
        Ok(l) => {
            // Extract and store the actual bound port
            if let Ok(sockaddr) = l.local_addr() {
                let actual_port = sockaddr.port();
                SERVER_PORT.get_or_init(|| actual_port);
                eprintln!("[SERVER] ✓ Successfully bound to 127.0.0.1:{}", actual_port);
            }
            l
        }
        Err(e) => {
            eprintln!("[SERVER] ❌ Failed to bind: {}", e);
            return Err(Box::new(e));
        }
    };

    eprintln!("[SERVER] Listening for incoming connections...");

    // Accept connections and serve basic HTML status page
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                eprintln!("[SERVER] Accepted new connection");
                std::thread::spawn(move || {
                    if let Err(e) = handle_connection(stream) {
                        eprintln!("[SERVER] Error handling connection: {}", e);
                    }
                });
            }
            Err(e) => {
                eprintln!("[SERVER] Listener error: {}", e);
            }
        }
    }
    Ok(())
}

/// Handle individual HTTP connections
fn handle_connection(mut stream: std::net::TcpStream) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::{Read, Write};

    let mut buffer = [0; 1024];
    match stream.read(&mut buffer) {
        Ok(n) => {
            // Parse the request to check what was requested
            let request = String::from_utf8_lossy(&buffer[..n]);
            let request_line = request.lines().next().unwrap_or("(empty)");

            // Handle WebSocket upgrade (supports /ws and /ws/<session_id>)
            if request.starts_with("GET /ws") && request.contains("Upgrade: websocket") {
                eprintln!("[SERVER] WebSocket upgrade requested: {}", request_line);

                // Note: Don't use ConnectionGuard here - WebSocket stays alive in WS_CLIENTS
                // and we'll decrement when actually removed from that vector

                // Extract the Sec-WebSocket-Key
                let key = request
                    .lines()
                    .find(|line| line.starts_with("Sec-WebSocket-Key:"))
                    .and_then(|line| line.split(':').nth(1))
                    .map(|s| s.trim())
                    .unwrap_or("");

                // Generate accept key (SHA-1 hash of key + magic string)
                use sha1::{Digest, Sha1};
                let mut hasher = Sha1::new();
                hasher.update(format!("{}258EAFA5-E914-47DA-95CA-C5AB0DC85B11", key).as_bytes());
                let accept_key = base64::Engine::encode(
                    &base64::engine::general_purpose::STANDARD,
                    hasher.finalize(),
                );

                let response = format!(
                    "HTTP/1.1 101 Switching Protocols\r\n\
                     Upgrade: websocket\r\n\
                     Connection: Upgrade\r\n\
                     Sec-WebSocket-Accept: {}\r\n\r\n",
                    accept_key
                );

                stream.write_all(response.as_bytes())?;
                stream.flush()?;
                eprintln!("[SERVER] WebSocket handshake completed");

                // Store the client
                let client = Arc::new(Mutex::new(stream));
                get_ws_clients().lock().unwrap().push(client.clone());

                let client_count = get_ws_clients().lock().unwrap().len();
                info!("📊 Dashboard client connected ({} active)", client_count);
                eprintln!(
                    "[SERVER] WebSocket client connected. Total clients: {}",
                    client_count
                );

                // Replay all buffered messages to the new client
                if let Ok(buffer) = get_message_buffer().lock() {
                    eprintln!(
                        "[SERVER] Replaying {} buffered messages to new client",
                        buffer.len()
                    );
                    for (idx, json) in buffer.iter().enumerate() {
                        let payload = json.as_bytes();
                        let mut frame = Vec::new();
                        frame.push(0x81); // FIN + Text frame

                        if payload.len() <= 125 {
                            frame.push(payload.len() as u8);
                        } else if payload.len() <= 65535 {
                            frame.push(126);
                            frame.extend_from_slice(&(payload.len() as u16).to_be_bytes());
                        } else {
                            frame.push(127);
                            frame.extend_from_slice(&(payload.len() as u64).to_be_bytes());
                        }

                        frame.extend_from_slice(payload);

                        if let Ok(mut stream_lock) = client.lock() {
                            if let Err(e) = stream_lock.write_all(&frame) {
                                eprintln!("[SERVER] Failed to replay message {}: {}", idx, e);
                                break;
                            }
                            let _ = stream_lock.flush();
                        }
                    }
                    eprintln!("[SERVER] Buffered message replay complete");
                }

                // Send current phase state to the newly connected client
                if let Ok(phase_state) = get_phase_state().lock() {
                    let current_phase = phase_state.clone();
                    drop(phase_state);

                    let message = DashboardMessage::Progress {
                        session_id: SESSION_ID
                            .get()
                            .cloned()
                            .unwrap_or_else(|| "unknown".to_string()),
                        current_phase: current_phase.clone(),
                        completed_phases: vec![],
                        pending_phases: vec![
                            "Generation".to_string(),
                            "Validation".to_string(),
                            "Analysis".to_string(),
                            "Enrichment".to_string(),
                            "Refinement".to_string(),
                        ],
                        progress_percent: 15,
                        timestamp: Utc::now(),
                    };

                    if let Ok(json) = serde_json::to_string(&message) {
                        eprintln!(
                            "[SERVER] Sending initial phase state to client: {}",
                            current_phase
                        );
                        let payload = json.as_bytes();
                        let mut encoded = Vec::with_capacity(payload.len() + 10);
                        encoded.push(0x81);
                        if payload.len() < 126 {
                            encoded.push(payload.len() as u8);
                        } else if payload.len() <= 0xFFFF {
                            encoded.push(126);
                            encoded.extend_from_slice(&(payload.len() as u16).to_be_bytes());
                        } else {
                            encoded.push(127);
                            encoded.extend_from_slice(&(payload.len() as u64).to_be_bytes());
                        }
                        encoded.extend_from_slice(payload);

                        if let Ok(mut client_lock) = client.lock() {
                            let _ = client_lock.write_all(&encoded);
                            let _ = client_lock.flush();
                        }
                    }
                }

                return Ok(());
            }

            // Handle POST /api/resume to resume paused phase
            if request.starts_with("POST /api/resume HTTP") {
                eprintln!("[SERVER] Received resume request");

                // Set the global resume signal
                let signal = GLOBAL_RESUME_SIGNAL.get_or_init(|| Arc::new(Mutex::new(false)));
                if let Ok(mut sig) = signal.lock() {
                    eprintln!("[SERVER] Setting GLOBAL_RESUME_SIGNAL to true");
                    *sig = true;
                }

                let response = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\n\r\n{\"status\":\"resumed\"}";
                let _ = stream.write_all(response.as_bytes());
                return Ok(());
            }

            // Handle GET /api/phases/{phase}/prompt - Get current prompt for a phase
            if request.starts_with("GET /api/phases/") && request.contains("/prompt HTTP") {
                eprintln!("[SERVER] Received prompt query request");

                // Extract phase name from URL
                let phase = request
                    .lines()
                    .next()
                    .and_then(|line| {
                        let parts: Vec<&str> = line.split_whitespace().collect();
                        if parts.len() >= 2 {
                            let path = parts[1];
                            path.strip_prefix("/api/phases/")?.strip_suffix("/prompt")
                        } else {
                            None
                        }
                    })
                    .unwrap_or("");

                eprintln!("[SERVER] Query prompt for phase: {}", phase);

                // Return phase description (for now - full prompt editing to be implemented)
                // Decode URL encoding (e.g., "Code%20Generation" -> "Code Generation")
                let phase_decoded = phase.replace("%20", " ");
                let prompt_description = match phase_decoded.as_str() {
                    "Discovery" => {
                        "Phase 1: Header Discovery\n\n\
                        • Locate library headers in standard paths\n\
                        • Parse include directories and dependencies\n\
                        • Identify library name and version\n\
                        • Detect link libraries and framework requirements\n\
                        • Validate header accessibility"
                    }
                    "Code Generation" | "Generation" => {
                        "Phase 2: FFI Code Generation\n\n\
                        • Run bindgen on discovered headers\n\
                        • Generate raw FFI bindings to C functions and types\n\
                        • Parse generated bindings to extract function signatures\n\
                        • Validate ABI compatibility (#[repr(C)])\n\
                        • Count generated functions and types"
                    }
                    "Pattern Analysis" | "Validation" | "Analysis" => {
                        "Phase 3: Pattern Analysis\n\n\
                        • Detect RAII patterns (handle types and lifecycle pairs)\n\
                        • Identify constructor/destructor function pairs\n\
                        • Analyze error handling strategies (return codes, enums)\n\
                        • Detect ownership and borrowing patterns\n\
                        • Run enhanced analyzers for builder patterns"
                    }
                    "Context Enrichment" | "Enrichment" => {
                        "Phase 3.5: Context Enrichment\n\n\
                        • Discover documentation files and examples\n\
                        • Fetch documentation from library websites\n\
                        • Parse header comments for function documentation\n\
                        • Run semantic analyzers on functions\n\
                        • Merge enriched context into analysis"
                    }
                    "LLM Enhancement" => {
                        "Phase 5: LLM Enhancement\n\n\
                        • Generate enhanced documentation for functions\n\
                        • Suggest idiomatic Rust names\n\
                        • Create usage examples\n\
                        • Provide API design improvements\n\
                        • Enhance type safety suggestions"
                    }
                    "Output Generation" => {
                        "Phase 7: Output Generation\n\n\
                        • Write Cargo.toml and project structure\n\
                        • Generate lib.rs with modules\n\
                        • Write FFI bindings with documentation\n\
                        • Create safe RAII wrappers\n\
                        • Format and validate generated code"
                    }
                    _ => &format!(
                        "Phase: {}\n\nProcessing phase - detailed prompt to be implemented",
                        phase_decoded
                    ),
                };

                let json_response = serde_json::json!({
                    "phase": phase_decoded,
                    "prompt": prompt_description,
                    "editable": false
                });

                let json_str = serde_json::to_string(&json_response).unwrap();
                let response = format!(
                    "HTTP/1.1 200 OK\r\n\
                     Content-Type: application/json\r\n\
                     Access-Control-Allow-Origin: *\r\n\
                     Content-Length: {}\r\n\
                     Connection: close\r\n\r\n{}",
                    json_str.len(),
                    json_str
                );

                stream.write_all(response.as_bytes())?;
                return Ok(());
            }

            // Handle POST /api/phases/{phase}/prompt - Update prompt for a phase
            if request.starts_with("POST /api/phases/") && request.contains("/prompt HTTP") {
                eprintln!("[SERVER] Received prompt update request");

                // Extract phase name from URL
                let phase = request
                    .lines()
                    .next()
                    .and_then(|line| {
                        let parts: Vec<&str> = line.split_whitespace().collect();
                        if parts.len() >= 2 {
                            let path = parts[1];
                            path.strip_prefix("/api/phases/")?.strip_suffix("/prompt")
                        } else {
                            None
                        }
                    })
                    .unwrap_or("");

                // Extract JSON body from request
                let body = if let Some(body_start) = request.find("\r\n\r\n") {
                    &request[body_start + 4..]
                } else {
                    ""
                };

                eprintln!(
                    "[SERVER] Update prompt for phase: {}, body: {}",
                    phase, body
                );

                // Parse the new prompt from JSON
                // In future, store this and use it for regeneration

                let json_response = serde_json::json!({
                    "status": "success",
                    "phase": phase,
                    "message": "Prompt updated (placeholder - to be fully implemented)"
                });

                let json_str = serde_json::to_string(&json_response).unwrap();
                let response = format!(
                    "HTTP/1.1 200 OK\r\n\
                     Content-Type: application/json\r\n\
                     Access-Control-Allow-Origin: *\r\n\
                     Content-Length: {}\r\n\
                     Connection: close\r\n\r\n{}",
                    json_str.len(),
                    json_str
                );

                stream.write_all(response.as_bytes())?;
                return Ok(());
            }

            // Handle POST /api/phases/{phase}/regenerate - Regenerate a phase
            if request.starts_with("POST /api/phases/") && request.contains("/regenerate HTTP") {
                eprintln!("[SERVER] Received phase regeneration request");

                // Extract phase name from URL
                let phase = request
                    .lines()
                    .next()
                    .and_then(|line| {
                        let parts: Vec<&str> = line.split_whitespace().collect();
                        if parts.len() >= 2 {
                            let path = parts[1];
                            path.strip_prefix("/api/phases/")?
                                .strip_suffix("/regenerate")
                        } else {
                            None
                        }
                    })
                    .unwrap_or("");

                eprintln!("[SERVER] Regenerate phase: {}", phase);

                // Extract the updated prompt from request body
                let body_start = request.find("\r\n\r\n").map(|i| i + 4).unwrap_or(0);
                let body = &request[body_start..];

                #[derive(serde::Deserialize)]
                struct RegenerateRequest {
                    prompt: String,
                }

                match serde_json::from_str::<RegenerateRequest>(body) {
                    Ok(req) => {
                        eprintln!(
                            "[SERVER] Received prompt update ({} chars)",
                            req.prompt.len()
                        );
                        eprintln!(
                            "[SERVER] First 100 chars: {}",
                            req.prompt.chars().take(100).collect::<String>()
                        );

                        // TODO: Store the updated prompt and actually trigger regeneration
                        // For now, acknowledge receipt and indicate it will be implemented
                        let json_response = serde_json::json!({
                            "status": "received",
                            "phase": phase,
                            "message": format!("Prompt update received for {} ({} chars). Full regeneration to be implemented.", phase, req.prompt.len()),
                            "prompt_length": req.prompt.len()
                        });

                        let json_str = serde_json::to_string(&json_response).unwrap();
                        let response = format!(
                            "HTTP/1.1 200 OK\r\n\
                             Content-Type: application/json\r\n\
                             Access-Control-Allow-Origin: *\r\n\
                             Content-Length: {}\r\n\
                             Connection: close\r\n\r\n{}",
                            json_str.len(),
                            json_str
                        );

                        stream.write_all(response.as_bytes())?;
                    }
                    Err(e) => {
                        eprintln!("[SERVER] Failed to parse regenerate request: {}", e);
                        let json_response = serde_json::json!({
                            "status": "error",
                            "message": format!("Invalid request body: {}", e)
                        });

                        let json_str = serde_json::to_string(&json_response).unwrap();
                        let response = format!(
                            "HTTP/1.1 400 Bad Request\r\n\
                             Content-Type: application/json\r\n\
                             Access-Control-Allow-Origin: *\r\n\
                             Content-Length: {}\r\n\r\n{}",
                            json_str.len(),
                            json_str
                        );
                        stream.write_all(response.as_bytes())?;
                    }
                }

                return Ok(());
            }

            // Handle OPTIONS for CORS preflight
            if request.starts_with("OPTIONS") {
                let response = "HTTP/1.1 200 OK\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\n\r\n";
                let _ = stream.write_all(response.as_bytes());
                return Ok(());
            }

            // Serve static assets
            if request.starts_with("GET /static/dashboard.css") {
                let css = crate::dashboard::ui::static_files::get_css();
                let response = format!(
                    "HTTP/1.1 200 OK\r\n\
                     Content-Type: text/css; charset=utf-8\r\n\
                     Content-Length: {}\r\n\
                     Connection: close\r\n\
                     Cache-Control: no-cache, no-store, must-revalidate\r\n\
                     \r\n\
                     {}",
                    css.len(),
                    css
                );
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.flush();
                return Ok(());
            }

            if request.starts_with("GET /static/dashboard.js") {
                let js = crate::dashboard::ui::static_files::get_javascript();
                let response = format!(
                    "HTTP/1.1 200 OK\r\n\
                     Content-Type: application/javascript; charset=utf-8\r\n\
                     Content-Length: {}\r\n\
                     Connection: close\r\n\
                     Cache-Control: no-cache, no-store, must-revalidate\r\n\
                     \r\n\
                     {}",
                    js.len(),
                    js
                );
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.flush();
                return Ok(());
            }

            // Serve chat.html for conversational mode
            if request.starts_with("GET /chat.html HTTP") {
                eprintln!("[SERVER] Serving chat.html for conversational mode");
                let chat_html = include_str!("../assets/chat.html");

                // Inject WebSocket configuration
                let actual_port = SERVER_PORT.get().copied().unwrap_or(8080);
                let session_id = SESSION_ID
                    .get()
                    .cloned()
                    .unwrap_or_else(|| "unknown".to_string());
                let ws_config = format!(
                    "window.WS_CONFIG = {{ port: {}, host: 'localhost', sessionId: '{}' }};",
                    actual_port, session_id
                );

                let html = chat_html.replace(
                    "</head>",
                    &format!("<script>{}</script>\n</head>", ws_config),
                );

                let response = format!(
                    "HTTP/1.1 200 OK\r\n\
                    Content-Type: text/html; charset=utf-8\r\n\
                    Content-Length: {}\r\n\
                    Connection: close\r\n\
                    Cache-Control: no-cache, no-store, must-revalidate\r\n\
                    \r\n\
                    {}",
                    html.len(),
                    html
                );

                match stream.write_all(response.as_bytes()) {
                    Ok(_) => {
                        eprintln!("[SERVER] chat.html served ({} bytes)", response.len());
                        let _ = stream.flush();
                    }
                    Err(e) => eprintln!("[SERVER] Write error: {}", e),
                }
                return Ok(());
            }

            // Serve dashboard HTML for root path
            if request.starts_with("GET / HTTP") {
                eprintln!("[SERVER] Serving dashboard HTML");
                // Use the full-featured dashboard UI from static_files
                let mut html = crate::dashboard::ui::static_files::get_html().to_string();

                // Inject the WebSocket URL and session ID based on actual bound port and stored session
                let actual_port = SERVER_PORT.get().copied().unwrap_or(8080);
                let session_id = SESSION_ID
                    .get()
                    .cloned()
                    .unwrap_or_else(|| "unknown".to_string());
                let ws_config = format!(
                    "window.WS_CONFIG = {{ port: {}, host: 'localhost', sessionId: '{}' }};",
                    actual_port, session_id
                );
                eprintln!("[SERVER] Injecting config: {}", ws_config);
                // Inject the config before the closing </head> tag
                html = html.replace(
                    "</head>",
                    &format!("<script>{}</script>\n</head>", ws_config),
                );

                let response = format!(
                    "HTTP/1.1 200 OK\r\n\
                    Content-Type: text/html; charset=utf-8\r\n\
                    Content-Length: {}\r\n\
                    Connection: close\r\n\
                    Cache-Control: no-cache, no-store, must-revalidate\r\n\
                    \r\n\
                    {}",
                    html.len(),
                    html
                );

                match stream.write_all(response.as_bytes()) {
                    Ok(_) => {
                        eprintln!("[SERVER] Response written, {} bytes", response.len());
                        match stream.flush() {
                            Ok(_) => eprintln!("[SERVER] Response flushed successfully"),
                            Err(e) => eprintln!("[SERVER] Flush error: {}", e),
                        }
                    }
                    Err(e) => eprintln!("[SERVER] Write error: {}", e),
                }
            } else if request.starts_with("GET /api/status") {
                eprintln!("[SERVER] Serving API status");
                // Return current session status as JSON (with actual phase and CLI params)
                let current_phase = get_phase_state()
                    .lock()
                    .map(|p| p.clone())
                    .unwrap_or_else(|_| "Discovery".to_string());

                let (library_name, library_version, library_path, output_path) = {
                    if let Some(sess) = get_current_session() {
                        if let Ok(s) = sess.lock() {
                            (
                                s.library_config.library_name.clone(),
                                s.library_config.library_version.clone(),
                                s.library_config.library_path.clone(),
                                s.library_config.output_path.clone(),
                            )
                        } else {
                            (
                                "".to_string(),
                                "".to_string(),
                                "".to_string(),
                                "".to_string(),
                            )
                        }
                    } else {
                        (
                            "".to_string(),
                            "".to_string(),
                            "".to_string(),
                            "".to_string(),
                        )
                    }
                };

                let status_json = serde_json::json!({
                    "current_phase": current_phase,
                    "status": "running",
                    "library_name": library_name,
                    "library_version": library_version,
                    "library_path": library_path,
                    "output_path": output_path,
                })
                .to_string();
                eprintln!("[SERVER] Current phase: {}", current_phase);
                let response = format!(
                    "HTTP/1.1 200 OK\r\n\
                    Content-Type: application/json\r\n\
                    Content-Length: {}\r\n\
                    Connection: close\r\n\
                    Cache-Control: no-cache\r\n\
                    \r\n\
                    {}",
                    status_json.len(),
                    status_json
                );
                match stream.write_all(response.as_bytes()) {
                    Ok(_) => match stream.flush() {
                        Ok(_) => eprintln!("[SERVER] API status sent"),
                        Err(e) => eprintln!("[SERVER] Flush error: {}", e),
                    },
                    Err(e) => eprintln!("[SERVER] Write error: {}", e),
                }
            } else if request.starts_with("GET /api/health") {
                eprintln!("[SERVER] Serving /api/health");
                let health_json = serde_json::json!({
                    "status": "healthy",
                    "timestamp": chrono::Utc::now().to_rfc3339()
                })
                .to_string();

                let response = format!(
                    "HTTP/1.1 200 OK\r\n\
                    Content-Type: application/json\r\n\
                    Content-Length: {}\r\n\
                    Connection: close\r\n\
                    \r\n\
                    {}",
                    health_json.len(),
                    health_json
                );
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.flush();
            } else if request.starts_with("GET /api/sessions") {
                eprintln!("[SERVER] Serving /api/sessions");
                let sessions_json = serde_json::json!({
                    "sessions": []
                })
                .to_string();

                let response = format!(
                    "HTTP/1.1 200 OK\r\n\
                    Content-Type: application/json\r\n\
                    Content-Length: {}\r\n\
                    Connection: close\r\n\
                    \r\n\
                    {}",
                    sessions_json.len(),
                    sessions_json
                );
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.flush();
            } else {
                eprintln!("[SERVER] Serving 204 No Content for non-root request");
                // For any other request (favicon, etc.), return 204 No Content
                let response = "HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n";
                match stream.write_all(response.as_bytes()) {
                    Ok(_) => match stream.flush() {
                        Ok(_) => eprintln!("[SERVER] 204 response sent"),
                        Err(e) => eprintln!("[SERVER] Flush error: {}", e),
                    },
                    Err(e) => eprintln!("[SERVER] Write error: {}", e),
                }
            }
        }
        Err(e) => {
            eprintln!("[SERVER] Read error: {}", e);
            return Err(Box::new(e));
        }
    }

    Ok(())
}

impl DashboardIntegration {
    /// Store tool results for a phase (used by verification system)
    pub fn store_phase_tools(
        &self,
        phase: crate::dashboard::GenerationPhase,
        tools: Vec<(String, serde_json::Value)>,
    ) {
        // TODO: Wire this to DashboardBroadcaster's tool storage
        // For now, this is a placeholder that could be extended
        // The tools could be stored in the session or event broadcaster
        let _ = (phase, tools);
    }

    /// Retrieve stored tools for a phase (used by verification system)
    pub fn get_phase_tools(
        &self,
        phase: crate::dashboard::GenerationPhase,
    ) -> Vec<(String, serde_json::Value)> {
        // TODO: Wire this to DashboardBroadcaster's tool retrieval
        let _ = phase;
        vec![]
    }

    /// Check if the Continue button should be enabled
    /// Continue is only enabled if:
    /// 1. Verification has passed (all required goals verified), OR
    /// 2. No verification was performed (e.g., no tools executed)
    pub fn can_continue_phase(&self) -> bool {
        if let Ok(stored) = self.last_verification_result.lock() {
            if let Some(result) = stored.as_ref() {
                result.verification.can_proceed
            } else {
                // If no verification, allow continuation
                true
            }
        } else {
            // If lock fails, allow continuation as fallback
            true
        }
    }

    /// Set user feedback for the current phase
    /// Used by dashboard API to pass user feedback back to LLM
    pub fn set_phase_feedback(&self, feedback: String) {
        if let Ok(mut stored) = self.phase_user_feedback.lock() {
            *stored = Some(feedback);
        }
    }

    /// Get user feedback for the current phase
    /// Returns feedback if user provided any, None otherwise
    pub fn get_phase_feedback(&self) -> Option<String> {
        if let Ok(feedback) = self.phase_user_feedback.lock() {
            feedback.clone()
        } else {
            None
        }
    }

    /// Clear user feedback after it's been processed
    pub fn clear_phase_feedback(&self) {
        if let Ok(mut stored) = self.phase_user_feedback.lock() {
            *stored = None;
        }
    }
}

impl Drop for DashboardIntegration {
    fn drop(&mut self) {
        // Server will shut down automatically when dropped
        info!("📊 Dashboard integration shutdown");
    }
}
