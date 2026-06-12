// src/dashboard/ui/static_files.rs
// Embedded HTML, CSS, and JavaScript for the dashboard UI

pub fn get_html() -> &'static str {
    r#"<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>bindings-generat Dashboard</title>
    <link rel="stylesheet" href="/static/dashboard.css">
    <script src="/static/dashboard.js" defer></script>
</head>
<body>
    <div class="dashboard-container">
        <!-- Header -->
        <header class="dashboard-header">
            <div class="header-content">
                <h1>📦 bindings-generat</h1>
                <p class="subtitle">Interactive Binding Generation Dashboard</p>
            </div>
            <div class="header-status">
                <div class="health-indicator" id="healthIndicator">🟡 Connecting...</div>
            </div>
        </header>

        <!-- Main Content -->
        <main class="dashboard-main">
            <!-- Session Panel -->
            <section class="session-panel">
                <div class="panel-header">
                    <h2>Generation Session</h2>
                </div>
                <div class="panel-content">
                    <form id="sessionForm" class="session-form">
                        <div class="form-group">
                            <label for="libraryName">Library Name:</label>
                            <input type="text" id="libraryName" placeholder="e.g., cuda, openssl" required>
                        </div>
                        <div class="form-group">
                            <label for="libraryVersion">Version:</label>
                            <input type="text" id="libraryVersion" placeholder="e.g., 9.16.0" required>
                        </div>
                        <div class="form-group">
                            <label for="libraryPath">Library Path:</label>
                            <input type="text" id="libraryPath" placeholder="/path/to/library" required>
                        </div>
                        <div class="form-group">
                            <label for="outputPath">Output Path:</label>
                            <input type="text" id="outputPath" placeholder="/output/path" required>
                        </div>
                        <button type="submit" class="btn btn-primary">Start Generation</button>
                    </form>
                </div>
            </section>

            <!-- Phase Pipeline -->
            <section class="phase-panel">
                <div class="panel-header">
                    <h2>Generation Pipeline</h2>
                </div>
                <div class="panel-content">
                    <div class="pipeline" id="pipeline">
                        <!-- Phase boxes inserted here by JavaScript -->
                    </div>
                    <!-- Continue button appears when a phase is paused -->
                    <div id="pausedPhaseControls" class="phase-controls" style="display: none; margin-top: 1rem; text-align: center;">
                        <p style="margin-bottom: 1rem; color: #ff9800; font-weight: 600;">⏸️ Phase paused for review</p>
                        <button id="continueButton" class="btn btn-primary">▶ Continue Generation</button>
                    </div>
                </div>
            </section>

            <!-- Output Panel -->
            <section class="output-panel">
                <div class="panel-header">
                    <h2>Phase Output</h2>
                    <div class="output-controls">
                        <button id="copyButton" class="btn btn-small">📋 Copy</button>
                        <button id="expandButton" class="btn btn-small">⛶ Expand</button>
                    </div>
                </div>
                <div class="panel-content">
                    <div id="outputContent" class="output-content">
                        <p class="placeholder">Select a phase to view its output</p>
                    </div>
                </div>
            </section>

            <!-- Prompt Editor Panel -->
            <section class="prompt-panel" style="display: none;">
                <div class="panel-header">
                    <h2>LLM Prompt</h2>
                    <div class="prompt-controls">
                        <button id="editPromptButton" class="btn btn-small">✏️ Edit</button>
                        <button id="savePromptButton" class="btn btn-small" style="display: none;">💾 Save</button>
                        <button id="cancelPromptButton" class="btn btn-small" style="display: none;">✖️ Cancel</button>
                        <button id="regenerateButton" class="btn btn-success" style="display: none;">🔄 Regenerate Phase</button>
                    </div>
                </div>
                <div class="panel-content">
                    <div id="promptDisplay" class="prompt-display">
                        <pre id="promptText"></pre>
                    </div>
                    <textarea id="promptEditor" class="prompt-editor" style="display: none;" rows="10"></textarea>
                </div>
            </section>

            <!-- Feedback Panel -->
            <section class="feedback-panel">
                <div class="panel-header">
                    <h2>User Feedback</h2>
                </div>
                <div class="panel-content">
                    <form id="feedbackForm" class="feedback-form" style="display: none;">
                        <div class="form-group">
                            <label for="feedbackText">What would you like changed?</label>
                            <textarea id="feedbackText" placeholder="Describe improvements..." rows="4" required></textarea>
                        </div>
                        <div class="form-group">
                            <label for="feedbackAuthor">Your Name:</label>
                            <input type="text" id="feedbackAuthor" placeholder="Your name" required>
                        </div>
                        <div class="form-actions">
                            <button type="submit" class="btn btn-success">Submit Feedback</button>
                            <button type="button" class="btn btn-secondary" id="cancelFeedback">Cancel</button>
                        </div>
                    </form>
                    <div id="feedbackDisplay" class="feedback-display">
                        <p class="placeholder">Select a phase and click "Feedback" to suggest improvements</p>
                    </div>
                </div>
            </section>

            <!-- Session Info Panel -->
            <section class="info-panel">
                <div class="panel-header">
                    <h2>Session Information</h2>
                </div>
                <div class="panel-content">
                    <div id="sessionInfo" class="session-info">
                        <p class="placeholder">Start a generation session to see information</p>
                    </div>
                </div>
            </section>
        </main>

        <!-- Status Bar -->
        <footer class="dashboard-footer">
            <div class="footer-content">
                <span id="statusMessage">Ready</span>
                <span id="progressIndicator" style="display: none;">Progress: <span id="progressPercent">0</span>%</span>
            </div>
        </footer>
    </div>

    <!-- Hidden elements for modal-like behaviors -->
    <div id="errorModal" class="modal" style="display: none;">
        <div class="modal-content">
            <h3>Error</h3>
            <p id="errorMessage"></p>
            <button class="btn btn-primary" onclick="document.getElementById('errorModal').style.display='none'">OK</button>
        </div>
    </div>
</body>
</html>"#
}

pub fn get_css() -> &'static str {
    r#"/* Dashboard Stylesheet */

:root {
    --primary-color: #0066cc;
    --success-color: #28a745;
    --error-color: #dc3545;
    --warning-color: #ffc107;
    --info-color: #17a2b8;
    --bg-color: #f5f5f5;
    --surface-color: #ffffff;
    --text-color: #333333;
    --border-color: #e0e0e0;
    --shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
}

* {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
}

body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
    background-color: var(--bg-color);
    color: var(--text-color);
    line-height: 1.6;
}

.dashboard-container {
    display: flex;
    flex-direction: column;
    min-height: 100vh;
}

/* Header */
.dashboard-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 2rem;
    box-shadow: var(--shadow);
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.header-content h1 {
    font-size: 2rem;
    margin-bottom: 0.5rem;
}

.subtitle {
    font-size: 0.95rem;
    opacity: 0.9;
}

.header-status {
    text-align: right;
}

.health-indicator {
    font-size: 0.9rem;
    padding: 0.5rem 1rem;
    background: rgba(255, 255, 255, 0.2);
    border-radius: 20px;
}

.health-indicator.healthy { color: #28a745; }
.health-indicator.warning { color: #ffc107; }
.health-indicator.error { color: #dc3545; }

/* Main Content */
.dashboard-main {
    flex: 1;
    padding: 2rem;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 2rem;
    max-width: 1400px;
    margin: 0 auto;
    width: 100%;
}

@media (max-width: 1200px) {
    .dashboard-main {
        grid-template-columns: 1fr;
    }
}

/* Panels */
.session-panel,
.phase-panel,
.output-panel,
.feedback-panel,
.info-panel {
    background: var(--surface-color);
    border-radius: 8px;
    box-shadow: var(--shadow);
    overflow: hidden;
    display: flex;
    flex-direction: column;
}

.panel-header {
    background: #f8f9fa;
    border-bottom: 1px solid var(--border-color);
    padding: 1rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.panel-header h2 {
    font-size: 1.1rem;
    margin: 0;
}

.output-controls {
    display: flex;
    gap: 0.5rem;
}

.panel-content {
    padding: 1.5rem;
    flex: 1;
    overflow-y: auto;
}

/* Forms */
.session-form,
.feedback-form {
    display: flex;
    flex-direction: column;
    gap: 1rem;
}

.form-group {
    display: flex;
    flex-direction: column;
}

.form-group label {
    margin-bottom: 0.5rem;
    font-weight: 600;
    font-size: 0.9rem;
}

.form-group input,
.form-group textarea {
    padding: 0.75rem;
    border: 1px solid var(--border-color);
    border-radius: 4px;
    font-family: inherit;
    font-size: 0.95rem;
}

.form-group input:focus,
.form-group textarea:focus {
    outline: none;
    border-color: var(--primary-color);
    box-shadow: 0 0 0 3px rgba(0, 102, 204, 0.1);
}

.form-actions {
    display: flex;
    gap: 0.5rem;
}

/* Buttons */
.btn {
    padding: 0.75rem 1.5rem;
    border: none;
    border-radius: 4px;
    font-size: 0.95rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.2s ease;
}

.btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
}

.btn-primary {
    background-color: var(--primary-color);
    color: white;
}

.btn-primary:hover {
    background-color: #0052a3;
}

.btn-success {
    background-color: var(--success-color);
    color: white;
}

.btn-success:hover {
    background-color: #218838;
}

.btn-secondary {
    background-color: #6c757d;
    color: white;
}

.btn-secondary:hover {
    background-color: #5a6268;
}

.btn-small {
    padding: 0.5rem 1rem;
    font-size: 0.85rem;
}

/* Pipeline */
.pipeline {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(100px, 1fr));
    gap: 0.5rem;
}

.phase-box {
    padding: 1rem;
    text-align: center;
    border-radius: 4px;
    cursor: pointer;
    transition: all 0.2s ease;
    border: 2px solid transparent;
}

.phase-box.pending {
    background-color: #f0f0f0;
    color: #666;
}

.phase-box.running {
    background-color: #fff3cd;
    color: #856404;
    border-color: var(--warning-color);
    animation: pulse 1s infinite;
}

.phase-box.success {
    background-color: #d4edda;
    color: #155724;
    border-color: var(--success-color);
}

.phase-box.failed {
    background-color: #f8d7da;
    color: #721c24;
    border-color: var(--error-color);
}

.phase-box.approved {
    background-color: #d1ecf1;
    color: #0c5460;
    border-color: var(--info-color);
}

.phase-box:hover {
    transform: translateY(-4px);
    box-shadow: var(--shadow);
}

.phase-name {
    font-weight: 600;
    font-size: 0.9rem;
    margin-bottom: 0.5rem;
}

.phase-status {
    font-size: 0.8rem;
    opacity: 0.8;
}

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.7; }
}

/* Output Content */
.output-content {
    background-color: #f5f5f5;
    border: 1px solid var(--border-color);
    border-radius: 4px;
    padding: 1rem;
    font-family: 'Courier New', monospace;
    font-size: 0.85rem;
    max-height: 400px;
    overflow-y: auto;
    white-space: pre-wrap;
    word-break: break-word;
}

.output-content.error {
    background-color: #fff5f5;
    color: #c53030;
    border-color: #fc8181;
}

.output-content.warning {
    background-color: #fffaf0;
    color: #7c2d12;
    border-color: #fed7aa;
}

.placeholder {
    color: #999;
    font-style: italic;
    text-align: center;
}

/* Session Info */
.session-info {
    display: grid;
    gap: 0.5rem;
}

.info-row {
    display: grid;
    grid-template-columns: 150px 1fr;
    gap: 1rem;
    padding: 0.5rem 0;
    border-bottom: 1px solid var(--border-color);
}

.info-label {
    font-weight: 600;
}

/* Prompt Editor */
.prompt-panel {
    background: white;
    border-radius: 8px;
    padding: 1.5rem;
    box-shadow: var(--shadow);
}

.prompt-controls {
    display: flex;
    gap: 0.5rem;
}

.prompt-display {
    background-color: #f5f5f5;
    border: 1px solid var(--border-color);
    border-radius: 4px;
    padding: 1rem;
    overflow: auto;
    max-height: 400px;
}

.prompt-display pre {
    margin: 0;
    white-space: pre-wrap;
    font-family: 'Monaco', 'Courier New', monospace;
    font-size: 0.9rem;
    line-height: 1.5;
}

.prompt-editor {
    width: 100%;
    font-family: 'Monaco', 'Courier New', monospace;
    font-size: 0.9rem;
    padding: 1rem;
    border: 2px solid var(--primary-color);
    border-radius: 4px;
    resize: vertical;
}

/* Footer */
.dashboard-footer {
    background: #f8f9fa;
    border-top: 1px solid var(--border-color);
    padding: 1rem 2rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.footer-content {
    display: flex;
    gap: 2rem;
    font-size: 0.9rem;
}

/* Modal */
.modal {
    position: fixed;
    top: 0;
    left: 0;
    right: 0;
    bottom: 0;
    background: rgba(0, 0, 0, 0.5);
    display: flex;
    justify-content: center;
    align-items: center;
    z-index: 1000;
}

.modal-content {
    background: white;
    padding: 2rem;
    border-radius: 8px;
    max-width: 400px;
    box-shadow: 0 10px 40px rgba(0, 0, 0, 0.3);
}

.modal-content h3 {
    margin-bottom: 1rem;
}

.modal-content p {
    margin-bottom: 1.5rem;
}

/* Responsive */
@media (max-width: 768px) {
    .dashboard-header {
        flex-direction: column;
        text-align: center;
    }

    .dashboard-main {
        padding: 1rem;
        gap: 1rem;
    }

    .panel-content {
        padding: 1rem;
    }
}
"#
}

pub fn get_javascript() -> &'static str {
    r#"// Dashboard Client Application

class Dashboard {
    constructor(config) {
        this.config = config || {};
        this.serverUrl = this.config.serverUrl || 'http://localhost:8080';
        this.wsUrl = this.config.wsUrl || 'ws://localhost:8080';
        this.sessionId = null;
        this.currentPhase = null;
        this.pausedPhase = null; // Track which phase is currently paused
        this.phases = ['Discovery', 'Generation', 'Validation', 'Analysis', 'Enrichment', 'Refinement'];
        this.phaseStatus = {};
        this.ws = null;
        this.currentPrompt = ''; // Store the current prompt
        this.promptEditing = false; // Track if we're editing
        
        this.init();
    }

    init() {
        this.setupEventListeners();
        this.setupPromptEditorListeners();
        this.prefillFromStatus();
        this.checkHealth();
        this.renderPipeline();
        // Try to load any existing active session on page load
        this.loadActiveSession();
    }

    async prefillFromStatus() {
        try {
            const response = await fetch('/api/status');
            if (!response.ok) return;
            const data = await response.json();

            const libNameInput = document.getElementById('libraryName');
            const libVersionInput = document.getElementById('libraryVersion');
            const libPathInput = document.getElementById('libraryPath');
            const outputPathInput = document.getElementById('outputPath');

            if (data.library_name && libNameInput) {
                libNameInput.value = data.library_name;
                libNameInput.readOnly = true;
            }
            if (data.library_version && libVersionInput) {
                libVersionInput.value = data.library_version;
                libVersionInput.readOnly = true;
            }
            if (data.library_path && libPathInput) {
                libPathInput.value = data.library_path;
                libPathInput.readOnly = true;
            }
            if (data.output_path && outputPathInput) {
                outputPathInput.value = data.output_path;
                outputPathInput.readOnly = true;
            }

            // If we have a library name/path, hide the session form submit button
            if (data.library_name && libNameInput) {
                const submitBtn = document.querySelector('#sessionForm button[type="submit"]');
                if (submitBtn) {
                    submitBtn.disabled = true;
                    submitBtn.textContent = 'Session Active';
                }
            }
        } catch (error) {
            // ignore prefill errors
        }
    }

    setupEventListeners() {
        // Form submissions
        document.getElementById('sessionForm')?.addEventListener('submit', (e) => this.startSession(e));
        document.getElementById('feedbackForm')?.addEventListener('submit', (e) => this.submitFeedback(e));
        document.getElementById('cancelFeedback')?.addEventListener('click', () => this.closeFeedbackForm());
        
        // Continue button for paused phases
        document.getElementById('continueButton')?.addEventListener('click', () => this.resumePhase());
        
        // Output controls
        document.getElementById('copyButton')?.addEventListener('click', () => this.copyOutput());
        document.getElementById('expandButton')?.addEventListener('click', () => this.expandOutput());
    }

    setupPromptEditorListeners() {
        // Prompt editor controls
        document.getElementById('editPromptButton')?.addEventListener('click', () => this.startEditingPrompt());
        document.getElementById('savePromptButton')?.addEventListener('click', () => this.savePrompt());
        document.getElementById('cancelPromptButton')?.addEventListener('click', () => this.cancelEditingPrompt());
        document.getElementById('regenerateButton')?.addEventListener('click', () => this.regeneratePhase());
    }

    async loadActiveSession() {
        try {
            // Check if session ID was injected by server
            if (window.WS_CONFIG && window.WS_CONFIG.sessionId && window.WS_CONFIG.sessionId !== 'unknown') {
                console.log('[Dashboard] Found injected session ID:', window.WS_CONFIG.sessionId);
                await this.loadSession(window.WS_CONFIG.sessionId);
                return;
            }
            
            console.log('[Dashboard] No injected session ID, trying API');
            // Fallback: try to get the list of active sessions
            const response = await fetch(`${this.serverUrl}/api/sessions`);
            if (!response.ok) {
                console.log('[Dashboard] No active sessions via API');
                return;
            }
            
            const data = await response.json();
            // Load the most recent session if any exist
            if (data.sessions && data.sessions.length > 0) {
                const sessionId = data.sessions[0];
                console.log('[Dashboard] Loading session from API:', sessionId);
                await this.loadSession(sessionId);
            }
        } catch (error) {
            console.log('No active session on page load');
        }
    }

    async loadSession(sessionId) {
        try {
            console.log('[Dashboard] Loading session:', sessionId);
            this.sessionId = sessionId;
            
            // Try to fetch session details, but don't fail if endpoint doesn't exist
            try {
                const response = await fetch(`${this.serverUrl}/api/sessions/${sessionId}`);
                if (response.ok) {
                    const data = await response.json();
                    
                    // Update phase statuses based on loaded session
                    if (data.completed_phases) {
                        data.completed_phases.forEach(phase => {
                            this.updatePhaseStatus(phase, 'success');
                        });
                    }
                    if (data.current_phase) {
                        this.updatePhaseStatus(data.current_phase, 'running');
                    }
                }
            } catch (err) {
                console.log('[Dashboard] Session API not available, proceeding without session details');
            }
            
            this.updateSessionInfo();
            console.log('[Dashboard] Session loaded, connecting WebSocket...');
            this.connectWebSocket();
        } catch (error) {
            console.error('[Dashboard] Failed to load session:', error);
        }
    }

    async checkHealth() {
        try {
            const response = await fetch(`${this.serverUrl}/api/health`);
            if (!response.ok) {
                console.log('[Dashboard] Health check failed: status', response.status);
                return;
            }
            const data = await response.json();
            this.setHealthStatus('healthy');
            console.log('[Dashboard] Server healthy');
        } catch (error) {
            console.log('[Dashboard] Health check failed:', error);
        }
    }

    requestCurrentStatus() {
        fetch(`${this.serverUrl}/api/status`)
            .then(response => response.ok ? response.json() : Promise.reject('Not OK'))
            .then(data => {
                if (data.current_phase) {
                    console.log('[Dashboard] Current phase from server:', data.current_phase);
                    this.updatePhaseStatus(data.current_phase, 'running');
                }
            })
            .catch(error => {
                console.log('[Dashboard] Failed to fetch current status:', error);
            });
    }

    setHealthStatus(status) {
        const indicator = document.getElementById('healthIndicator');
        if (!indicator) return;
        
        if (status === 'healthy') {
            indicator.textContent = '🟢 Connected';
            indicator.className = 'health-indicator healthy';
        } else if (status === 'warning') {
            indicator.textContent = '🟡 Connecting...';
            indicator.className = 'health-indicator warning';
        } else {
            indicator.textContent = '🔴 Disconnected';
            indicator.className = 'health-indicator error';
        }
    }

    renderPipeline() {
        const pipeline = document.getElementById('pipeline');
        if (!pipeline) return;
        
        pipeline.innerHTML = '';
        this.phases.forEach(phase => {
            const box = document.createElement('div');
            box.className = 'phase-box pending';
            box.dataset.phase = phase;
            box.innerHTML = `<div class="phase-name">${phase}</div><div class="phase-status">Pending</div>`;
            box.addEventListener('click', () => this.selectPhase(phase));
            pipeline.appendChild(box);
        });
    }

    async startSession(event) {
        event.preventDefault();
        
        const libraryName = document.getElementById('libraryName').value;
        const libraryVersion = document.getElementById('libraryVersion').value;
        const libraryPath = document.getElementById('libraryPath').value;
        const outputPath = document.getElementById('outputPath').value;
        
        try {
            const response = await fetch(`${this.serverUrl}/api/generation/start`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    library_name: libraryName,
                    library_version: libraryVersion,
                    library_path: libraryPath,
                    output_path: outputPath,
                })
            });
            
            if (!response.ok) throw new Error('Failed to start session');
            
            const data = await response.json();
            this.sessionId = data.session_id;
            
            this.updateStatus(`Session started: ${libraryName} ${libraryVersion}`);
            this.updateSessionInfo();
            this.connectWebSocket();
            
            // Reset form
            event.target.reset();
        } catch (error) {
            this.showError('Failed to start generation: ' + error.message);
        }
    }

    connectWebSocket() {
        if (!this.sessionId) {
            console.warn('[Dashboard] No sessionId set, skipping WebSocket connection');
            return;
        }
        
        try {
            // Use injected config if available, otherwise fall back to window.location.host
            let wsUrl;
            if (window.WS_CONFIG) {
                const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
                wsUrl = `${wsProtocol}//${window.WS_CONFIG.host}:${window.WS_CONFIG.port}/ws/${this.sessionId}`;
                console.log('[Dashboard] Using injected WS_CONFIG. URL:', wsUrl);
            } else {
                const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
                wsUrl = `${wsProtocol}//${window.location.host}/ws/${this.sessionId}`;
                console.log('[Dashboard] Using window.location.host. URL:', wsUrl);
            }
            
            console.log('[Dashboard] Attempting WebSocket connection...');
            this.ws = new WebSocket(wsUrl);
            
            this.ws.onopen = () => {
                console.log('[Dashboard] ✓ WebSocket connected');
                this.updateStatus('WebSocket connected');
                this.setHealthStatus('healthy');
                
                // Request current phase status via HTTP
                this.requestCurrentStatus();
            };
            
            this.ws.onmessage = (event) => {
                console.log('[Dashboard] Received message:', event.data);
                this.handleMessage(JSON.parse(event.data));
            };
            
            this.ws.onerror = (error) => {
                console.error('[Dashboard] ✗ WebSocket error:', error);
                this.setHealthStatus('error');
            };
            
            this.ws.onclose = () => {
                console.log('[Dashboard] WebSocket closed');
                this.setHealthStatus('warning');
            };
        } catch (error) {
            console.error('[Dashboard] ✗ WebSocket connection failed:', error);
        }
    }

    handleMessage(message) {
        switch (message.type) {
            case 'phase_started':
                this.onPhaseStarted(message);
                break;
            case 'phase_output':
                this.onPhaseOutput(message);
                break;
            case 'phase_error':
                this.onPhaseError(message);
                break;
            case 'phase_approved':
                this.onPhaseApproved(message);
                break;
            case 'progress':
                this.onProgress(message);
                break;
            case 'session_completed':
                this.onSessionCompleted(message);
                break;
        }
    }

    onPhaseStarted(message) {
        this.pausedPhase = message.phase;
        this.updatePhaseStatus(message.phase, 'running');
        this.updateStatus(`${message.phase} phase started...`);
        // Show the pause controls
        const pausedControls = document.getElementById('pausedPhaseControls');
        if (pausedControls) {
            pausedControls.style.display = 'block';
        }
    }

    async resumePhase() {
        if (!this.pausedPhase) return;
        
        try {
            // Send resume signal to the backend via HTTP POST
            const response = await fetch('/api/resume', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    phase: this.pausedPhase,
                    timestamp: new Date().toISOString(),
                }),
            });
            
            if (!response.ok) {
                throw new Error(`HTTP ${response.status}: ${response.statusText}`);
            }
            
            // Hide the pause controls
            const pausedControls = document.getElementById('pausedPhaseControls');
            if (pausedControls) {
                pausedControls.style.display = 'none';
            }
            
            this.updateStatus(`Resuming ${this.pausedPhase} phase...`);
            this.pausedPhase = null;
        } catch (error) {
            this.showError('Failed to resume phase: ' + error.message);
        }
    }

    onPhaseOutput(message) {
        this.updatePhaseStatus(message.phase, message.status === 'Success' ? 'success' : 'failed');
        
        // Automatically select this phase so its output is displayed
        this.selectPhase(message.phase);
        
        // Display the phase output
        this.displayPhaseOutput(message.phase, message.output, message.status);
        this.updateStatus(`${message.phase} phase completed`);
    }

    onPhaseError(message) {
        this.updatePhaseStatus(message.phase, 'failed');
        const errors = message.errors.join('\n');
        this.displayPhaseOutput(message.phase, errors, 'error');
        this.updateStatus(`${message.phase} phase failed`);
    }

    onPhaseApproved(message) {
        this.updatePhaseStatus(message.phase, 'approved');
        this.updateStatus(`${message.phase} phase approved`);
    }

    onProgress(message) {
        const percent = message.progress_percent || 0;
        const progressEl = document.getElementById('progressIndicator');
        const percentEl = document.getElementById('progressPercent');
        if (progressEl && percentEl) {
            progressEl.style.display = 'inline';
            percentEl.textContent = percent;
        }
        
        // Update phase status based on current_phase
        if (message.current_phase) {
            // Mark completed phases as success
            if (message.completed_phases) {
                message.completed_phases.forEach(phase => {
                    this.updatePhaseStatus(phase, 'success');
                });
            }
            
            // Mark current phase as running
            this.updatePhaseStatus(message.current_phase, 'running');
            
            // Mark pending phases as pending
            if (message.pending_phases) {
                message.pending_phases.forEach(phase => {
                    const box = document.querySelector(`.phase-box[data-phase="${phase}"]`);
                    if (box && !box.classList.contains('success') && !box.classList.contains('running')) {
                        box.className = 'phase-box pending';
                        box.querySelector('.phase-status').textContent = 'Pending';
                    }
                });
            }
        }
    }

    onSessionCompleted(message) {
        this.updateStatus(`Session completed: ${message.status}`);
        if (this.ws) this.ws.close();
    }

    updatePhaseStatus(phase, status) {
        const box = document.querySelector(`.phase-box[data-phase="${phase}"]`);
        if (!box) return;
        
        box.className = `phase-box ${status}`;
        const statusText = { running: 'Running...', success: 'Success', failed: 'Failed', approved: 'Approved' }[status] || status;
        box.querySelector('.phase-status').textContent = statusText;
        
        this.phaseStatus[phase] = status;
    }

    selectPhase(phase) {
        this.currentPhase = phase;
        document.querySelectorAll('.phase-box').forEach(box => box.style.opacity = '0.6');
        const selectedBox = document.querySelector(`.phase-box[data-phase="${phase}"]`);
        if (selectedBox) {
            selectedBox.style.opacity = '1';
        }
        
        // Show stored output for this phase if available
        if (this.phaseOutputs && this.phaseOutputs[phase]) {
            const { output, status } = this.phaseOutputs[phase];
            const outputEl = document.getElementById('outputContent');
            if (outputEl) {
                outputEl.textContent = output;
                outputEl.className = `output-content ${status === 'error' ? 'error' : status === 'warning' ? 'warning' : ''}`;
            }
        }
        
        // Load prompt for this phase
        this.loadPromptForPhase(phase);
        
        document.getElementById('feedbackForm').style.display = 'block';
    }

    displayPhaseOutput(phase, output, status) {
        const outputEl = document.getElementById('outputContent');
        if (!outputEl) return;
        
        // If this is for the currently selected phase, display it immediately
        if (phase === this.currentPhase) {
            outputEl.textContent = output;
            outputEl.className = `output-content ${status === 'error' ? 'error' : status === 'warning' ? 'warning' : ''}`;
        }
        
        // Store the output for this phase so it can be shown when user selects it
        if (!this.phaseOutputs) this.phaseOutputs = {};
        this.phaseOutputs[phase] = { output, status };
    }

    async submitFeedback(event) {
        event.preventDefault();
        
        if (!this.sessionId || !this.currentPhase) {
            this.showError('No active session or phase selected');
            return;
        }
        
        const feedback = document.getElementById('feedbackText').value;
        const author = document.getElementById('feedbackAuthor').value;
        
        try {
            // In a real implementation, this would send to the server
            this.updateStatus(`Feedback submitted for ${this.currentPhase}`);
            this.closeFeedbackForm();
        } catch (error) {
            this.showError('Failed to submit feedback: ' + error.message);
        }
    }

    closeFeedbackForm() {
        document.getElementById('feedbackForm').reset();
        document.getElementById('feedbackForm').style.display = 'none';
    }

    copyOutput() {
        const output = document.getElementById('outputContent').textContent;
        navigator.clipboard.writeText(output).then(() => {
            this.updateStatus('Output copied to clipboard');
        });
    }

    expandOutput() {
        const output = document.getElementById('outputContent');
        output.style.maxHeight = output.style.maxHeight === 'none' ? '400px' : 'none';
    }

    async updateSessionInfo() {
        if (!this.sessionId) return;
        
        try {
            const response = await fetch(`${this.serverUrl}/api/sessions/${this.sessionId}`);
            if (!response.ok) {
                console.log('[Dashboard] Session API not available, skipping update');
                return;
            }
            
            const data = await response.json();
            
            const infoEl = document.getElementById('sessionInfo');
            if (!infoEl) return;
            
            // Update phase statuses from session data
            if (data.completed_phases) {
                data.completed_phases.forEach(phase => {
                    if (this.phaseStatus[phase] !== 'success') {
                        this.updatePhaseStatus(phase, 'success');
                    }
                });
            }
            if (data.current_phase && data.current_phase !== 'None') {
                this.updatePhaseStatus(data.current_phase, 'running');
            }
            
            infoEl.innerHTML = `
                <div class="info-row">
                    <div class="info-label">Session ID:</div>
                    <div>${this.sessionId}</div>
                </div>
                <div class="info-row">
                    <div class="info-label">Library:</div>
                    <div>${data.library_name} ${data.library_version}</div>
                </div>
                <div class="info-row">
                    <div class="info-label">Current Phase:</div>
                    <div>${data.current_phase}</div>
                </div>
                <div class="info-row">
                    <div class="info-label">Progress:</div>
                    <div>${data.completed_phases.length} of ${data.completed_phases.length + data.pending_phases.length}</div>
                </div>
            `;
        } catch (error) {
            console.error('Failed to update session info:', error);
        }
    }

    updateStatus(message) {
        const statusEl = document.getElementById('statusMessage');
        if (statusEl) statusEl.textContent = message;
    }

    showError(message) {
        const modal = document.getElementById('errorModal');
        const errorMsg = document.getElementById('errorMessage');
        if (modal && errorMsg) {
            errorMsg.textContent = message;
            modal.style.display = 'flex';
        }
    }

    // Prompt editing methods
    async loadPromptForPhase(phase) {
        try {
            const response = await fetch(`${this.serverUrl}/api/phases/${encodeURIComponent(phase)}/prompt`);
            if (!response.ok) {
                console.error('[Dashboard] Failed to load prompt:', response.status);
                return;
            }
            
            const data = await response.json();
            this.currentPrompt = data.prompt || '';
            
            document.getElementById('promptText').textContent = this.currentPrompt;
            document.querySelector('.prompt-panel').style.display = 'block';
            
            console.log('[Dashboard] Loaded prompt for', phase);
        } catch (error) {
            console.error('[Dashboard] Error loading prompt:', error);
        }
    }

    startEditingPrompt() {
        this.promptEditing = true;
        
        document.getElementById('promptDisplay').style.display = 'none';
        document.getElementById('promptEditor').style.display = 'block';
        document.getElementById('promptEditor').value = this.currentPrompt;
        
        document.getElementById('editPromptButton').style.display = 'none';
        document.getElementById('savePromptButton').style.display = 'inline-block';
        document.getElementById('cancelPromptButton').style.display = 'inline-block';
        document.getElementById('regenerateButton').style.display = 'none';
    }

    cancelEditingPrompt() {
        this.promptEditing = false;
        
        document.getElementById('promptDisplay').style.display = 'block';
        document.getElementById('promptEditor').style.display = 'none';
        
        document.getElementById('editPromptButton').style.display = 'inline-block';
        document.getElementById('savePromptButton').style.display = 'none';
        document.getElementById('cancelPromptButton').style.display = 'none';
        document.getElementById('regenerateButton').style.display = 'inline-block';
    }

    async savePrompt() {
        const newPrompt = document.getElementById('promptEditor').value;
        
        try {
            const response = await fetch(`${this.serverUrl}/api/phases/${encodeURIComponent(this.currentPhase)}/prompt`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    prompt: newPrompt
                })
            });
            
            if (!response.ok) {
                this.showError('Failed to save prompt');
                return;
            }
            
            this.currentPrompt = newPrompt;
            document.getElementById('promptText').textContent = newPrompt;
            
            this.cancelEditingPrompt();
            this.updateStatus(`Prompt updated for ${this.currentPhase}`);
            
        } catch (error) {
            console.error('[Dashboard] Error saving prompt:', error);
            this.showError('Error saving prompt: ' + error.message);
        }
    }

    async regeneratePhase() {
        if (!this.currentPhase) return;
        
        if (!confirm(`Regenerate ${this.currentPhase} phase with the current prompt?`)) {
            return;
        }
        
        try {
            const response = await fetch(`${this.serverUrl}/api/phases/${encodeURIComponent(this.currentPhase)}/regenerate`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                }
            });
            
            if (!response.ok) {
                this.showError('Failed to regenerate phase');
                return;
            }
            
            const data = await response.json();
            this.updateStatus(`${this.currentPhase} phase regeneration started...`);
            
        } catch (error) {
            console.error('[Dashboard] Error regenerating phase:', error);
            this.showError('Error regenerating phase: ' + error.message);
        }
    }
}

// Initialize dashboard when page loads
let dashboard;
document.addEventListener('DOMContentLoaded', () => {
    dashboard = new Dashboard({
        serverUrl: window.location.origin,
        wsUrl: (window.location.protocol === 'https:' ? 'wss:' : 'ws:') + '//' + window.location.host,
    });
});
"#
}
