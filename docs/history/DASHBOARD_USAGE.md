# Dashboard Usage Guide

The Dashboard System provides a complete web-based interface for monitoring, managing, and optimizing bindings generation. This guide covers how to use all dashboard features.

## Table of Contents

1. [Getting Started](#getting-started)
2. [Dashboard Overview](#dashboard-overview)
3. [Session Management](#session-management)
4. [Monitoring Phases](#monitoring-phases)
5. [Prompt Refinement](#prompt-refinement)
6. [Configuration Management](#configuration-management)
7. [Data Export](#data-export)
8. [API Reference](#api-reference)

## Getting Started

### Starting the Dashboard

The dashboard automatically starts when you run bindings-generat:

```bash
# Generate bindings (dashboard starts automatically)
bindings-generat library.zip
```

By default, the dashboard is available at:
- **URL:** `http://localhost:8080`
- **WebSocket:** `ws://localhost:8080/ws/sessions/{session_id}`

### First-Time Setup

On first run, you'll see:

```
🎯 Dashboard Started
   Web UI: http://localhost:8080
   API: http://localhost:8080/api
   
✓ Using model: llama3.2:1b
✓ Output directory: ./bindings-output/
```

Open the URL in your browser to access the dashboard.

## Dashboard Overview

The dashboard displays:

### Main Interface

- **Session List** - All active and completed generation sessions
- **Phase Progress** - Visual timeline of generation phases
- **Real-Time Updates** - Live monitoring via WebSocket
- **Statistics** - Success rates, error counts, generation metrics
- **Controls** - Start/pause/restart sessions, refine prompts

### Key Sections

#### Session Header
```
Library: cudnn
Version: 8.6.0
Created: 2025-12-27 14:23:45 UTC
Status: Running (Phase 3/6: Analysis)
Progress: 50% (3 phases complete)
```

#### Phase Timeline
```
[✓] 1. Discovery      (0.5s) - Found 234 symbols
[✓] 2. Analysis       (1.2s) - Extracted 156 functions
[⏳] 3. Generation    (2.1s) - Generating bindings...
[ ] 4. Validation     (pending)
[ ] 5. Enrichment     (pending)
[ ] 6. Refinement     (pending)
```

#### Phase Details (click to expand)
```
Phase: Generation
Status: Running
Start Time: 2025-12-27 14:25:00 UTC
Elapsed: 45 seconds

Generated Modules:
- cudnn_api.rs (324 symbols, 12 KB)
- cudnn_types.rs (89 types, 8 KB)
- cudnn_errors.rs (45 error codes, 4 KB)

Messages (3):
⚠️  Warning: 12 functions have unsafe memory patterns
ℹ️  Info: Generated RAII wrappers for 45 create/destroy pairs
```

## Session Management

### Creating a New Session

1. Go to Dashboard Home
2. Click "New Session"
3. Select library source:
   - Upload ZIP/TAR.GZ file
   - Enter URL (GitHub releases, archives)
   - Choose from examples
4. Configure options:
   - Output directory
   - LLM model
   - Optimization level
   - Enable prompt refinement (recommended)
5. Click "Start Generation"

### Monitoring Active Sessions

**Real-Time Updates:**
- Phase progress updates every 100ms
- WebSocket automatically reconnects on disconnect
- Browser notification when phases complete (optional)

**Session Controls:**
- ⏸️ Pause - Pause current phase (can resume later)
- ⏹️ Stop - Cancel entire generation session
- 🔄 Retry - Retry failed phase with same settings
- ♻️ Regenerate - Start over with current configuration

### Viewing Session History

```
Recent Sessions:
1. cudnn-8.6.0 (Success) - Generated 2025-12-27 14:23
2. openssl-3.2.0 (Success) - Generated 2025-12-25 10:15
3. protobuf-3.24.0 (Success) - Generated 2025-12-22 16:42
```

Click a session to view:
- Full execution log
- Generated files
- All phase outputs
- Performance metrics
- Approval status

## Monitoring Phases

### Phase Details View

Click any phase card to expand and see:

#### Phase Output
```
Discovery Phase Results
========================

Discovered 234 symbols from headers
- 156 functions
- 45 types
- 33 constants

Library metadata:
- Name: CUDA Deep Neural Network Library (cuDNN)
- Version: 8.6.0
- URL: https://developer.nvidia.com/cudnn
```

#### Execution Metrics
```
Execution Time: 0.5 seconds
Memory Used: 12 MB
CPU: 45%
Status: Success ✓
```

#### Messages
```
Messages (3):

✓ Success
  Discovered comprehensive library documentation

⚠️ Warning
  5 private function symbols found (skipped)

ℹ️ Info
  Detected 3 dependency libraries (cuda, nccl, cublas)
```

### Error Handling

If a phase fails:

```
Generation Phase Failed ❌

Error: Bindgen compilation error
Details: libclang not found in system PATH

Suggestions:
1. Install libclang: apt-get install libclang-dev
2. Set LIBCLANG_PATH=/usr/lib/libclang.so
3. Retry phase

[Retry] [Skip] [Debug Info]
```

## Prompt Refinement

### Understanding Prompts

Prompts are the instructions given to the LLM for each phase. The dashboard lets you:
- View current prompts
- See generated alternatives
- Approve refined versions
- Track effectiveness

### Refinement Workflow

#### Step 1: View Current Prompt
```
Generation Phase Prompt
=======================

Current Prompt:
"Generate safe Rust wrapper for CUDA Deep Neural Network Library (cuDNN).
Create proper RAII patterns for resource management.
Handle error codes and convert to Rust Result types.
Add comprehensive documentation."

Effectiveness: 8.5/10
Uses: 5 times
Success Rate: 100%
```

#### Step 2: Request Suggestions
```
Click: "Suggest Improvements"

LLM Suggestions (3):
====================

1. Suggestion A (Score: 8.8)
   "Add example of RAII pattern, emphasize memory safety,
    include list of common error codes..."
   
2. Suggestion B (Score: 8.6)
   "Focus on wrapper types, clarify ownership rules,
    specify unsafe block requirements..."
    
3. Suggestion C (Score: 8.2)
   "Emphasize documentation generation, suggest builder
    pattern for complex configurations..."
```

#### Step 3: Approve Suggestion
```
Click: "Use Suggestion A"

[Confirmed] Using approved prompt for next generation...

Prompt Version:
- v1: Original (Effectiveness: 8.5)
- v2: Suggestion A (Approved) ← Current
- v3: (pending generation)
```

#### Step 4: Regenerate with New Prompt
```
Regenerating with improved prompt...
[████████░░] 80% - Generating bindings...

Comparing outputs:
- Functions improved: 12
- Documentation quality: +15%
- Code organization: +8%
- Effectiveness score: 8.8 (↑0.3)

[View Diff] [Use New] [Revert]
```

### Prompt Comparison

View how prompts differ:

```
Prompt Version Comparison
=========================

Version 1 (Original):
"Generate safe Rust wrapper for CUDA Deep Neural Network Library (cuDNN).
 Create proper RAII patterns for resource management."

Version 2 (Suggestion A):
"Generate safe Rust wrapper for CUDA Deep Neural Network Library (cuDNN).
 Create proper RAII patterns for resource management.
 ➕ Emphasize drop/cleanup for all resource types.
 ➕ List common error codes with examples."

Key Differences:
[●] Focus on RAII patterns
[●] Documentation emphasis
[✓] Include error code examples (NEW)
```

## Configuration Management

### Viewing Configuration

```
Generation Configuration
========================

Library Information:
- Name: cudnn
- Version: 8.6.0
- Library Path: ./cuda-install/lib/libcudnn.so
- Output Path: ./bindings-output/

Generation Settings:
- LLM Model: llama3.2:1b
- Optimization Level: 2 (Balanced)
- Include Examples: Yes
- Auto-contribute: Yes

Advanced:
- Sub-crate Splitting: Enabled
- RAII Detection: Enabled
- Documentation Generation: Enabled
```

### Updating Configuration

1. Click "Edit Configuration"
2. Modify desired fields
3. Click "Save Configuration"
4. Dashboard auto-saves for future sessions

### Configuration History

```
Configuration History
=====================

Current (2025-12-27 14:23):
- Model: llama3.2:1b
- Optimization: 2
- RAII Detection: Yes

Previous (2025-12-25 10:15):
- Model: llama3.2:1b
- Optimization: 1
- RAII Detection: No

Original (2025-12-22 16:42):
- Model: llama2:7b
- Optimization: 0
- RAII Detection: No

[View Diff] [Restore]
```

## Data Export

### Export Formats

The dashboard supports exporting session data in multiple formats:

#### JSON Export
```bash
# Export current session as JSON
GET /api/sessions/cudnn-8.6.0/export?format=json

Response:
{
  "session_id": "cudnn-8.6.0",
  "library_name": "cudnn",
  "created_at": "2025-12-27T14:23:45Z",
  "completed_at": "2025-12-27T14:35:12Z",
  "total_phases": 6,
  "phases": [
    {
      "phase": "Discovery",
      "status": "Success",
      "duration": 0.5,
      "outputs": {...}
    },
    ...
  ]
}
```

#### YAML Export
```bash
GET /api/sessions/cudnn-8.6.0/export?format=yaml

Response:
session_id: cudnn-8.6.0
library_name: cudnn
created_at: 2025-12-27T14:23:45Z
completed_at: 2025-12-27T14:35:12Z
total_phases: 6
phases:
  - phase: Discovery
    status: Success
    duration: 0.5
    outputs:
      symbols_found: 234
      ...
```

#### CSV Export
```bash
GET /api/sessions/cudnn-8.6.0/export?format=csv

Response:
phase,status,duration,symbols,functions,types,warnings,errors
Discovery,Success,0.5,234,156,45,0,0
Analysis,Success,1.2,156,0,0,12,0
Generation,Success,2.1,0,156,45,8,0
...
```

#### HTML Report
```bash
GET /api/sessions/cudnn-8.6.0/export?format=html

Response: Complete standalone HTML file with:
- Session summary
- Phase timeline
- Statistics dashboard
- Phase detail tables
- Performance metrics
```

### Using Export Data

#### For Documentation
```bash
# Export as HTML for sharing
curl http://localhost:8080/api/sessions/cudnn/export?format=html > cudnn-generation-report.html

# View in browser
open cudnn-generation-report.html
```

#### For Analysis
```bash
# Export as CSV for spreadsheet analysis
curl http://localhost:8080/api/sessions/cudnn/export?format=csv > cudnn-metrics.csv

# Open in Excel/Google Sheets for analysis
```

#### For Integration
```bash
# Export as JSON for programmatic use
curl http://localhost:8080/api/sessions/cudnn/export?format=json | jq .

# Process with your tools/scripts
```

## API Reference

### REST Endpoints

#### Session Management

```
GET    /api/sessions              - List all sessions
POST   /api/sessions              - Create new session
GET    /api/sessions/{id}         - Get session details
DELETE /api/sessions/{id}         - Delete session
```

#### Phase Operations

```
GET    /api/sessions/{id}/phases/{phase}    - Get phase output
POST   /api/sessions/{id}/phases/{phase}    - Execute phase
PUT    /api/sessions/{id}/phases/{phase}    - Update phase
```

#### Prompt Management

```
GET    /api/prompts/{id}          - Get prompt details
PUT    /api/prompts/{id}          - Update prompt
POST   /api/prompts/{id}/suggest  - Get suggestions
POST   /api/prompts/{id}/compare  - Compare versions
```

#### Configuration

```
GET    /api/configurations        - List configs
POST   /api/configurations        - Save config
PUT    /api/configurations/{id}   - Update config
GET    /api/configurations/{id}/history - View history
```

#### Feedback & Export

```
POST   /api/feedback              - Submit feedback
GET    /api/sessions/{id}/export  - Export data (format parameter)
GET    /api/statistics            - Get global statistics
```

### WebSocket Connection

```
ws://localhost:8080/ws/sessions/{session_id}
```

**Message Types:**

```json
{
  "type": "phase_started",
  "session_id": "cudnn-8.6.0",
  "phase": "Analysis",
  "timestamp": "2025-12-27T14:25:00Z"
}

{
  "type": "phase_progress",
  "session_id": "cudnn-8.6.0",
  "phase": "Analysis",
  "progress": 65,
  "message": "Analyzing 45 complex types..."
}

{
  "type": "phase_completed",
  "session_id": "cudnn-8.6.0",
  "phase": "Analysis",
  "status": "Success",
  "duration": 1.2,
  "output": {...}
}

{
  "type": "phase_error",
  "session_id": "cudnn-8.6.0",
  "phase": "Generation",
  "error": "Bindgen compilation failed",
  "details": "..."
}
```

## Tips & Best Practices

### Performance
- Close unused browser tabs to reduce WebSocket overhead
- Export data periodically for backup
- Clear browser cache if UI becomes unresponsive

### Quality
- Review prompts before generation runs
- Enable prompt refinement for better results
- Compare different prompt versions to find best approach

### Reproducibility
- Save configurations after successful runs
- Export HTML reports for documentation
- Track prompt versions in configuration history

### Troubleshooting
- Check browser console for errors (F12 → Console)
- Verify dashboard URL and port
- Check server logs for API errors
- Try disabling browser extensions that might interfere

## Advanced Usage

### Custom Prompts via API

```bash
# Create custom prompt and use it
curl -X PUT http://localhost:8080/api/prompts/generation \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Generate async-safe Rust wrappers...",
    "phase": "Generation"
  }'
```

### Batch Session Management

```bash
# Export all sessions as JSON
curl http://localhost:8080/api/sessions/export?format=json > all-sessions.json

# Analyze results
jq '.[] | {name: .library_name, duration: .duration}' all-sessions.json
```

### Real-Time Monitoring Script

```bash
# Monitor generation progress
while true; do
  curl -s http://localhost:8080/api/sessions/cudnn/phases/generation | jq .progress
  sleep 1
done
```

## Support

For issues or questions:
1. Check the [main README](README.md)
2. Review [ROADMAP.md](ROADMAP.md) for planned features
3. Check [GitHub Issues](https://github.com/bindingsgenerat/issues)
4. Review server logs for errors

---

**Last Updated:** December 27, 2025  
**Dashboard Version:** 1.0.0
