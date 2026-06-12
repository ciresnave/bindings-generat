/// Phase Output Converters
///
/// This module provides serialization and conversion utilities for all dashboard phase outputs.
/// Supports multiple output formats (JSON, YAML, CSV) and handles conversion between different
/// internal representations and external formats.
use crate::dashboard::{
    ExecutionStatus, GenerationPhase, GenerationSession, PhaseOutput, PhasePrompt,
};
use chrono::Utc;
use serde_json::{Value as JsonValue, json};
use std::collections::HashMap;

/// Trait for converting phase outputs to various formats
pub trait PhaseOutputConverter {
    fn to_json(&self) -> Result<JsonValue, String>;
    fn to_json_string(&self) -> Result<String, String>;
    fn to_yaml(&self) -> Result<String, String>;
    fn to_csv(&self) -> Result<String, String>;
}

/// JSON converter for PhaseOutput
pub struct PhaseOutputJsonConverter;

impl PhaseOutputJsonConverter {
    /// Convert a PhaseOutput to JSON
    pub fn convert(output: &PhaseOutput) -> Result<JsonValue, String> {
        Ok(json!({
            "phase": output.phase.as_str(),
            "timestamp": output.timestamp.to_rfc3339(),
            "status": format!("{:?}", output.status).to_lowercase(),
            "output": output.output,
            "errors": output.errors,
            "warnings": output.warnings,
            "metrics": output.metrics,
            "duration_ms": output.duration_ms,
        }))
    }

    /// Convert multiple phase outputs to JSON array
    pub fn convert_batch(outputs: &[PhaseOutput]) -> Result<JsonValue, String> {
        let mut json_outputs = Vec::new();
        for output in outputs {
            json_outputs.push(Self::convert(output)?);
        }
        Ok(JsonValue::Array(json_outputs))
    }

    /// Convert a PhaseOutput to pretty-printed JSON string
    pub fn to_pretty_string(output: &PhaseOutput) -> Result<String, String> {
        Self::convert(output).and_then(|json| {
            serde_json::to_string_pretty(&json)
                .map_err(|e| format!("JSON serialization error: {}", e))
        })
    }
}

/// YAML converter for PhaseOutput
pub struct PhaseOutputYamlConverter;

impl PhaseOutputYamlConverter {
    /// Convert PhaseOutput to YAML string
    pub fn to_yaml_string(output: &PhaseOutput) -> Result<String, String> {
        let _json = PhaseOutputJsonConverter::convert(output)?;

        // Use serde_json as intermediary for YAML-like output
        let mut yaml_lines = Vec::new();
        yaml_lines.push(format!("phase: {}", output.phase.as_str()));
        yaml_lines.push(format!("timestamp: {}", output.timestamp.to_rfc3339()));
        yaml_lines.push(format!("status: {:?}", output.status).to_lowercase());
        yaml_lines.push(format!(
            "output: |\n  {}",
            output.output.replace('\n', "\n  ")
        ));

        if !output.errors.is_empty() {
            yaml_lines.push("errors:".to_string());
            for error in &output.errors {
                yaml_lines.push(format!("  - {}", error));
            }
        }

        if !output.warnings.is_empty() {
            yaml_lines.push("warnings:".to_string());
            for warning in &output.warnings {
                yaml_lines.push(format!("  - {}", warning));
            }
        }

        yaml_lines.push(format!("duration_ms: {}", output.duration_ms));

        Ok(yaml_lines.join("\n"))
    }
}

/// CSV converter for PhaseOutput
pub struct PhaseOutputCsvConverter;

impl PhaseOutputCsvConverter {
    /// Convert a single PhaseOutput to CSV row
    pub fn to_csv_row(output: &PhaseOutput) -> Result<String, String> {
        let phase = output.phase.as_str();
        let timestamp = output.timestamp.to_rfc3339();
        let status = format!("{:?}", output.status).to_lowercase();
        let output_text = output.output.replace('"', "\"\"").replace('\n', " ");
        let errors_text = output.errors.join("; ").replace('"', "\"\"");
        let warnings_text = output.warnings.join("; ").replace('"', "\"\"");
        let duration = output.duration_ms;

        Ok(format!(
            "\"{}\",\"{}\",\"{}\",\"{}\",\"{}\",\"{}\",{}",
            phase, timestamp, status, output_text, errors_text, warnings_text, duration
        ))
    }

    /// Convert multiple PhaseOutputs to CSV with header
    pub fn to_csv_table(outputs: &[PhaseOutput]) -> Result<String, String> {
        let mut csv_lines =
            vec!["Phase,Timestamp,Status,Output,Errors,Warnings,Duration(ms)".to_string()];

        for output in outputs {
            csv_lines.push(Self::to_csv_row(output)?);
        }

        Ok(csv_lines.join("\n"))
    }
}

/// Session summary converter - converts full session to various formats
pub struct SessionSummaryConverter;

impl SessionSummaryConverter {
    /// Convert a GenerationSession to JSON summary
    pub fn to_json_summary(session: &GenerationSession) -> Result<JsonValue, String> {
        Ok(json!({
            "session_id": session.id,
            "library_name": session.library_config.library_name,
            "created_at": session.created.to_rfc3339(),
            "completed_at": session.completed.as_ref().map(|dt| dt.to_rfc3339()),
            "status": format!("{:?}", session.current_phase).to_lowercase(),
            "total_phases": session.phases.len(),
            "phase_outputs": session.phases.iter()
                .map(|po| {
                    PhaseOutputJsonConverter::convert(po)
                        .unwrap_or(JsonValue::Null)
                })
                .collect::<Vec<_>>(),
            "approved_outputs": session.approval_status.iter()
                .map(|(phase, approved)| {
                    json!({
                        "phase": phase,
                        "approved": approved
                    })
                })
                .collect::<Vec<_>>(),
        }))
    }

    /// Convert session to JSON string
    pub fn to_json_string(session: &GenerationSession) -> Result<String, String> {
        Self::to_json_summary(session).and_then(|json| {
            serde_json::to_string_pretty(&json)
                .map_err(|e| format!("JSON serialization error: {}", e))
        })
    }

    /// Get session statistics in JSON format
    pub fn get_statistics_json(session: &GenerationSession) -> Result<JsonValue, String> {
        let total_phases = session.phases.len();
        let successful_phases = session
            .phases
            .iter()
            .filter(|po| po.status == ExecutionStatus::Success)
            .count();
        let failed_phases = session
            .phases
            .iter()
            .filter(|po| po.status == ExecutionStatus::Failed)
            .count();
        let total_errors: usize = session.phases.iter().map(|po| po.errors.len()).sum();
        let total_warnings: usize = session.phases.iter().map(|po| po.warnings.len()).sum();
        let total_duration_ms: u64 = session.phases.iter().map(|po| po.duration_ms).sum();

        Ok(json!({
            "session_id": session.id,
            "library_name": session.library_config.library_name,
            "total_phases": total_phases,
            "successful_phases": successful_phases,
            "failed_phases": failed_phases,
            "success_rate": if total_phases > 0 {
                (successful_phases as f64 / total_phases as f64) * 100.0
            } else {
                0.0
            },
            "total_errors": total_errors,
            "total_warnings": total_warnings,
            "total_duration_ms": total_duration_ms,
        }))
    }
}

/// Prompt history converter for exporting prompt iterations
pub struct PromptHistoryConverter;

impl PromptHistoryConverter {
    /// Convert a PhasePrompt to JSON
    pub fn to_json(prompt: &PhasePrompt) -> Result<JsonValue, String> {
        Ok(json!({
            "phase": prompt.phase.as_str(),
            "prompt": prompt.prompt,
            "timestamp": prompt.timestamp.to_rfc3339(),
            "version": prompt.version,
            "approved": prompt.approved,
            "effectiveness_score": prompt.effectiveness_score,
            "feedback_count": prompt.feedback.len(),
        }))
    }

    /// Convert multiple prompts to JSON array
    pub fn to_json_array(prompts: &[PhasePrompt]) -> Result<JsonValue, String> {
        let mut json_prompts = Vec::new();
        for prompt in prompts {
            json_prompts.push(Self::to_json(prompt)?);
        }
        Ok(JsonValue::Array(json_prompts))
    }

    /// Generate a comparison table between prompt versions
    pub fn compare_versions(prompts: &[PhasePrompt]) -> Result<JsonValue, String> {
        let mut grouped: HashMap<GenerationPhase, Vec<&PhasePrompt>> = HashMap::new();

        for prompt in prompts {
            grouped
                .entry(prompt.phase)
                .or_insert_with(Vec::new)
                .push(prompt);
        }

        let mut comparisons = Vec::new();
        for (phase, phase_prompts) in grouped {
            let mut sorted = phase_prompts;
            sorted.sort_by_key(|p| p.version);

            comparisons.push(json!({
                "phase": phase.as_str(),
                "versions": sorted.iter().map(|p| {
                    json!({
                        "version": p.version,
                        "prompt": p.prompt,
                        "effectiveness_score": p.effectiveness_score,
                        "approved": p.approved,
                        "timestamp": p.timestamp.to_rfc3339(),
                    })
                }).collect::<Vec<_>>(),
            }));
        }

        Ok(JsonValue::Array(comparisons))
    }
}

/// Export formatter for creating shareable reports
pub struct ExportFormatter;

impl ExportFormatter {
    /// Generate a comprehensive HTML report
    pub fn to_html_report(session: &GenerationSession) -> Result<String, String> {
        let _summary = SessionSummaryConverter::to_json_summary(session)?;
        let stats = SessionSummaryConverter::get_statistics_json(session)?;

        let html = format!(
            r#"<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Generation Report - {}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 20px; }}
        h1 {{ color: #333; }}
        .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 10px; margin: 20px 0; }}
        .stat-card {{ background: #f5f5f5; padding: 15px; border-radius: 8px; }}
        .stat-label {{ font-size: 0.9em; color: #666; }}
        .stat-value {{ font-size: 1.5em; font-weight: bold; color: #333; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background: #f5f5f5; font-weight: bold; }}
        .success {{ color: #28a745; }}
        .failed {{ color: #dc3545; }}
        .warning {{ color: #ffc107; }}
        pre {{ background: #f5f5f5; padding: 10px; border-radius: 4px; overflow-x: auto; }}
    </style>
</head>
<body>
    <h1>Generation Report: {}</h1>
    <p>Session ID: <code>{}</code></p>
    <p>Generated: {}</p>
    
    <h2>Statistics</h2>
    <div class="stats">
        <div class="stat-card">
            <div class="stat-label">Total Phases</div>
            <div class="stat-value">{}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Success Rate</div>
            <div class="stat-value">{:.1}%</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Total Errors</div>
            <div class="stat-value">{}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Total Duration</div>
            <div class="stat-value">{:.2}s</div>
        </div>
    </div>

    <h2>Phase Outputs</h2>
    <table>
        <thead>
            <tr>
                <th>Phase</th>
                <th>Status</th>
                <th>Duration</th>
                <th>Errors</th>
                <th>Output</th>
            </tr>
        </thead>
        <tbody>
            {}
        </tbody>
    </table>
</body>
</html>"#,
            session.library_config.library_name,
            session.library_config.library_name,
            session.id,
            Utc::now().to_rfc3339(),
            stats["total_phases"],
            stats["success_rate"],
            stats["total_errors"],
            stats["total_duration_ms"].as_u64().unwrap_or(0) as f64 / 1000.0,
            Self::generate_phase_rows(session)?
        );

        Ok(html)
    }

    fn generate_phase_rows(session: &GenerationSession) -> Result<String, String> {
        let mut rows = Vec::new();
        for output in &session.phases {
            let status_class = match output.status {
                ExecutionStatus::Success => "success",
                ExecutionStatus::Failed => "failed",
                ExecutionStatus::Warning => "warning",
                _ => "default",
            };

            rows.push(format!(
                r#"<tr>
                    <td>{}</td>
                    <td class="{}">{:?}</td>
                    <td>{}ms</td>
                    <td>{}</td>
                    <td><pre>{}</pre></td>
                </tr>"#,
                output.phase.as_str(),
                status_class,
                output.status,
                output.duration_ms,
                output.errors.len(),
                output.output.chars().take(200).collect::<String>()
            ));
        }
        Ok(rows.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dashboard::LibraryConfig;

    fn create_test_phase_output() -> PhaseOutput {
        PhaseOutput {
            phase: GenerationPhase::Discovery,
            timestamp: Utc::now(),
            status: ExecutionStatus::Success,
            output: "Test output".to_string(),
            errors: vec!["Error 1".to_string()],
            warnings: vec!["Warning 1".to_string()],
            metrics: HashMap::from([("metric1".to_string(), json!(42))]),
            duration_ms: 1500,
        }
    }

    #[test]
    fn test_phase_output_to_json() {
        let output = create_test_phase_output();
        let result = PhaseOutputJsonConverter::convert(&output);
        assert!(result.is_ok());

        let json = result.unwrap();
        assert_eq!(json["phase"], "Discovery");
        assert_eq!(json["status"], "success");
        assert_eq!(json["duration_ms"], 1500);
    }

    #[test]
    fn test_phase_output_to_json_string() {
        let output = create_test_phase_output();
        let result = PhaseOutputJsonConverter::to_pretty_string(&output);
        assert!(result.is_ok());

        let json_str = result.unwrap();
        assert!(json_str.contains("Discovery"));
        assert!(json_str.contains("success"));
        assert!(json_str.contains("Test output"));
    }

    #[test]
    fn test_batch_conversion() {
        let outputs = vec![create_test_phase_output(), create_test_phase_output()];

        let result = PhaseOutputJsonConverter::convert_batch(&outputs);
        assert!(result.is_ok());

        let json = result.unwrap();
        assert!(json.is_array());
        assert_eq!(json.as_array().unwrap().len(), 2);
    }

    #[test]
    fn test_phase_output_to_yaml() {
        let output = create_test_phase_output();
        let result = PhaseOutputYamlConverter::to_yaml_string(&output);
        assert!(result.is_ok());

        let yaml = result.unwrap();
        assert!(yaml.contains("phase: Discovery"));
        assert!(yaml.contains("status: success"));
        assert!(yaml.contains("duration_ms: 1500"));
    }

    #[test]
    fn test_phase_output_to_csv_row() {
        let output = create_test_phase_output();
        let result = PhaseOutputCsvConverter::to_csv_row(&output);
        assert!(result.is_ok());

        let csv = result.unwrap();
        assert!(csv.contains("Discovery"));
        assert!(csv.contains("success"));
        assert!(csv.contains("1500"));
    }

    #[test]
    fn test_csv_table_with_header() {
        let outputs = vec![create_test_phase_output(), create_test_phase_output()];

        let result = PhaseOutputCsvConverter::to_csv_table(&outputs);
        assert!(result.is_ok());

        let csv = result.unwrap();
        assert!(csv.contains("Phase,Timestamp,Status,Output,Errors,Warnings,Duration(ms)"));
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines.len(), 3); // header + 2 rows
    }

    #[test]
    fn test_prompt_to_json() {
        let prompt = PhasePrompt {
            phase: GenerationPhase::GenerationSys,
            prompt: "Generate code".to_string(),
            timestamp: Utc::now(),
            version: 1,
            approved: true,
            feedback: vec![],
            effectiveness_score: 0.95,
        };

        let result = PromptHistoryConverter::to_json(&prompt);
        assert!(result.is_ok());

        let json = result.unwrap();
        assert_eq!(json["phase"], "Generation-Sys");
        assert_eq!(json["version"], 1);
        assert_eq!(json["approved"], true);
    }

    #[test]
    fn test_prompt_version_comparison() {
        let prompts = vec![
            PhasePrompt {
                phase: GenerationPhase::GenerationSys,
                prompt: "v1".to_string(),
                timestamp: Utc::now(),
                version: 1,
                approved: false,
                feedback: vec![],
                effectiveness_score: 0.5,
            },
            PhasePrompt {
                phase: GenerationPhase::GenerationSys,
                prompt: "v2".to_string(),
                timestamp: Utc::now(),
                version: 2,
                approved: true,
                feedback: vec![],
                effectiveness_score: 0.95,
            },
        ];

        let result = PromptHistoryConverter::compare_versions(&prompts);
        assert!(result.is_ok());

        let json = result.unwrap();
        assert!(json.is_array());
        let arr = json.as_array().unwrap();
        assert_eq!(arr[0]["phase"], "Generation-Sys");
        assert_eq!(arr[0]["versions"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn test_export_formatter_html() {
        let session = GenerationSession {
            id: "test-session".to_string(),
            library_config: LibraryConfig {
                library_name: "TestLib".to_string(),
                library_version: "1.0".to_string(),
                library_path: "/test".to_string(),
                output_path: "/out".to_string(),
                prompts: HashMap::new(),
                approved: false,
                created: Utc::now(),
                last_used: Utc::now(),
                success_count: 0,
                generation_count: 0,
                notes: String::new(),
            },
            created: Utc::now(),
            completed: Some(Utc::now()),
            current_phase: GenerationPhase::Discovery,
            phases: vec![create_test_phase_output()],
            user_feedback: vec![],
            approval_status: HashMap::new(),
        };

        let result = ExportFormatter::to_html_report(&session);
        assert!(result.is_ok());

        let html = result.unwrap();
        assert!(html.contains("<!DOCTYPE html>"));
        assert!(html.contains("TestLib"));
        assert!(html.contains("test-session"));
    }

    #[test]
    fn test_session_summary_json() {
        let session = GenerationSession {
            id: "test-session".to_string(),
            library_config: LibraryConfig {
                library_name: "TestLib".to_string(),
                library_version: "1.0".to_string(),
                library_path: "/test".to_string(),
                output_path: "/out".to_string(),
                prompts: HashMap::new(),
                approved: false,
                created: Utc::now(),
                last_used: Utc::now(),
                success_count: 0,
                generation_count: 0,
                notes: String::new(),
            },
            created: Utc::now(),
            completed: Some(Utc::now()),
            current_phase: GenerationPhase::Discovery,
            phases: vec![create_test_phase_output()],
            user_feedback: vec![],
            approval_status: HashMap::new(),
        };

        let result = SessionSummaryConverter::to_json_summary(&session);
        assert!(result.is_ok());

        let json = result.unwrap();
        assert_eq!(json["session_id"], "test-session");
        assert_eq!(json["library_name"], "TestLib");
        assert_eq!(json["total_phases"], 1);
    }

    #[test]
    fn test_session_statistics() {
        let mut outputs = vec![create_test_phase_output()];
        outputs[0].status = ExecutionStatus::Success;

        let session = GenerationSession {
            id: "test-session".to_string(),
            library_config: LibraryConfig {
                library_name: "TestLib".to_string(),
                library_version: "1.0".to_string(),
                library_path: "/test".to_string(),
                output_path: "/out".to_string(),
                prompts: HashMap::new(),
                approved: false,
                created: Utc::now(),
                last_used: Utc::now(),
                success_count: 0,
                generation_count: 0,
                notes: String::new(),
            },
            created: Utc::now(),
            completed: Some(Utc::now()),
            current_phase: GenerationPhase::Discovery,
            phases: outputs,
            user_feedback: vec![],
            approval_status: HashMap::new(),
        };

        let result = SessionSummaryConverter::get_statistics_json(&session);
        assert!(result.is_ok());

        let stats = result.unwrap();
        assert_eq!(stats["total_phases"], 1);
        assert_eq!(stats["successful_phases"], 1);
        assert_eq!(stats["failed_phases"], 0);
    }

    #[test]
    fn test_csv_special_characters() {
        let mut output = create_test_phase_output();
        output.output = "Test with \"quotes\" and newlines\nhere".to_string();

        let result = PhaseOutputCsvConverter::to_csv_row(&output);
        assert!(result.is_ok());

        let csv = result.unwrap();
        // CSV format should properly escape quotes
        assert!(csv.contains("\"\"quotes\"\""));
    }

    #[test]
    fn test_yaml_multiline_output() {
        let mut output = create_test_phase_output();
        output.output = "Line 1\nLine 2\nLine 3".to_string();

        let result = PhaseOutputYamlConverter::to_yaml_string(&output);
        assert!(result.is_ok());

        let yaml = result.unwrap();
        assert!(yaml.contains("output: |"));
        assert!(yaml.contains("Line 1"));
        assert!(yaml.contains("Line 2"));
    }

    #[test]
    fn test_empty_phase_output() {
        let output = PhaseOutput {
            phase: GenerationPhase::Discovery,
            timestamp: Utc::now(),
            status: ExecutionStatus::Pending,
            output: String::new(),
            errors: vec![],
            warnings: vec![],
            metrics: HashMap::new(),
            duration_ms: 0,
        };

        let json_result = PhaseOutputJsonConverter::convert(&output);
        let csv_result = PhaseOutputCsvConverter::to_csv_row(&output);
        let yaml_result = PhaseOutputYamlConverter::to_yaml_string(&output);

        assert!(json_result.is_ok());
        assert!(csv_result.is_ok());
        assert!(yaml_result.is_ok());
    }

    #[test]
    fn test_multiple_errors_and_warnings() {
        let mut output = create_test_phase_output();
        output.errors = vec![
            "Error 1".to_string(),
            "Error 2".to_string(),
            "Error 3".to_string(),
        ];
        output.warnings = vec!["Warning 1".to_string(), "Warning 2".to_string()];

        let result = PhaseOutputJsonConverter::convert(&output);
        assert!(result.is_ok());

        let json = result.unwrap();
        assert_eq!(json["errors"].as_array().unwrap().len(), 3);
        assert_eq!(json["warnings"].as_array().unwrap().len(), 2);
    }
}
