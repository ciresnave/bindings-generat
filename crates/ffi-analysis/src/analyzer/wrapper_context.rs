//! Build rich context from WrapperInfo for LLM prompts

/// Build comprehensive JSON context for LLM from WrapperInfo
///
/// This cannot import WrapperInfo directly due to crate boundaries,
/// so it uses a generic approach with serde_json::Value
pub fn build_wrapper_context(wrapper_info_json: &serde_json::Value) -> String {
    if let Some(methods) = wrapper_info_json.get("methods").and_then(|m| m.as_object()) {
        let method_contexts: Vec<String> = methods
            .values()
            .map(|method| build_method_context(method))
            .collect();

        method_contexts.join("\n\n---\n\n")
    } else {
        String::new()
    }
}

/// Build context for a single method
fn build_method_context(method: &serde_json::Value) -> String {
    let wrapper_name = method
        .get("wrapper_name")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");

    let ffi_function = method
        .get("ffi_function")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");

    let confidence = method
        .get("confidence")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);

    let patterns = format_patterns(method.get("detected_patterns"));
    let transformations = format_transformations(method.get("transformations"));
    let categorization = format_categorization(method.get("categorization_reason"));

    format!(
        r#"=== Function Analysis ===
FFI Function: {}
Wrapper Name: {}
Confidence: {:.0}%

=== Detected Patterns ===
{}

=== Categorization ===
{}

=== Applied Transformations ===
{}

=== Questions for Enhancement ===
1. Is the wrapper name idiomatic and clear?
2. Should this have an async version? (Consider callback patterns)
3. Are there additional safety checks needed?
4. Would this benefit from a memory pool?
5. Are the parameter names clear?
6. What usage examples would help users?"#,
        ffi_function,
        wrapper_name,
        confidence * 100.0,
        patterns,
        categorization,
        transformations
    )
}

/// Format detected patterns for display
fn format_patterns(patterns: Option<&serde_json::Value>) -> String {
    if let Some(arr) = patterns.and_then(|v| v.as_array()) {
        if arr.is_empty() {
            return "No specific patterns detected".to_string();
        }

        arr.iter()
            .filter_map(|p| {
                if let Some(obj) = p.as_object() {
                    // Try to determine pattern type
                    if obj.contains_key("ReturnsErrorCode") {
                        Some(format_error_pattern(obj.get("ReturnsErrorCode")))
                    } else if obj.contains_key("CallbackAsync") {
                        Some(format_callback_pattern(obj.get("CallbackAsync")))
                    } else if obj.contains_key("StreamBased") {
                        Some(format_stream_pattern(obj.get("StreamBased")))
                    } else if obj.contains_key("MemoryAllocation") {
                        Some(format_memory_pattern(obj.get("MemoryAllocation")))
                    } else if obj.contains_key("WorkspaceQuery") {
                        Some(format_workspace_pattern(obj.get("WorkspaceQuery")))
                    } else {
                        Some(format!("- {:?}", p))
                    }
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        "No patterns information available".to_string()
    }
}

fn format_error_pattern(pattern: Option<&serde_json::Value>) -> String {
    if let Some(p) = pattern.and_then(|v| v.as_object()) {
        let error_type = p
            .get("error_type")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        let success = p
            .get("success_value")
            .and_then(|v| v.as_str())
            .unwrap_or("0");
        format!("- Returns error code: {} (success={})", error_type, success)
    } else {
        "- Returns error code".to_string()
    }
}

fn format_callback_pattern(pattern: Option<&serde_json::Value>) -> String {
    if let Some(p) = pattern.and_then(|v| v.as_object()) {
        let callback = p
            .get("callback_param")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        let user_data = p.get("user_data_param").and_then(|v| v.as_str());

        if let Some(ud) = user_data {
            format!(
                "- Callback async pattern (callback: {}, user_data: {})",
                callback, ud
            )
        } else {
            format!("- Callback async pattern (callback: {})", callback)
        }
    } else {
        "- Callback async pattern".to_string()
    }
}

fn format_stream_pattern(pattern: Option<&serde_json::Value>) -> String {
    if let Some(p) = pattern.and_then(|v| v.as_object()) {
        let stream_param = p
            .get("stream_param")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        format!("- Stream-based operation (param: {})", stream_param)
    } else {
        "- Stream-based operation".to_string()
    }
}

fn format_memory_pattern(pattern: Option<&serde_json::Value>) -> String {
    if let Some(p) = pattern.and_then(|v| v.as_object()) {
        let size_param = p
            .get("size_param")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        format!("- Memory allocation (size param: {})", size_param)
    } else {
        "- Memory allocation".to_string()
    }
}

fn format_workspace_pattern(pattern: Option<&serde_json::Value>) -> String {
    if let Some(p) = pattern.and_then(|v| v.as_object()) {
        let size_param = p
            .get("size_param")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        format!("- Workspace query (size param: {})", size_param)
    } else {
        "- Workspace query".to_string()
    }
}

/// Format transformations for display
fn format_transformations(transformations: Option<&serde_json::Value>) -> String {
    if let Some(arr) = transformations.and_then(|v| v.as_array()) {
        if arr.is_empty() {
            return "No transformations applied".to_string();
        }

        arr.iter()
            .map(|t| format!("- {:?}", t))
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        "No transformation information available".to_string()
    }
}

/// Format categorization reason
fn format_categorization(categorization: Option<&serde_json::Value>) -> String {
    if let Some(cat) = categorization {
        format!("{:?}", cat)
    } else {
        "Unknown categorization".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_format_error_pattern() {
        let pattern = json!({
            "error_type": "cudaError_t",
            "success_value": "0"
        });

        let formatted = format_error_pattern(Some(&pattern));
        assert!(formatted.contains("cudaError_t"));
        assert!(formatted.contains("success=0"));
    }

    #[test]
    fn test_format_callback_pattern() {
        let pattern = json!({
            "callback_param": "callbackFunc",
            "user_data_param": "userData"
        });

        let formatted = format_callback_pattern(Some(&pattern));
        assert!(formatted.contains("callbackFunc"));
        assert!(formatted.contains("userData"));
    }
}
