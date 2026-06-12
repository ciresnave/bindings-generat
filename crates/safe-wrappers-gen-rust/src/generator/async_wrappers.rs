//! Async wrapper generation for callback-based FFI functions
//!
//! Generates tokio-based async wrappers for functions with callback patterns

use std::fmt::Write;

/// Generate async wrapper for a callback-based function
pub fn generate_async_wrapper(
    wrapper_name: &str,
    ffi_function: &str,
    parameters: &[String],
    return_type: &str,
    callback_param: &str,
    has_user_data: bool,
    reasoning: &str,
) -> String {
    let mut code = String::new();

    let async_name = format!("{}_async", wrapper_name);

    // Filter out callback parameter and user_data from async signature
    let async_params: Vec<String> = parameters
        .iter()
        .filter(|p| {
            !p.starts_with(callback_param) && !p.contains("user_data") && !p.contains("userData")
        })
        .cloned()
        .collect();
    let param_list = async_params.join(", ");

    writeln!(
        &mut code,
        r#"
/// Async version of `{}`
/// 
/// {}
/// 
/// This async wrapper uses tokio channels to convert the callback-based
/// API into an async/await interface.
/// The `{}` callback parameter is handled internally.
pub async fn {}({}) -> Result<{}, Error> {{
    use tokio::sync::oneshot;
    
    // Create oneshot channel for result
    let (tx, rx) = oneshot::channel();
    
    // Box the sender to pass as user data
    let user_data = Box::new(tx);
    let user_data_ptr = Box::into_raw(user_data) as *mut std::ffi::c_void;
    
    // Call FFI with our callback
    unsafe {{
        {}(
            {},
            Some(async_callback_handler),
            user_data_ptr,
        )
    }}?;
    
    // Await the result from callback
    rx.await.map_err(|_| Error::CallbackFailed)?
}}

/// Callback handler for async wrapper
extern "C" fn async_callback_handler(
    result: {},
    user_data: *mut std::ffi::c_void,
) {{
    if user_data.is_null() {{
        return;
    }}
    
    // Reconstruct the sender from user data
    let tx = unsafe {{
        Box::from_raw(user_data as *mut tokio::sync::oneshot::Sender<{}>)
    }};
    
    // Send the result
    let _ = tx.send(result);
}}"#,
        wrapper_name,
        reasoning,
        callback_param,
        async_name,
        param_list,
        return_type,
        ffi_function,
        async_params.join(", "),
        return_type,
        return_type,
    )
    .unwrap();

    // Add alternative async wrapper if no user data param
    if !has_user_data {
        writeln!(
            &mut code,
            r#"
// Note: This async wrapper assumes the FFI function accepts a user_data parameter.
// If not available, you may need to use a global callback registry."#
        )
        .unwrap();
    }

    code
}

/// Generate async wrapper with better error handling  
pub fn generate_enhanced_async_wrapper(
    wrapper_name: &str,
    ffi_function: &str,
    return_type: &str,
    reasoning: &str,
    dependencies: &[String],
) -> String {
    let mut code = String::new();

    writeln!(
        &mut code,
        r#"
// Async wrapper dependencies: {}
// Add to Cargo.toml: tokio = {{ version = "1", features = ["sync"] }}"#,
        dependencies.join(", ")
    )
    .unwrap();

    writeln!(
        &mut code,
        r#"
/// Async version of `{}` (wraps `{}`)
/// 
/// {}
/// 
/// # Examples
/// 
/// ```rust
/// use tokio::runtime::Runtime;
/// 
/// let rt = Runtime::new()?;
/// rt.block_on(async {{
///     let result = {}_async(...).await?;
///     println!("Result: {{:?}}", result);
/// }})?;
/// ```
pub async fn {}_async(/* parameters */) -> Result<{}, Error> {{
    // Implementation depends on specific FFI function signature
    unimplemented!("Generated async wrapper - needs manual completion")
}}"#,
        wrapper_name, ffi_function, reasoning, wrapper_name, wrapper_name, return_type,
    )
    .unwrap();

    code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_async_wrapper() {
        let code = generate_async_wrapper(
            "register_callback",
            "ffi_register_callback",
            &vec!["handle".to_string()],
            "EventData",
            "callback",
            true,
            "Callback pattern detected",
        );

        assert!(code.contains("async fn register_callback_async"));
        assert!(code.contains("tokio::sync::oneshot"));
        assert!(code.contains("async_callback_handler"));
    }

    #[test]
    fn test_generate_enhanced_async_wrapper() {
        let code = generate_enhanced_async_wrapper(
            "device_notify",
            "ffi_device_notify",
            "NotifyResult",
            "High-confidence callback pattern",
            &vec!["tokio".to_string()],
        );

        assert!(code.contains("device_notify_async"));
        assert!(code.contains("tokio"));
        assert!(code.contains("Examples"));
    }
}
