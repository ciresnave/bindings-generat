//! Typestate builder pattern generation for compile-time safety
//!
//! This module generates builders using the typestate pattern, where the
//! builder's type changes as fields are set, ensuring at compile time that
//! all required fields are provided before `build()` can be called.
//!
//! # Example Generated Code
//!

#![allow(clippy::collapsible_if, clippy::too_many_arguments)]
//! ```rust,ignore
//! // States for each required field
//! pub struct NeedWidth;
//! pub struct NeedHeight;
//! pub struct Ready;
//!
//! // Builder generic over state
//! pub struct WindowBuilder<State = NeedWidth> {
//!     width: Option<u32>,
//!     height: Option<u32>,
//!     _state: PhantomData<State>,
//! }
//!
//! impl WindowBuilder<NeedWidth> {
//!     pub fn new() -> Self { ... }
//!     pub fn width(self, width: u32) -> WindowBuilder<NeedHeight> { ... }
//! }
//!
//! impl WindowBuilder<NeedHeight> {
//!     pub fn height(self, height: u32) -> WindowBuilder<Ready> { ... }
//! }
//!
//! impl WindowBuilder<Ready> {
//!     pub fn build(self) -> Result<Window, Error> { ... }
//! }
//! ```
//!
//! This ensures `window.width(100).build()` fails to compile, while
//! `window.width(100).height(200).build()` succeeds.

use ffi_analysis::enrichment::context::FunctionContext;
use c_header_analyzer::FfiFunction;
use std::fmt::Write;
use tracing::debug;

/// Generates a typestate builder pattern for a constructor function.
///
/// Returns `None` if the function is not suitable for a typestate builder
/// (e.g., has fewer than 2 required parameters).
pub fn generate_typestate_builder(
    wrapper_name: &str,
    create_func: &FfiFunction,
    handle_type: &str,
    context: Option<&FunctionContext>,
) -> Option<String> {
    let params = &create_func.params;

    // Only generate builders for functions with multiple parameters
    if params.len() < 2 {
        debug!(
            "Skipping typestate builder for {}: only {} parameters",
            create_func.name,
            params.len()
        );
        return None;
    }

    // Validate this is actually a constructor/creator function for a handle type
    // Check if it returns the handle type or has an output parameter of the handle type
    let creates_handle = create_func.return_type.contains(handle_type)
        || create_func.params.first().is_some_and(|p| {
            (p.ty.contains("*mut") && p.ty.contains(handle_type))
                || (p.pointer_depth > 0 && p.pointer_mut.iter().any(|&m| m) && p.ty.contains(handle_type))
        });

    if !creates_handle {
        debug!(
            "Skipping typestate builder for {}: does not create/return handle type '{}'",
            create_func.name, handle_type
        );
        return None;
    }

    debug!(
        "Generating typestate builder for {} with {} parameters",
        wrapper_name,
        params.len()
    );

    let mut output = String::new();
    let wrapper_ident = crate::generator::wrappers::to_rust_type_name(wrapper_name);
    let builder_name = format!("{}Builder", wrapper_ident);

    // Check if first param is output parameter
    let has_output_param = create_func
        .params
        .first()
        .map(|p| {
            let is_pointer_to_handle = p.ty.contains("*mut") && p.ty.contains(handle_type);
            let is_pointer_param = p.pointer_depth > 0 && p.pointer_mut.iter().any(|&m| m);
            is_pointer_to_handle || is_pointer_param
        })
        .unwrap_or(false);

    // Get the actual parameters (skip output param if present)
    let builder_params: Vec<_> = if has_output_param {
        params.iter().skip(1).collect()
    } else {
        params.iter().collect()
    };

    if builder_params.is_empty() {
        return None;
    }

    // Determine which parameters are required vs optional based on enrichment context
    let required_params: Vec<_> = builder_params
        .iter()
        .enumerate()
        .filter(|(_, p)| is_required_param(p, context))
        .map(|(idx, p)| (idx, *p))
        .collect();

    // Only use typestate if there are at least 2 required parameters
    if required_params.len() < 2 {
        debug!(
            "Skipping typestate builder for {}: only {} required parameters",
            wrapper_name,
            required_params.len()
        );
        return None;
    }

    // Generate state marker types
    generate_state_markers(&mut output, &builder_name, &required_params).ok()?;

    // Generate builder struct
    generate_typestate_struct(
        &mut output,
        &builder_name,
        &wrapper_ident,
        &builder_params,
        context,
    )
    .ok()?;

    // Generate impl blocks for each state transition
    generate_state_impls(
        &mut output,
        &builder_name,
        &wrapper_ident,
        &builder_params,
        &required_params,
        create_func,
        has_output_param,
        handle_type,
        context,
    )
    .ok()?;

    // Add convenience method to main type
    writeln!(&mut output).ok()?;
    writeln!(&mut output, "impl {} {{", wrapper_ident).ok()?;
    writeln!(
        &mut output,
        "    /// Creates a new typestate builder for this type."
    )
    .ok()?;
    writeln!(
        &mut output,
        "    /// All required fields must be set before calling `build()`."
    )
    .ok()?;

    if let Some(ctx) = context {
        if let Some(perf) = &ctx.performance {
            if perf.complexity != ffi_analysis::analyzer::performance::ComplexityClass::Constant
                || !perf.warnings.is_empty()
            {
                writeln!(&mut output, "    ///").ok()?;
                writeln!(&mut output, "    /// # Performance").ok()?;
                writeln!(&mut output, "    /// Complexity: {:?}", perf.complexity).ok()?;
                if !perf.warnings.is_empty() {
                    writeln!(&mut output, "    /// Warnings:").ok()?;
                    for warning in &perf.warnings {
                        writeln!(&mut output, "    /// - {}", warning).ok()?;
                    }
                }
            }
        }
    }

    writeln!(&mut output, "    #[inline]").ok()?;

    // Get first required param to determine initial state
    let first_state = if let Some((_, first_param)) = required_params.first() {
        format!("Need{}", to_pascal_case(&first_param.name))
    } else {
        "Ready".to_string()
    };

    writeln!(
        &mut output,
        "    pub fn typestate_builder() -> {}<{}> {{",
        builder_name, first_state
    )
    .ok()?;
    writeln!(&mut output, "        {}::new()", builder_name).ok()?;
    writeln!(&mut output, "    }}").ok()?;
    writeln!(&mut output, "}}").ok()?;

    Some(output)
}

/// Determine if a parameter is required based on context
fn is_required_param(param: &c_header_analyzer::FfiParam, context: Option<&FunctionContext>) -> bool {
    // Check if parameter has preconditions that make it required
    if let Some(ctx) = context {
        if let Some(precond) = &ctx.preconditions {
            // Non-null parameters are required
            if precond.non_null_params.contains(&param.name) {
                return true;
            }

            // Parameters with non-zero constraints are required
            for p in &precond.preconditions {
                if p.parameter.as_ref() == Some(&param.name)
                    && p.description.to_lowercase().contains("non-zero")
                {
                    return true;
                }
            }
        }

        // Check numeric constraints
        if let Some(constraints) = &ctx.numeric_constraints {
            for constraint in &constraints.constraints {
                if constraint.parameter_name.as_ref() == Some(&param.name) {
                    // Parameters with constraints are likely required
                    if constraint.min_value.is_some()
                        || constraint.max_value.is_some()
                        || constraint.must_be_power_of_two
                        || matches!(
                            constraint.constraint_type,
                            ffi_analysis::analyzer::numeric_constraints::ConstraintType::NonZero
                                | ffi_analysis::analyzer::numeric_constraints::ConstraintType::Positive
                        )
                    {
                        return true;
                    }
                }
            }
        }
    }

    // Default: consider all parameters required (conservative approach)
    true
}

/// Generate state marker types
fn generate_state_markers(
    output: &mut String,
    _builder_name: &str,
    required_params: &[(usize, &c_header_analyzer::FfiParam)],
) -> Result<(), std::fmt::Error> {
    writeln!(output, "// Typestate marker types")?;
    writeln!(
        output,
        "// These zero-sized types track which fields have been set at compile time"
    )?;
    writeln!(output)?;

    // Generate a marker for each required parameter
    for (_, param) in required_params {
        let state_name = format!("Need{}", to_pascal_case(&param.name));
        writeln!(output, "/// Indicates {} has not been set yet", param.name)?;
        writeln!(output, "#[derive(Debug)]")?;
        writeln!(output, "pub struct {};", state_name)?;
        writeln!(output)?;
    }

    // Generate Ready state
    writeln!(output, "/// Indicates all required fields have been set")?;
    writeln!(output, "#[derive(Debug)]")?;
    writeln!(output, "pub struct Ready;")?;
    writeln!(output)?;

    Ok(())
}

/// Generate the typestate builder struct
fn generate_typestate_struct(
    output: &mut String,
    builder_name: &str,
    wrapper_name: &str,
    params: &[&c_header_analyzer::FfiParam],
    context: Option<&FunctionContext>,
) -> Result<(), std::fmt::Error> {
    writeln!(
        output,
        "/// Typestate builder for `{}` with compile-time validation",
        wrapper_name
    )?;
    writeln!(output, "///")?;
    writeln!(
        output,
        "/// The builder's type changes as required fields are set, ensuring"
    )?;
    writeln!(
        output,
        "/// at compile time that all required fields are provided before"
    )?;
    writeln!(output, "/// `build()` can be called.")?;

    // Add context documentation if available
    if let Some(ctx) = context {
        if let Some(semantic) = &ctx.semantic_group {
            writeln!(output, "///")?;
            if let Some(module) = &semantic.module {
                writeln!(output, "/// Module: {}", module)?;
            }
            if let Some(feature_set) = &semantic.feature_set {
                writeln!(output, "/// Features: {}", feature_set)?;
            }
        }
    }

    writeln!(output, "#[derive(Debug)]")?;
    writeln!(output, "pub struct {}<State = Ready> {{", builder_name)?;

    for param in params {
        let field_name = to_rust_field_name(&param.name);
        let field_type = to_rust_type(&param.ty);
        writeln!(output, "    {}: Option<{}>,", field_name, field_type)?;
    }

    writeln!(output, "    _state: std::marker::PhantomData<State>,")?;
    writeln!(output, "}}")?;
    writeln!(output)?;

    Ok(())
}

/// Generate impl blocks for state transitions
fn generate_state_impls(
    output: &mut String,
    builder_name: &str,
    wrapper_name: &str,
    all_params: &[&c_header_analyzer::FfiParam],
    required_params: &[(usize, &c_header_analyzer::FfiParam)],
    create_func: &FfiFunction,
    has_output_param: bool,
    _handle_type: &str,
    context: Option<&FunctionContext>,
) -> Result<(), std::fmt::Error> {
    // Generate impl for first state with new() method
    let first_state = if let Some((_, first_param)) = required_params.first() {
        format!("Need{}", to_pascal_case(&first_param.name))
    } else {
        "Ready".to_string()
    };

    writeln!(output, "impl {}<{}> {{", builder_name, first_state)?;
    writeln!(output, "    /// Create a new typestate builder")?;
    writeln!(output, "    #[inline]")?;
    writeln!(output, "    pub fn new() -> Self {{")?;
    writeln!(output, "        Self {{")?;
    for param in all_params {
        let field_name = to_rust_field_name(&param.name);
        writeln!(output, "            {}: None,", field_name)?;
    }
    writeln!(output, "            _state: std::marker::PhantomData,")?;
    writeln!(output, "        }}")?;
    writeln!(output, "    }}")?;
    writeln!(output, "}}")?;
    writeln!(output)?;

    // Generate impl for each state transition
    for (i, (_param_idx, param)) in required_params.iter().enumerate() {
        let current_state = format!("Need{}", to_pascal_case(&param.name));
        let next_state = if i + 1 < required_params.len() {
            format!("Need{}", to_pascal_case(&required_params[i + 1].1.name))
        } else {
            "Ready".to_string()
        };

        writeln!(output, "impl {}<{}> {{", builder_name, current_state)?;

        // Generate setter that transitions to next state
        generate_typestate_setter(output, param, &next_state, builder_name, context)?;

        // Also include setters for optional parameters (if any)
        for (opt_idx, opt_param) in all_params.iter().enumerate() {
            if !required_params.iter().any(|(idx, _)| idx == &opt_idx) {
                generate_optional_setter(output, opt_param, &current_state, builder_name, context)?;
            }
        }

        writeln!(output, "}}")?;
        writeln!(output)?;
    }

    // Generate impl for Ready state with build() method
    writeln!(output, "impl {}<Ready> {{", builder_name)?;

    // Add optional setters for Ready state too
    for (opt_idx, opt_param) in all_params.iter().enumerate() {
        if !required_params.iter().any(|(idx, _)| idx == &opt_idx) {
            generate_optional_setter(output, opt_param, "Ready", builder_name, context)?;
        }
    }

    // Generate build method
    generate_typestate_build_method(
        output,
        wrapper_name,
        all_params,
        required_params,
        create_func,
        has_output_param,
        context,
    )?;

    writeln!(output, "}}")?;

    Ok(())
}

/// Generate a setter method that transitions state
fn generate_typestate_setter(
    output: &mut String,
    param: &c_header_analyzer::FfiParam,
    next_state: &str,
    builder_name: &str,
    context: Option<&FunctionContext>,
) -> Result<(), std::fmt::Error> {
    let field_name = to_rust_field_name(&param.name);
    let field_type = to_rust_type(&param.ty);

    writeln!(output, "    /// Set {} (required)", field_name)?;
    writeln!(output, "    ///")?;
    writeln!(
        output,
        "    /// After calling this method, you can proceed to set the next required field"
    )?;
    writeln!(output, "    /// or call optional setters.")?;

    // Add constraints documentation
    add_constraint_docs(output, param, context)?;

    writeln!(output, "    #[inline]")?;
    writeln!(
        output,
        "    pub fn {}(mut self, value: {}) -> {}<{}> {{",
        field_name, field_type, builder_name, next_state
    )?;

    // Add validation
    add_validation_code(output, param, context)?;

    writeln!(output, "        self.{} = Some(value);", field_name)?;
    writeln!(output, "        {}<{}> {{", builder_name, next_state)?;

    // Transfer all fields to new state
    {
        let other_param = param;
        let fname = to_rust_field_name(&other_param.name);
        writeln!(output, "            {}: self.{},", fname, fname)?;
    }
    writeln!(output, "            _state: std::marker::PhantomData,")?;
    writeln!(output, "        }}")?;
    writeln!(output, "    }}")?;

    Ok(())
}

/// Generate a setter for optional parameters
fn generate_optional_setter(
    output: &mut String,
    param: &c_header_analyzer::FfiParam,
    _current_state: &str,
    _builder_name: &str,
    context: Option<&FunctionContext>,
) -> Result<(), std::fmt::Error> {
    let field_name = to_rust_field_name(&param.name);
    let field_type = to_rust_type(&param.ty);

    writeln!(output, "    /// Set {} (optional)", field_name)?;

    // Add constraints documentation
    add_constraint_docs(output, param, context)?;

    writeln!(output, "    #[inline]")?;
    writeln!(
        output,
        "    pub fn {}(mut self, value: {}) -> Self {{",
        field_name, field_type
    )?;

    // Add validation
    add_validation_code(output, param, context)?;

    writeln!(output, "        self.{} = Some(value);", field_name)?;
    writeln!(output, "        self")?;
    writeln!(output, "    }}")?;

    Ok(())
}

/// Add constraint documentation
fn add_constraint_docs(
    output: &mut String,
    param: &c_header_analyzer::FfiParam,
    context: Option<&FunctionContext>,
) -> Result<(), std::fmt::Error> {
    if let Some(ctx) = context {
        if let Some(constraints) = &ctx.numeric_constraints {
            for constraint in &constraints.constraints {
                if let Some(param_name) = &constraint.parameter_name
                    && param_name == &param.name {
                        writeln!(output, "    ///")?;
                        writeln!(output, "    /// # Constraints")?;

                        if let Some(min) = constraint.min_value {
                            writeln!(output, "    /// - Minimum value: {}", min)?;
                        }
                        if let Some(max) = constraint.max_value {
                            writeln!(output, "    /// - Maximum value: {}", max)?;
                        }
                        if constraint.must_be_power_of_two {
                            writeln!(output, "    /// - Must be a power of two")?;
                        }
                        if let Some(align) = constraint.alignment_bytes {
                            writeln!(output, "    /// - Must be aligned to {} bytes", align)?;
                        }
                    }
            }
        }
    }
    Ok(())
}

/// Add runtime validation code
fn add_validation_code(
    output: &mut String,
    param: &c_header_analyzer::FfiParam,
    context: Option<&FunctionContext>,
) -> Result<(), std::fmt::Error> {
    if let Some(ctx) = context {
        if let Some(constraints) = &ctx.numeric_constraints {
            for constraint in &constraints.constraints {
                if let Some(param_name) = &constraint.parameter_name
                    && param_name == &param.name {
                        if let (Some(min), Some(max)) = (constraint.min_value, constraint.max_value)
                        {
                            writeln!(
                                output,
                                "        assert!(value as i64 >= {} && value as i64 <= {}, \"{} must be between {} and {}\");",
                                min, max, param.name, min, max
                            )?;
                        } else if let Some(min) = constraint.min_value {
                            writeln!(
                                output,
                                "        assert!(value as i64 >= {}, \"{} must be >= {}\");",
                                min, param.name, min
                            )?;
                        } else if let Some(max) = constraint.max_value {
                            writeln!(
                                output,
                                "        assert!(value as i64 <= {}, \"{} must be <= {}\");",
                                max, param.name, max
                            )?;
                        }

                        if constraint.must_be_power_of_two {
                            writeln!(
                                output,
                                "        assert!(value.is_power_of_two(), \"{} must be a power of two\");",
                                param.name
                            )?;
                        }
                    }
            }
        }
    }
    Ok(())
}

/// Generate the build method for Ready state
fn generate_typestate_build_method(
    output: &mut String,
    wrapper_name: &str,
    all_params: &[&c_header_analyzer::FfiParam],
    required_params: &[(usize, &c_header_analyzer::FfiParam)],
    create_func: &FfiFunction,
    has_output_param: bool,
    context: Option<&FunctionContext>,
) -> Result<(), std::fmt::Error> {
    writeln!(output, "    /// Build the {} instance", wrapper_name)?;
    writeln!(output, "    ///")?;
    writeln!(
        output,
        "    /// All required fields are guaranteed to be set at compile time."
    )?;
    writeln!(output, "    ///")?;
    writeln!(output, "    /// # Errors")?;
    writeln!(output, "    ///")?;
    writeln!(
        output,
        "    /// Returns an error if the FFI call fails or validation fails."
    )?;

    // Add thread safety warnings
    if let Some(ctx) = context
        && let Some(thread_safety) = &ctx.thread_safety {
            if !thread_safety.trait_bounds.sync {
                writeln!(output, "    ///")?;
                writeln!(output, "    /// # Thread Safety")?;
                writeln!(
                    output,
                    "    /// ⚠️ Not thread-safe - requires external synchronization"
                )?;
            }
        }

    writeln!(output, "    use super::Error;")?;
    writeln!(
        output,
        "    pub fn build(self) -> Result<{}, Error> {{",
        wrapper_name
    )?;

    // Extract required parameters (guaranteed to be Some)
    writeln!(
        output,
        "        // Required parameters are guaranteed to be set"
    )?;
    for (_, param) in required_params {
        let field_name = to_rust_field_name(&param.name);
        writeln!(
            output,
            "        let {} = self.{}.expect(\"required field guaranteed by typestate\");",
            field_name, field_name
        )?;
    }

    // Extract optional parameters with defaults
    for (idx, param) in all_params.iter().enumerate() {
        if !required_params.iter().any(|(req_idx, _)| req_idx == &idx) {
            let field_name = to_rust_field_name(&param.name);
            // Provide sensible defaults based on type
            let default = get_default_value(&param.ty);
            writeln!(
                output,
                "        let {} = self.{}.unwrap_or({});",
                field_name, field_name, default
            )?;
        }
    }
    writeln!(output)?;

    // Call FFI function
    writeln!(output, "        unsafe {{")?;

    if has_output_param {
        writeln!(output, "            let mut handle = std::ptr::null_mut();")?;
        write!(
            output,
            "            let result = ffi::{}(&mut handle",
            create_func.name
        )?;
        for param in all_params {
            write!(output, ", {}", to_rust_field_name(&param.name))?;
        }
        writeln!(output, ");")?;
        writeln!(output)?;

        writeln!(output, "            if result != 0 {{")?;
        writeln!(output, "                Err(Error::FfiError(result))")?;
        writeln!(output, "            }} else if handle.is_null() {{")?;
        writeln!(output, "                Err(Error::NullPointer)")?;
        writeln!(output, "            }} else {{")?;
        writeln!(
            output,
            "                Ok({} {{ handle, _phantom: std::marker::PhantomData }})",
            wrapper_name
        )?;
        writeln!(output, "            }}")?;
    } else {
        write!(
            output,
            "            let handle = ffi::{}(",
            create_func.name
        )?;
        for (i, param) in all_params.iter().enumerate() {
            if i > 0 {
                write!(output, ", ")?;
            }
            write!(output, "{}", to_rust_field_name(&param.name))?;
        }
        writeln!(output, ");")?;
        writeln!(output)?;

        writeln!(output, "            if handle.is_null() {{")?;
        writeln!(output, "                Err(Error::NullPointer)")?;
        writeln!(output, "            }} else {{")?;
        writeln!(
            output,
            "                Ok({} {{ handle, _phantom: std::marker::PhantomData }})",
            wrapper_name
        )?;
        writeln!(output, "            }}")?;
    }

    writeln!(output, "        }}")?;
    writeln!(output, "    }}")?;

    Ok(())
}

/// Get a sensible default value for a type
fn get_default_value(ty: &str) -> &'static str {
    if ty.contains("*") {
        "std::ptr::null_mut()"
    } else if ty.contains("u32") || ty.contains("u64") || ty.contains("usize")
        || ty.contains("i32") || ty.contains("i64") || ty.contains("isize") {
        "0"
    } else if ty.contains("f32") || ty.contains("f64") {
        "0.0"
    } else if ty.contains("bool") {
        "false"
    } else {
        "Default::default()"
    }
}

// Helper functions from builders.rs

fn to_rust_field_name(name: &str) -> String {
    name.trim_start_matches('_')
        .to_lowercase()
        .replace("__", "_")
}

fn to_rust_type(ty: &str) -> String {
    let mut result = ty.to_string();

    // Normalize c_void to canonical path
    if result.contains("c_void") {
        result = result.replace("c_void", "::core::ffi::c_void");
    }

    result
}

fn to_pascal_case(name: &str) -> String {
    name.split('_')
        .filter(|s| !s.is_empty())
        .map(|s| {
            let mut chars = s.chars();
            match chars.next() {
                None => String::new(),
                Some(c) => c.to_uppercase().chain(chars).collect(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_to_pascal_case() {
        assert_eq!(to_pascal_case("width"), "Width");
        assert_eq!(to_pascal_case("max_width"), "MaxWidth");
        assert_eq!(to_pascal_case("buffer_size"), "BufferSize");
    }

    #[test]
    fn test_is_required_param() {
        let param = c_header_analyzer::FfiParam {
            parsed_from: String::new(),
                name: "size".to_string(),
            ty: "usize".to_string(),
            pointer_depth: 0,
            pointer_mut: vec![],
                    ty_spec: crate::test_helpers::make_simple_typespec("test_type")
        };

        // Without context, parameters are considered required by default
        assert!(is_required_param(&param, None));
    }

    #[test]
    fn test_get_default_value() {
        assert_eq!(get_default_value("*mut c_void"), "std::ptr::null_mut()");
        assert_eq!(get_default_value("u32"), "0");
        assert_eq!(get_default_value("f64"), "0.0");
        assert_eq!(get_default_value("bool"), "false");
    }
}
