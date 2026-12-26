use crate::generator::doc_generator;
use crate::generator::wrappers::to_rust_type_name;
use c_header_analyzer::{FfiFunction, FfiParam};
use ffi_analysis::analyzer::llm_doc_orchestrator::EnhancedDocumentation;
use ffi_analysis::enrichment::context::FunctionContext;
// TODO: Move utils to safe-wrappers-gen-rust
// use crate::utils::doc_sanitizer::sanitize_doc;
// use crate::utils::naming::{detect_library_prefix, to_idiomatic_rust_name};
use std::fmt::Write;
use tracing::debug;

// TODO: Move these utilities to safe-wrappers-gen-rust
fn sanitize_doc(doc: &str) -> String {
    doc.to_string()
}
fn detect_library_prefix(_funcs: &[&FfiFunction]) -> Option<String> {
    None
}
fn to_idiomatic_rust_name(name: &str) -> String {
    name.to_string()
}

/// Generate safe method wrapper for FFI function
///
/// When `func_context` is provided, generates enhanced documentation with comprehensive
/// safety information from all 13 analyzers (thread safety, preconditions, API sequences,
/// resource limits, numeric constraints, error semantics, anti-patterns, etc.).
///
/// When `func_context` is None, falls back to basic FFI documentation.
pub fn generate_safe_method(
    func: &FfiFunction,
    handle_type: Option<&str>,
    func_context: Option<&FunctionContext>,
    enhanced_docs: Option<&EnhancedDocumentation>,
) -> Option<String> {
    debug!(
        "Generating {} method for {}",
        if func_context.is_some() {
            "enhanced"
        } else {
            "safe"
        },
        func.name
    );

    let mut code = String::new();

    // Check if first parameter is an output parameter (pointer to handle type)
    // Handle types in CUDA are typedefs to pointers (e.g., cudaExternalSemaphore_t = *mut CUexternalSemaphore_st)
    // An output parameter is *mut HandleType
    //
    // IMPORTANT: pointer_depth in FFI is BEFORE typedef expansion!
    // FFI signature shows: extSem_out: *mut cudaExternalSemaphore_t
    // This has pointer_depth == 1 in the FFI parameter
    let is_output_param = if let Some(handle) = handle_type {
        func.params
            .first()
            .map(|p| {
                // Output parameters are recognized by:
                // 1. pointer_depth >= 1 (it's a pointer in the FFI signature)
                // 2. The outermost pointer level is mutable
                // 3. The base type matches the handle
                let has_mut_outer =
                    p.pointer_depth >= 1 && p.pointer_mut.first().copied().unwrap_or(false);
                let matches_handle = p.ty.contains(handle);
                has_mut_outer && matches_handle
            })
            .unwrap_or(false)
    } else {
        false
    };

    // If it's an output parameter, skip it - should be handled as a constructor
    if is_output_param {
        debug!("Skipping {} - first param is output parameter", func.name);
        return None;
    }

    // Check if this is an array function (first param is *const handle + count param)
    // Array functions need special handling with slice conversions, skip them here
    let is_array_function = if let Some(handle) = handle_type {
        func.params
            .first()
            .map(|p| {
                // Array function has:
                // 1. First param is pointer to handle type (pointer_depth >= 1)
                // 2. Outer pointer is const (not mutable)
                // 3. There's a count/size parameter in the params
                let is_const_ptr = p.pointer_depth >= 1
                    && !p.pointer_mut.first().copied().unwrap_or(false)
                    && p.ty.contains(handle);

                if !is_const_ptr {
                    return false;
                }

                // Look for a count/size parameter (typically u32, usize, size_t, or contains "num", "count", "size")
                func.params.iter().any(|param| {
                    param.pointer_depth == 0
                        && (param.ty == "u32"
                            || param.ty == "usize"
                            || param.ty == "size_t"
                            || param.name.to_lowercase().contains("num")
                            || param.name.to_lowercase().contains("count")
                            || param.name.to_lowercase().contains("size"))
                })
            })
            .unwrap_or(false)
    } else {
        false
    };

    // If it's an array function, skip it - needs special slice-based handling
    if is_array_function {
        debug!(
            "Skipping {} - array function with count parameter",
            func.name
        );
        return None;
    }

    // Determine if this is a method or a free function
    // For handle types that are typedef pointers, at the FFI level:
    // - Method: first param is HandleType (e.g., cudaExternalSemaphore_t), pointer_depth == 0
    // - Array: first param is *const HandleType, pointer_depth == 1, outer is const
    //
    // Note: pointer_depth is from the FFI signature, NOT expanded typedef
    let is_method = handle_type.is_some()
        && func
            .params
            .first()
            .map(|p| {
                // Method takes the handle by value (no additional pointer in FFI)
                // If there's ANY pointer in the FFI signature, it's either output param or array
                p.ty.contains(handle_type.unwrap()) && p.pointer_depth == 0
            })
            .unwrap_or(false);

    if is_method {
        generate_method_impl(
            func,
            handle_type.unwrap(),
            func_context,
            enhanced_docs,
            &mut code,
        );
    } else {
        generate_free_function_impl(func, func_context, enhanced_docs, &mut code);
    }

    Some(code)
}

/// Split an identifier into lowercase word tokens (`num_items`, `numItems` -> ["num", "items"]).
fn name_tokens(name: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in name.chars() {
        if ch == '_' || !ch.is_alphanumeric() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
        } else if ch.is_uppercase() && cur.chars().last().is_some_and(|c| c.is_lowercase()) {
            tokens.push(std::mem::take(&mut cur));
            cur.extend(ch.to_lowercase());
        } else {
            cur.extend(ch.to_lowercase());
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

/// Find the count parameter that follows the array parameter at `array_param_idx`.
///
/// It must come after the array, be a plain integer type and have a name containing a count word
/// as a whole token (`num`, `n`, `count`, `cnt`, `size`, `len`, `length`), so `numa_node` is not a count.
/// Returns its index in `func.params`.
fn find_count_param_idx(func: &FfiFunction, array_param_idx: usize) -> Option<usize> {
    const COUNT_TYPES: &[&str] = &[
        "u8", "u16", "u32", "u64", "usize", "i8", "i16", "i32", "i64", "isize", "size_t", "c_int",
        "c_uint", "c_long", "c_ulong", "c_short", "c_ushort",
    ];
    const COUNT_WORDS: &[&str] = &["num", "n", "count", "cnt", "size", "len", "length"];
    func.params
        .iter()
        .skip(array_param_idx + 1)
        .position(|param| {
            param.pointer_depth == 0
                && COUNT_TYPES.contains(&param.ty.as_str())
                && name_tokens(&param.name)
                    .iter()
                    .any(|t| COUNT_WORDS.contains(&t.as_str()))
        })
        .map(|pos| pos + array_param_idx + 1) // pos is the offset from the skip point
}

/// True if the parameter is named like an output parameter (`out`, `out_handle`, `pOut`).
fn is_output_named(name: &str) -> bool {
    name_tokens(name)
        .iter()
        .any(|t| t == "out" || t == "output")
}

/// Generate safe array method wrapper for functions that take array + count parameters
///
/// Array functions are characterized by:
/// - Parameter that is *const/*mut SomeType (array pointer)
/// - Another parameter is a count/size (u32, usize, etc.)
///
/// Generated methods accept Rust slices (&[T] or &mut [T]) and convert them to (ptr, len)
/// for the FFI call.
///
/// `handle_type` serves dual purposes:
/// 1. When generating methods for a handle, it's the handle type to use for `self`
/// 2. When first param matches handle_type, generates instance method
/// 3. Otherwise, looks for any array parameter and generates associated function
///
/// A `*mut Handle` first parameter is skipped as a constructor output unless a count parameter
/// follows and the parameter is not named like an output (`out`, `output`).
pub fn generate_array_method(
    func: &FfiFunction,
    handle_type: &str,
    func_context: Option<&FunctionContext>,
    enhanced_docs: Option<&EnhancedDocumentation>,
) -> Option<String> {
    // Count pointer parameters to determine pattern:
    // - 1 pointer param: associated function (array-only)
    // - 2+ pointer params where first is handle_type: instance method (handle + array)
    let pointer_params: Vec<(usize, &FfiParam)> = func
        .params
        .iter()
        .enumerate()
        .filter(|(_, p)| p.pointer_depth >= 1)
        .collect();

    if pointer_params.is_empty() {
        return None; // No pointer parameters
    }

    // Check if first pointer param is the handle (matches handle_type)
    let first_is_handle = pointer_params[0].1.ty.contains(handle_type);
    let has_multiple_pointers = pointer_params.len() >= 2;

    // Check if first pointer is an output parameter (mutable pointer to handle)
    // Output parameters should be skipped - they're constructors, not array methods
    let first_is_output = pointer_params[0]
        .1
        .pointer_mut
        .first()
        .copied()
        .unwrap_or(false);

    // A `*mut Handle` first parameter is a constructor's output parameter only when no count parameter
    // follows it. With a count parameter after it, it is a mutable array or object pointer.
    // A parameter named like an output (`out_handle`) stays a constructor output even if an
    // array and its count follow: the structure alone cannot tell the two apart.
    let followed_by_count = find_count_param_idx(func, pointer_params[0].0).is_some()
        && !is_output_named(&pointer_params[0].1.name);

    if first_is_handle && first_is_output && !followed_by_count {
        // Skip output parameter functions - these are constructors
        debug!(
            "Skipping {} - first param is output parameter (mutable pointer to handle)",
            func.name
        );
        return None;
    }

    if first_is_handle && has_multiple_pointers {
        // Instance method: handle is first, array is second pointer param
        let (handle_idx, handle_param) = pointer_params[0];
        let (array_idx, array_param) = pointer_params[1];

        generate_array_method_impl(
            func,
            handle_type,
            array_idx,
            array_param,
            Some((handle_idx, handle_param)),
            true, // is_instance_method
            func_context,
            enhanced_docs,
        )
    } else {
        // Associated function: first (and possibly only) pointer param is the array
        let (array_idx, array_param) = pointer_params[0];

        generate_array_method_impl(
            func,
            &array_param.ty,
            array_idx,
            array_param,
            None,
            false, // not instance method
            func_context,
            enhanced_docs,
        )
    }
}

/// Internal implementation for array method generation
#[allow(clippy::too_many_arguments)]
fn generate_array_method_impl(
    func: &FfiFunction,
    handle_type: &str,
    array_param_idx: usize,
    array_param: &FfiParam,
    handle_param_info: Option<(usize, &FfiParam)>,
    is_instance_method: bool,
    func_context: Option<&FunctionContext>,
    enhanced_docs: Option<&EnhancedDocumentation>,
) -> Option<String> {
    // Find the count parameter - it should be:
    // 1. After the array parameter
    // 2. A numeric type (u32, usize, size_t)
    // 3. Have a name suggesting count/size/num
    let count_param_idx = find_count_param_idx(func, array_param_idx)?;

    let is_mut_array = array_param.pointer_mut.first().copied().unwrap_or(false);

    let mut code = String::new();

    // Generate documentation
    if let Some(context) = func_context {
        let docs = doc_generator::generate_enhanced_docs(context, "    ", enhanced_docs);
        code.push_str(&docs);
    } else if let Some(docs_str) = &func.docs {
        writeln!(code, "    /// {}", sanitize_doc(docs_str)).unwrap();
    } else {
        writeln!(code, "    /// Array operation: {}", func.name).unwrap();
    }

    // Generate method signature
    let array_element_type = if is_instance_method {
        // For instance methods, the array is of a different type than the handle
        to_rust_type_name(&array_param.ty)
    } else {
        // For associated functions, use the handle_type
        to_rust_type_name(handle_type)
    };

    let method_name = if is_instance_method {
        to_method_name(&func.name, handle_type)
    } else {
        to_method_name(&func.name, &array_param.ty)
    };

    // Build parameter list
    let mut safe_params = Vec::new();
    let mut ffi_args_map = std::collections::HashMap::new();

    // If this is an instance method, add self parameter
    if is_instance_method {
        let (handle_idx, handle_param) = handle_param_info.unwrap();
        let is_mut_handle = handle_param.pointer_mut.first().copied().unwrap_or(false);

        if is_mut_handle {
            safe_params.push("&mut self".to_string());
        } else {
            safe_params.push("&self".to_string());
        }
        ffi_args_map.insert(handle_idx, "self.handle".to_string());
    }

    // Add array parameter
    if is_mut_array {
        safe_params.push(format!(
            "{}: &mut [{}]",
            to_param_name(&array_param.name),
            array_element_type
        ));
        ffi_args_map.insert(
            array_param_idx,
            format!("{}.as_mut_ptr()", to_param_name(&array_param.name)),
        );
    } else {
        safe_params.push(format!(
            "{}: &[{}]",
            to_param_name(&array_param.name),
            array_element_type
        ));
        ffi_args_map.insert(
            array_param_idx,
            format!("{}.as_ptr()", to_param_name(&array_param.name)),
        );
    }

    // Add other parameters (except the count parameter which we derive from slice length)
    for (idx, param) in func.params.iter().enumerate() {
        // Skip handle parameter if this is an instance method (already added as self)
        if is_instance_method && handle_param_info.map(|(i, _)| i == idx).unwrap_or(false) {
            continue;
        }

        // Skip array parameter (already added)
        if idx == array_param_idx {
            continue;
        }

        if idx == count_param_idx {
            // Use slice length for count parameter
            ffi_args_map.insert(
                idx,
                format!(
                    "{}.len() as {}",
                    to_param_name(&func.params[array_param_idx].name),
                    param.ty
                ),
            );
        } else {
            let param_name = to_param_name(&param.name);
            let param_type = to_safe_type(param);
            safe_params.push(format!("{}: {}", param_name, param_type));

            // Convert parameter for FFI call
            let ffi_arg = if param.pointer_depth > 0 && param.ty.contains("char") {
                format!("{}.as_ptr()", param_name)
            } else if param.pointer_depth > 0 {
                format!("{} as *const _", param_name)
            } else {
                param_name
            };
            ffi_args_map.insert(idx, ffi_arg);
        }
    }

    // Build FFI args in the correct order
    let ffi_args: Vec<String> = (0..func.params.len())
        .filter_map(|i| ffi_args_map.get(&i).cloned())
        .collect();

    // Determine return type
    let return_type = if is_status_type(&func.return_type) {
        "Result<(), crate::Error>".to_string()
    } else if func.return_type == "()" || func.return_type.is_empty() {
        "()".to_string()
    } else {
        func.return_type.clone()
    };

    writeln!(
        code,
        "    pub fn {}({}) -> {} {{",
        method_name,
        safe_params.join(", "),
        return_type
    )
    .unwrap();

    // Generate method body
    writeln!(code, "        unsafe {{").unwrap();

    let ffi_call = format!("ffi::{}({})", func.name, ffi_args.join(", "));

    if is_status_type(&func.return_type) {
        writeln!(code, "            let status = {};", ffi_call).unwrap();
        writeln!(code, "            crate::Error::check_status(status)").unwrap();
    } else {
        writeln!(code, "            {}", ffi_call).unwrap();
    }

    writeln!(code, "        }}").unwrap();
    writeln!(code, "    }}").unwrap();
    writeln!(code).unwrap();

    Some(code)
}

fn generate_method_impl(
    func: &FfiFunction,
    handle_type: &str,
    func_context: Option<&FunctionContext>,
    enhanced_docs: Option<&EnhancedDocumentation>,
    code: &mut String,
) {
    let method_name = to_method_name(&func.name, handle_type);

    // Extract parameters (skip the first one which is the handle)
    let params: Vec<_> = func.params.iter().skip(1).collect();

    // Generate documentation - use enhanced if available, otherwise fall back to basic
    if let Some(context) = func_context {
        let docs = doc_generator::generate_enhanced_docs(context, "    ", enhanced_docs);
        code.push_str(&docs);

        // Add Rust attributes based on enriched context
        if let Some(attr_info) = &context.attributes {
            if attr_info.is_must_use() {
                writeln!(code, "    #[must_use]").unwrap();
            }
            if attr_info.is_deprecated() {
                // Try to extract deprecation message from attributes
                let deprecation_msg = attr_info.attributes.iter().find_map(|attr| {
                    if let ffi_analysis::analyzer::attributes::AttributeType::Deprecated {
                        since: _,
                        note,
                    } = &attr.attr_type
                    {
                        note.clone()
                    } else {
                        None
                    }
                });
                if let Some(msg) = deprecation_msg {
                    writeln!(code, "    #[deprecated(note = \"{}\")]", msg).unwrap();
                } else {
                    writeln!(code, "    #[deprecated]").unwrap();
                }
            }
        }

        // Add deprecation from version_history if not already deprecated
        if !context.version_history.is_empty() {
            let deprecation = &context.version_history[0];
            if let Some(replacement) = &deprecation.replacement {
                writeln!(
                    code,
                    "    #[deprecated(note = \"{} Use {} instead\")]",
                    deprecation.reason, replacement
                )
                .unwrap();
            } else if !deprecation.reason.is_empty() {
                writeln!(code, "    #[deprecated(note = \"{}\")]", deprecation.reason).unwrap();
            } else {
                writeln!(code, "    #[deprecated]").unwrap();
            }
        }

        // Add platform-specific compilation using cfg_attributes
        if let Some(platform_info) = &context.platform {
            if !platform_info.cfg_attributes.is_empty() {
                // Use the first cfg attribute
                writeln!(code, "    {}", platform_info.cfg_attributes[0]).unwrap();
            } else if !platform_info.available_on.is_empty() {
                // Generate cfg based on available_on platforms
                let platform_names: Vec<_> = platform_info
                    .available_on
                    .iter()
                    .map(|p| format!("{:?}", p).to_lowercase())
                    .collect();
                if !platform_names.is_empty() {
                    let first_platform = &platform_names[0];
                    if first_platform.contains("windows") {
                        writeln!(code, "    #[cfg(target_os = \"windows\")]").unwrap();
                    } else if first_platform.contains("linux") {
                        writeln!(code, "    #[cfg(target_os = \"linux\")]").unwrap();
                    } else if first_platform.contains("macos") || first_platform.contains("darwin")
                    {
                        writeln!(code, "    #[cfg(target_os = \"macos\")]").unwrap();
                    }
                }
            }
        }

        writeln!(code, "    #[inline]").unwrap();
    } else if let Some(docs) = &func.docs {
        let sanitized = sanitize_doc(docs);
        for line in sanitized.lines() {
            writeln!(code, "    /// {}", line).unwrap();
        }
    }
    writeln!(code, "    pub fn {}(", method_name).unwrap();
    writeln!(code, "        &mut self,").unwrap();

    // Add parameters
    for param in &params {
        let param_name = to_param_name(&param.name);
        debug!(
            "Param '{}': base_ty='{}', pointer_depth={}, pointer_mut={:?}",
            param.name, param.ty, param.pointer_depth, param.pointer_mut
        );
        let param_type = to_safe_type(param);
        debug!("  -> safe_type='{}'", param_type);
        writeln!(code, "        {}: {},", param_name, param_type).unwrap();
    }

    // Determine return type
    let return_type = if func.return_type == "()"
        || func.return_type == "c_void"
        || is_status_type(&func.return_type)
    {
        "Result<(), Error>".to_string()
    } else {
        format!("Result<{}, Error>", return_type_to_safe(&func.return_type))
    };

    writeln!(code, ") -> {} {{", return_type).unwrap();
    writeln!(code, "        unsafe {{").unwrap();

    // Generate feature-gated null pointer checks for raw pointer parameters
    // The checks vary by safety mode: strict (all), balanced (required), permissive (none)
    for param in &params {
        if is_raw_pointer_type(param) {
            let param_name = to_param_name(&param.name);
            let is_optional = is_optional_pointer(&param.name);

            // Generate conditional compilation for each mode
            // Strict mode: Check all pointers
            writeln!(code, "            #[cfg(feature = \"strict\")]").unwrap();
            writeln!(code, "            if {}.is_null() {{", param_name).unwrap();
            writeln!(code, "                return Err(Error::NullPointer);").unwrap();
            writeln!(code, "            }}").unwrap();

            // Balanced mode: Check required pointers only
            if !is_optional {
                writeln!(
                    code,
                    "            #[cfg(all(feature = \"balanced\", not(feature = \"strict\")))]"
                )
                .unwrap();
                writeln!(code, "            if {}.is_null() {{", param_name).unwrap();
                writeln!(code, "                return Err(Error::NullPointer);").unwrap();
                writeln!(code, "            }}").unwrap();
            }

            // Permissive mode: No checks
        }
    }

    // Add feature-gated numeric constraint validation
    // Only strict and balanced modes perform these checks
    if let Some(context) = func_context {
        if let Some(constraints) = &context.numeric_constraints {
            for param in &params {
                for constraint in &constraints.constraints {
                    if constraint.parameter_name.as_deref() == Some(&param.name) {
                        let param_name = to_param_name(&param.name);

                        // Generate validation based on constraint type
                        if let (Some(min), Some(max)) = (constraint.min_value, constraint.max_value)
                        {
                            writeln!(code, "            #[cfg(any(feature = \"strict\", feature = \"balanced\"))]").unwrap();
                            writeln!(
                                code,
                                "            if {} as i64 < {} || {} as i64 > {} {{",
                                param_name, min, param_name, max
                            )
                            .unwrap();
                            writeln!(code, "                return Err(Error::InvalidParameter);")
                                .unwrap();
                            writeln!(code, "            }}").unwrap();
                        }

                        if constraint.must_be_power_of_two {
                            writeln!(code, "            #[cfg(any(feature = \"strict\", feature = \"balanced\"))]").unwrap();
                            writeln!(
                                code,
                                "            if !({}).is_power_of_two() {{",
                                param_name
                            )
                            .unwrap();
                            writeln!(code, "                return Err(Error::InvalidParameter);")
                                .unwrap();
                            writeln!(code, "            }}").unwrap();
                        }

                        if let Some(align) = constraint.alignment_bytes {
                            writeln!(code, "            #[cfg(any(feature = \"strict\", feature = \"balanced\"))]").unwrap();
                            writeln!(
                                code,
                                "            if {} as usize % {} != 0 {{",
                                param_name, align
                            )
                            .unwrap();
                            writeln!(code, "                return Err(Error::InvalidParameter);")
                                .unwrap();
                            writeln!(code, "            }}").unwrap();
                        }
                    }
                }
            }
        }

        // Add precondition validation
        if let Some(precond) = &context.preconditions {
            for param in &params {
                // Check for non-zero constraints in preconditions
                let has_nonzero = precond.preconditions.iter().any(|p| {
                    p.parameter.as_ref() == Some(&param.name)
                        && matches!(
                            p.constraint_type,
                            ffi_analysis::analyzer::preconditions::ConstraintType::Custom { .. }
                        )
                });

                if has_nonzero {
                    let param_name = to_param_name(&param.name);
                    writeln!(
                        code,
                        "            #[cfg(any(feature = \"strict\", feature = \"balanced\"))]"
                    )
                    .unwrap();
                    writeln!(code, "            if {} == 0 {{", param_name).unwrap();
                    writeln!(code, "                return Err(Error::InvalidParameter);").unwrap();
                    writeln!(code, "            }}").unwrap();
                }
            }

            // Generate debug assertions for documented preconditions
            // These are always active in debug builds (even permissive mode)
            for precond in &precond.preconditions {
                if let Some(param_name) = &precond.parameter {
                    let rust_param = to_param_name(param_name);
                    let assertion = match &precond.constraint_type {
                        ffi_analysis::analyzer::preconditions::ConstraintType::NonNull => {
                            format!(
                                "debug_assert!(!{}.is_null(), \"{} must not be null\");",
                                rust_param, param_name
                            )
                        }
                        ffi_analysis::analyzer::preconditions::ConstraintType::Range {
                            min,
                            max,
                            inclusive,
                        } => {
                            if let (Some(min_val), Some(max_val)) = (min, max) {
                                let op = if *inclusive { "=" } else { "" };
                                let left_op = format!(">{}", op);
                                let right_op = format!("<{}", op);
                                format!(
                                    "debug_assert!({}{}{} && {}{}{}, \"{} must be in range\");",
                                    rust_param,
                                    left_op,
                                    min_val,
                                    rust_param,
                                    right_op,
                                    max_val,
                                    param_name
                                )
                            } else if let Some(min_val) = min {
                                let op = if *inclusive { "=" } else { "" };
                                let left_op = format!(">{}", op);
                                format!(
                                    "debug_assert!({}{}{}, \"{} must be >{} {}\");",
                                    rust_param, left_op, min_val, param_name, op, min_val
                                )
                            } else if let Some(max_val) = max {
                                let op = if *inclusive { "=" } else { "" };
                                let right_op = format!("<{}", op);
                                format!(
                                    "debug_assert!({}{}{}, \"{} must be <{} {}\");",
                                    rust_param, right_op, max_val, param_name, op, max_val
                                )
                            } else {
                                continue;
                            }
                        }
                        ffi_analysis::analyzer::preconditions::ConstraintType::PowerOfTwo => {
                            format!(
                                "debug_assert!({}.is_power_of_two(), \"{} must be a power of 2\");",
                                rust_param, param_name
                            )
                        }
                        ffi_analysis::analyzer::preconditions::ConstraintType::MultipleOf {
                            value,
                        } => {
                            format!(
                                "debug_assert!({} % {} == 0, \"{} must be a multiple of {}\");",
                                rust_param, value, param_name, value
                            )
                        }
                        _ => {
                            // For other constraint types, just add a descriptive comment
                            format!(
                                "// Precondition: {} - {:?}",
                                param_name, precond.constraint_type
                            )
                        }
                    };

                    writeln!(code, "            {}", assertion).unwrap();
                }
            }
        }
    }

    // Convert string parameters to CString
    for param in &params {
        if is_c_string_type(param) {
            let param_name = to_param_name(&param.name);
            writeln!(
                code,
                "            let {}_cstr = std::ffi::CString::new({}).map_err(|_| Error::NullPointer)?;",
                param_name, param_name
            )
            .unwrap();
        }
    }

    // Generate function call
    // Check if we need to pass a mutable reference to the handle
    // If the first parameter is a pointer to the handle type (e.g., *mut HandleType),
    // we need to pass &mut self.handle as *mut _ instead of self.handle
    let first_param = func.params.first().unwrap();
    let needs_mutable_reference =
        first_param.pointer_depth > 0 && first_param.pointer_mut.first().copied().unwrap_or(false);

    let handle_arg = if needs_mutable_reference {
        "&mut self.handle as *mut _"
    } else {
        "self.handle"
    };

    // Add tracing span (if feature enabled)
    writeln!(code, "            #[cfg(feature = \"tracing\")]").unwrap();
    writeln!(
        code,
        "            let _span = tracing::trace_span!(\"ffi_call\", function = \"{}\").entered();",
        func.name
    )
    .unwrap();

    write!(
        code,
        "            let result = ffi::{}({}",
        func.name, handle_arg
    )
    .unwrap();
    for param in &params {
        let param_name = to_param_name(&param.name);
        if is_c_string_type(param) {
            write!(code, ", {}_cstr.as_ptr()", param_name).unwrap();
        } else {
            write!(code, ", {}", param_name).unwrap();
        }
    }
    writeln!(code, ");").unwrap();

    // Enhanced error handling with error_semantics
    if is_status_type(&func.return_type) {
        if let Some(context) = func_context {
            if let Some(error_info) = &context.error_semantics {
                if !error_info.errors.is_empty() {
                    writeln!(code, "            match result {{").unwrap();
                    writeln!(code, "                0 => Ok(()),").unwrap();
                    // Add specific error mappings (limit to top 5 to avoid bloat)
                    for (code_val, detail) in error_info.errors.iter().take(5) {
                        writeln!(
                            code,
                            "                {} => Err(Error::Specific(\"{}: {}\".to_string())),",
                            code_val, code_val, detail.description
                        )
                        .unwrap();
                    }
                    writeln!(code, "                _ => Err(Error::from(result)),").unwrap();
                    writeln!(code, "            }}").unwrap();
                } else {
                    // Fallback to generic error handling
                    writeln!(code, "            if result == 0 {{").unwrap();
                    writeln!(code, "                Ok(())").unwrap();
                    writeln!(code, "            }} else {{").unwrap();
                    writeln!(code, "                Err(Error::from(result))").unwrap();
                    writeln!(code, "            }}").unwrap();
                }
            } else {
                writeln!(code, "            if result == 0 {{").unwrap();
                writeln!(code, "                Ok(())").unwrap();
                writeln!(code, "            }} else {{").unwrap();
                writeln!(code, "                Err(Error::from(result))").unwrap();
                writeln!(code, "            }}").unwrap();
            }
        } else {
            writeln!(code, "            if result == 0 {{").unwrap();
            writeln!(code, "                Ok(())").unwrap();
            writeln!(code, "            }} else {{").unwrap();
            writeln!(code, "                Err(Error::from(result))").unwrap();
            writeln!(code, "            }}").unwrap();
        }
    } else {
        writeln!(code, "            Ok(result)").unwrap();
    }

    writeln!(code, "        }}").unwrap();
    writeln!(code, "    }}").unwrap();
    writeln!(code).unwrap();
}

fn generate_free_function_impl(
    func: &FfiFunction,
    func_context: Option<&FunctionContext>,
    enhanced_docs: Option<&EnhancedDocumentation>,
    code: &mut String,
) {
    let func_name = to_function_name(&func.name);

    // Generate documentation - use enhanced if available, otherwise fall back to basic
    if let Some(context) = func_context {
        let docs = doc_generator::generate_enhanced_docs(context, "", enhanced_docs);
        code.push_str(&docs);
    } else if let Some(docs) = &func.docs {
        let sanitized = sanitize_doc(docs);
        for line in sanitized.lines() {
            writeln!(code, "/// {}", line).unwrap();
        }
    }
    writeln!(code, "pub fn {}(", func_name).unwrap();

    // Add parameters
    for (i, param) in func.params.iter().enumerate() {
        let param_name = to_param_name(&param.name);
        let param_type = to_safe_type(param);
        if i < func.params.len() - 1 {
            writeln!(code, "    {}: {},", param_name, param_type).unwrap();
        } else {
            writeln!(code, "    {}: {}", param_name, param_type).unwrap();
        }
    }

    // Determine return type. Free functions use Result like methods do.
    let return_type = if func.return_type == "()"
        || func.return_type == "c_void"
        || is_status_type(&func.return_type)
    {
        "Result<(), Error>".to_string()
    } else {
        format!("Result<{}, Error>", return_type_to_safe(&func.return_type))
    };

    writeln!(code, ") -> {} {{", return_type).unwrap();
    writeln!(code, "    unsafe {{").unwrap();

    // Convert string parameters to CString
    for param in &func.params {
        if is_c_string_type(param) {
            let param_name = to_param_name(&param.name);
            writeln!(
                code,
                "        let {}_cstr = std::ffi::CString::new({})",
                param_name, param_name
            )
            .unwrap();
            writeln!(code, "            .map_err(|_| Error::InvalidString)?;").unwrap();
        }
    }

    // Generate function call
    write!(code, "        let result = ffi::{}(", func.name).unwrap();
    for (i, param) in func.params.iter().enumerate() {
        if i > 0 {
            write!(code, ", ").unwrap();
        }
        let param_name = to_param_name(&param.name);
        if is_c_string_type(param) {
            write!(code, "{}_cstr.as_ptr()", param_name).unwrap();
        } else {
            write!(code, "{}", param_name).unwrap();
        }
    }
    writeln!(code, ");").unwrap();

    // Handle status-like return types uniformly
    if is_status_type(&func.return_type) {
        writeln!(code, "        if result == 0 {{").unwrap();
        writeln!(code, "            Ok(())").unwrap();
        writeln!(code, "        }} else {{").unwrap();
        writeln!(code, "            Err(Error::from(result))").unwrap();
        writeln!(code, "        }}").unwrap();
    } else {
        writeln!(code, "        Ok(result)").unwrap();
    }

    writeln!(code, "    }}").unwrap();
    writeln!(code, "}}").unwrap();
    writeln!(code).unwrap();
}

fn to_method_name(func_name: &str, handle_type: &str) -> String {
    // Detect library prefix from function name
    let _prefix = detect_library_prefix(&[]); // TODO: Pass actual functions list

    // Use idiomatic naming conversion
    let mut name = to_idiomatic_rust_name(func_name);

    // Also try to remove handle type name if it appears in the method
    let handle_lower = handle_type.to_lowercase();
    if name.starts_with(&handle_lower) {
        name = name[handle_lower.len()..]
            .trim_start_matches('_')
            .to_string();
    }

    // Ensure non-empty
    if name.is_empty() {
        name = func_name.to_lowercase();
    }

    name
}

fn to_function_name(func_name: &str) -> String {
    // Detect library prefix and convert to idiomatic Rust
    let _prefix = detect_library_prefix(&[]); // TODO: Pass actual functions list
    to_idiomatic_rust_name(func_name)
}

fn to_param_name(param_name: &str) -> String {
    // Sanitize parameter name
    let mut name = param_name.to_lowercase();

    // Handle Rust keywords
    if matches!(
        name.as_str(),
        "type" | "mod" | "fn" | "let" | "mut" | "ref" | "self" | "Self"
    ) {
        name = format!("{}_", name);
    }

    name
}

/// Reconstruct the full type string from FfiParam including pointer decorators
/// Check if this FfiParam represents a C string type (*const c_char)
fn is_c_string_type(param: &FfiParam) -> bool {
    param.pointer_depth > 0
        && param.ty == "c_char"
        && !param.pointer_mut.first().copied().unwrap_or(false)
}

/// Check if this FfiParam represents a raw pointer (but not a C string)
fn is_raw_pointer_type(param: &FfiParam) -> bool {
    param.pointer_depth > 0 && param.ty != "c_char"
}

/// Convert return type string to safe Rust type
/// Return types are stored as strings, not FfiParam, so we need a separate function
fn return_type_to_safe(return_type: &str) -> String {
    match return_type {
        "c_int" | "i32" => "i32".to_string(),
        "c_uint" | "u32" => "u32".to_string(),
        "c_long" => "i64".to_string(),
        "c_ulong" => "u64".to_string(),
        "c_float" | "f32" => "f32".to_string(),
        "c_double" | "f64" => "f64".to_string(),
        "c_void" | "()" => "()".to_string(),
        _ => {
            if return_type.contains("::") || return_type.starts_with("ffi::") {
                return_type.to_string()
            } else {
                format!("ffi::{}", return_type)
            }
        }
    }
}

fn is_optional_pointer(param_name: &str) -> bool {
    // Heuristic: parameters with certain names are likely optional
    let name_lower = param_name.to_lowercase();
    name_lower.contains("optional")
        || name_lower.contains("opt")
        || name_lower.ends_with("_opt")
        || name_lower.starts_with("opt_")
}

fn to_safe_type(param: &FfiParam) -> String {
    // Convert FFI types to safe Rust types using structured type information

    // Handle C string pointers specially
    if param.pointer_depth > 0 && param.ty == "c_char" {
        // Treat `*const c_char` as borrowed `&str` input;
        // treat `*mut c_char` (mutable buffer) as a raw pointer to C char.
        let is_const = !param.pointer_mut.first().copied().unwrap_or(false);
        if is_const {
            return "&str".to_string();
        } else {
            return "*mut ::core::ffi::c_char".to_string();
        }
    }

    // If this is a pointer type, build it from FfiParam structure
    if param.pointer_depth > 0 {
        let mut result = String::new();

        // Add pointer decorators from outermost to innermost
        // pointer_mut is already ordered outermost -> innermost, so iterate forward
        for i in 0..param.pointer_depth {
            let is_mut = param.pointer_mut.get(i).copied().unwrap_or(false);
            result.push_str(if is_mut { "*mut " } else { "*const " });
        }

        // Qualify the base type appropriately
        let base_type = &param.ty;
        let qualified_base = if base_type == "c_void" {
            "::core::ffi::c_void".to_string()
        } else if base_type.contains("::") {
            // Already qualified
            base_type.to_string()
        } else if base_type.starts_with("ffi::") {
            // Already prefixed with ffi::
            base_type.to_string()
        } else if base_type.starts_with("c_") {
            // C primitive types need full qualification
            format!("::core::ffi::{}", base_type)
        } else {
            // Unknown types get ffi:: prefix (assume they're from the FFI module)
            format!("ffi::{}", base_type)
        };

        result.push_str(&qualified_base);
        return result;
    }

    // Non-pointer primitives mapping - convert C types to Rust equivalents
    match param.ty.as_str() {
        "c_int" | "i32" => "i32".to_string(),
        "c_uint" | "u32" => "u32".to_string(),
        "c_long" => "i64".to_string(),
        "c_ulong" => "u64".to_string(),
        "c_float" | "f32" => "f32".to_string(),
        "c_double" | "f64" => "f64".to_string(),
        "c_void" => "()".to_string(),
        _ => {
            // For non-primitives, check if already qualified
            if param.ty.contains("::") || param.ty.starts_with("ffi::") {
                param.ty.clone()
            } else {
                // Qualify unknown identifiers as FFI types
                format!("ffi::{}", param.ty)
            }
        }
    }
}

fn is_status_type(type_str: &str) -> bool {
    let normalized = type_str.to_lowercase();
    normalized.contains("status")
        || normalized.contains("error")
        || normalized == "i32"
        || normalized == "c_int"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_to_method_name() {
        assert_eq!(to_method_name("context_set_value", "context"), "set_value");
        assert_eq!(to_method_name("my_func", "other"), "my_func");
    }

    #[test]
    fn test_to_param_name() {
        assert_eq!(to_param_name("value"), "value");
        assert_eq!(to_param_name("type"), "type_");
    }

    #[test]
    fn test_to_safe_type() {
        use c_header_analyzer::{FfiParam, TypeSpec};

        // Test basic c_int -> i32
        let param = FfiParam {
            parsed_from: String::new(),
            name: "value".to_string(),
            ty: "c_int".to_string(),
            ty_spec: TypeSpec {
                parsed_from: "c_int".to_string(),
                base: Some("c_int".to_string()),
                full_path: None,
                pointer_depth: 0,
                pointer_mut: vec![],
                qualifiers: vec![],
                array: None,
                fn_ptr: None,
            },
            pointer_depth: 0,
            pointer_mut: vec![],
        };
        assert_eq!(to_safe_type(&param), "i32");

        // Test *const c_char -> &str
        let param = FfiParam {
            parsed_from: String::new(),
            name: "str".to_string(),
            ty: "c_char".to_string(),
            ty_spec: TypeSpec {
                parsed_from: "*const c_char".to_string(),
                base: Some("c_char".to_string()),
                full_path: None,
                pointer_depth: 1,
                pointer_mut: vec![false],
                qualifiers: vec!["const".to_string()],
                array: None,
                fn_ptr: None,
            },
            pointer_depth: 1,
            pointer_mut: vec![false],
        };
        assert_eq!(to_safe_type(&param), "&str");
    }
}
