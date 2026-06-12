//! Wrapper information builder with decision tracking
//!
//! Builds WrapperInfo from analysis results, tracking the complete
//! decision trail from FFI function to wrapper.

use crate::generator::wrappers::to_rust_type_name;
use crate::wrapper_info::*;
use c_header_analyzer::FfiFunction;
use ffi_analysis::analyzer::AnalysisResult;

/// Build WrapperInfo from analysis results with full decision tracking
pub fn build_wrapper_info(analysis: &AnalysisResult, ffi_functions: &[FfiFunction]) -> WrapperInfo {
    let mut info = WrapperInfo::default();
    let decisions = GenerationDecisions::default();

    // Add wrapper types from RAII patterns
    for pair in &analysis.raii_patterns.lifecycle_pairs {
        let wrapper_type = WrapperType {
            name: to_rust_type_name(&pair.handle_type),
            ffi_handle_type: pair.handle_type.clone(),
            create_function: Some(pair.create_fn.clone()),
            destroy_function: Some(pair.destroy_fn.clone()),
            has_drop: true,
            is_send: false,
            is_sync: false,
            creation_reason: TypeCreationReason::RaiiPattern {
                confidence: pair.confidence,
                detected_pairs: vec![format!("{}→{}", pair.create_fn, pair.destroy_fn)],
            },
            lifecycle_pattern: LifecyclePattern::Simple {
                create_fn: pair.create_fn.clone(),
                destroy_fn: pair.destroy_fn.clone(),
            },
            builder: None, // TODO: Detect builder pattern
            memory_strategy: MemoryStrategy::RustOwned,
        };
        info.wrapper_types.push(wrapper_type);
    }

    // Add constructors for RAII types
    for pair in &analysis.raii_patterns.lifecycle_pairs {
        if let Some(create_func) = ffi_functions.iter().find(|f| f.name == pair.create_fn) {
            let wrapper_type = to_rust_type_name(&pair.handle_type);

            let categorization = CategorizationReason::LifecyclePair {
                pair_id: pair.handle_type.clone(),
                role: LifecycleRole::Constructor,
            };

            let mut detected_patterns = Vec::new();
            let mut transformations = Vec::new();

            // Detect error code return pattern
            if create_func.return_type.contains("Error")
                || create_func.return_type.contains("Status")
                || create_func.return_type.contains("Result")
            {
                detected_patterns.push(DetectedPattern::ReturnsErrorCode {
                    error_type: create_func.return_type.clone(),
                    success_value: "0".to_string(), // Common convention
                });

                transformations.push(Transformation::ErrorToResult {
                    from_type: create_func.return_type.clone(),
                    success_value: "0".to_string(),
                });
            }

            // Detect output parameter that becomes the return value
            if let Some(first_param) = create_func.params.first() {
                if first_param.pointer_depth >= 1
                    && first_param.pointer_mut.first().copied().unwrap_or(false)
                {
                    transformations.push(Transformation::OutputToReturn {
                        param_name: first_param.name.clone(),
                        moved_to_position: 0,
                    });

                    transformations.push(Transformation::PointerToReference {
                        param_name: first_param.name.clone(),
                        is_mutable: true,
                    });
                }
            }

            let method = WrapperMethod {
                ffi_function: create_func.name.clone(),
                wrapper_name: "new".to_string(),
                method_kind: MethodKind::Constructor,
                receiver_type: Some(wrapper_type.clone()),
                parameters: extract_constructor_parameters(create_func),
                return_type: format!("Result<{}, Error>", wrapper_type),
                is_unsafe: false,
                doc_summary: create_func.docs.clone(),
                categorization_reason: categorization,
                detected_patterns,
                source_location: None, // TODO: Extract from header parsing
                source_library: create_func.source_library.clone(),
                transformations,
                alternatives_considered: vec![AlternativeDesign {
                    description: "Return raw handle without RAII wrapper".to_string(),
                    reason_rejected: "Violates Rust RAII principles, easy to leak".to_string(),
                    would_enable: vec!["Manual lifetime control".to_string()],
                    trade_offs: vec!["Memory safety burden on caller".to_string()],
                }],
                confidence: pair.confidence,
            };

            info.methods.insert(method.wrapper_name.clone(), method);
        }
    }

    // Add methods based on function analysis
    for func in ffi_functions {
        // Skip functions that are part of create/destroy lifecycle (already handled)
        let is_lifecycle = analysis
            .raii_patterns
            .lifecycle_pairs
            .iter()
            .any(|pair| pair.create_fn == func.name || pair.destroy_fn == func.name);

        if is_lifecycle {
            continue;
        }

        // Check if this is an output parameter function (constructor pattern)
        if is_output_parameter_function(func) {
            // These are constructors, handle separately
            continue;
        }

        // Determine if this belongs to a wrapper type (is it a method?)
        let (receiver_type, categorization) = find_receiver_and_reason(func, analysis);

        let method_kind = if receiver_type.is_some() {
            MethodKind::InstanceMethod
        } else {
            MethodKind::StaticFunction
        };

        // Detect patterns in this function
        let detected_patterns = detect_function_patterns(func, analysis);

        // Determine transformations
        let transformations = detect_transformations(func, &detected_patterns);

        // Calculate confidence based on patterns and receiver detection
        let confidence = calculate_confidence(&categorization, &detected_patterns);

        let has_receiver = receiver_type.is_some();

        let method = WrapperMethod {
            ffi_function: func.name.clone(),
            wrapper_name: to_wrapper_name(&func.name, func.source_library.as_deref()),
            method_kind,
            receiver_type,
            parameters: extract_parameters(func, has_receiver),
            return_type: infer_return_type(func, &transformations),
            is_unsafe: requires_unsafe(func, &transformations),
            doc_summary: func.docs.clone(),
            categorization_reason: categorization,
            detected_patterns,
            source_location: None, // TODO: Extract from parsing metadata
            source_library: func.source_library.clone(),
            transformations,
            alternatives_considered: vec![],
            confidence,
        };

        info.methods.insert(method.ffi_function.clone(), method);
    }

    // Populate global decisions
    info.decisions = decisions;

    // Detect async candidates
    info.decisions.async_candidates = detect_async_candidates(ffi_functions);

    // Detect memory pool opportunities
    info.decisions.memory_pool_opportunities = detect_memory_pool_opportunities(ffi_functions);

    // Add error type information
    if let Some(error_enum) = analysis.error_patterns.error_enums.first() {
        info.error_type = Some(ErrorTypeInfo {
            name: error_enum.name.clone(),
            variants: error_enum.error_variants.clone(),
            is_simple: false,
        });
    } else {
        info.error_type = Some(ErrorTypeInfo {
            name: "Error".to_string(),
            variants: vec![],
            is_simple: true,
        });
    }

    info
}

/// Find receiver type and explain why this categorization was chosen
fn find_receiver_and_reason(
    func: &FfiFunction,
    analysis: &AnalysisResult,
) -> (Option<String>, CategorizationReason) {
    // Check if first parameter is a handle type
    if let Some(first_param) = func.params.first() {
        if first_param.pointer_depth >= 1 {
            let first_is_mut = first_param.pointer_mut.first().copied().unwrap_or(false);

            // Non-mutable first pointer might be receiver
            for pair in &analysis.raii_patterns.lifecycle_pairs {
                if first_param.ty.contains(&pair.handle_type) {
                    let reason = CategorizationReason::ReceiverParameter {
                        handle_type: pair.handle_type.clone(),
                        parameter_name: first_param.name.clone(),
                        is_mutable: first_is_mut,
                    };
                    return (Some(pair.handle_type.clone()), reason);
                }
            }
        }
    }

    // No receiver found - standalone function
    let reason = CategorizationReason::Standalone {
        reason: "No handle type found in first parameter".to_string(),
    };
    (None, reason)
}

/// Detect all patterns in a function
fn detect_function_patterns(func: &FfiFunction, analysis: &AnalysisResult) -> Vec<DetectedPattern> {
    let mut patterns = Vec::new();

    // Check if this function is part of a detected error pattern
    let is_error_function = analysis
        .error_patterns
        .error_enums
        .iter()
        .any(|e| e.name == func.return_type);

    // Error code return pattern
    if is_error_function
        || func.return_type.contains("Error")
        || func.return_type.contains("Status")
        || func.return_type.contains("Result")
    {
        // Use detected success value from analysis if available
        let success_value = analysis
            .error_patterns
            .error_enums
            .iter()
            .find(|e| e.name == func.return_type)
            .and_then(|e| e.success_variant.as_ref())
            .map(|v| v.to_string())
            .unwrap_or_else(|| "0".to_string());

        patterns.push(DetectedPattern::ReturnsErrorCode {
            error_type: func.return_type.clone(),
            success_value,
        });
    }

    // Stream-based operation
    if func
        .params
        .iter()
        .any(|p| p.name.contains("stream") || p.ty.contains("Stream"))
    {
        let stream_param = func
            .params
            .iter()
            .find(|p| p.name.contains("stream") || p.ty.contains("Stream"))
            .map(|p| p.name.clone())
            .unwrap_or_default();

        patterns.push(DetectedPattern::StreamBased {
            stream_param,
            is_async: func.name.contains("Async") || func.name.contains("async"),
        });
    }

    // Workspace query pattern (functions with "GetSize" or "GetWorkspaceSize")
    if func.name.contains("GetSize") || func.name.contains("GetWorkspaceSize") {
        if let Some(size_param) = func
            .params
            .iter()
            .find(|p| p.name.contains("size") || p.name.contains("Size") || p.ty.contains("size_t"))
        {
            patterns.push(DetectedPattern::WorkspaceQuery {
                size_param: size_param.name.clone(),
                follows_by: vec![], // TODO: Track which functions use this size
            });
        }
    }

    // Callback pattern
    if func
        .params
        .iter()
        .any(|p| p.ty.contains("Callback") || p.ty.contains("callback"))
    {
        let callback_param = func
            .params
            .iter()
            .find(|p| p.ty.contains("Callback") || p.ty.contains("callback"))
            .map(|p| p.name.clone())
            .unwrap_or_default();

        let user_data_param = func
            .params
            .iter()
            .find(|p| p.name.contains("userData") || p.name.contains("user_data"))
            .map(|p| p.name.clone());

        patterns.push(DetectedPattern::CallbackAsync {
            callback_param,
            user_data_param,
        });
    }

    // Batch operation pattern (array parameters)
    let array_params: Vec<_> = func
        .params
        .iter()
        .filter(|p| p.pointer_depth > 0)
        .map(|p| p.name.clone())
        .collect();

    if array_params.len() > 1 {
        if let Some(batch_param) = func.params.iter().find(|p| {
            p.name.contains("count")
                || p.name.contains("Count")
                || p.name.contains("num")
                || p.name.contains("Num")
        }) {
            patterns.push(DetectedPattern::BatchOperation {
                batch_size_param: batch_param.name.clone(),
                array_params,
            });
        }
    }

    // Configuration setter pattern (Set* functions)
    if func.name.starts_with("cudnnSet") || func.name.starts_with("cudaSet") {
        if let Some(first_param) = func.params.first() {
            patterns.push(DetectedPattern::ConfigSetter {
                configures_type: first_param.ty.clone(),
                parameter_name: first_param.name.clone(),
            });
        }
    }

    // Query/getter pattern (Get* functions)
    if func.name.starts_with("cudnnGet") || func.name.starts_with("cudaGet") {
        let output_params: Vec<_> = func
            .params
            .iter()
            .filter(|p| p.pointer_depth > 0 && p.pointer_mut.first().copied().unwrap_or(false))
            .map(|p| p.name.clone())
            .collect();

        if !output_params.is_empty() {
            if let Some(first_param) = func.params.first() {
                patterns.push(DetectedPattern::QueryGetter {
                    queries_type: first_param.ty.clone(),
                    output_params,
                });
            }
        }
    }

    patterns
}

/// Detect transformations applied to the function
fn detect_transformations(func: &FfiFunction, patterns: &[DetectedPattern]) -> Vec<Transformation> {
    let mut transformations = Vec::new();

    // Error to Result transformation
    if patterns
        .iter()
        .any(|p| matches!(p, DetectedPattern::ReturnsErrorCode { .. }))
    {
        transformations.push(Transformation::ErrorToResult {
            from_type: func.return_type.clone(),
            success_value: "0".to_string(),
        });
    }

    // Pointer to reference transformations
    for param in &func.params {
        if param.pointer_depth == 1 {
            let is_mut = param.pointer_mut.first().copied().unwrap_or(false);

            // Don't transform output parameters to references
            let is_output = is_mut && param.pointer_depth == 1;

            if !is_output {
                transformations.push(Transformation::PointerToReference {
                    param_name: param.name.clone(),
                    is_mutable: is_mut,
                });
            }
        }
    }

    // C string transformations
    for param in &func.params {
        if param.ty.contains("char") && param.pointer_depth > 0 {
            transformations.push(Transformation::CStrToStr {
                param_name: param.name.clone(),
            });
        }
    }

    // Callback to closure
    if let Some(DetectedPattern::CallbackAsync { callback_param, .. }) = patterns
        .iter()
        .find(|p| matches!(p, DetectedPattern::CallbackAsync { .. }))
    {
        transformations.push(Transformation::CallbackToClosure {
            callback_param: callback_param.clone(),
            lifetime: Some("'a".to_string()),
        });
    }

    // Array + length to slice
    for param in &func.params {
        if param.pointer_depth > 0 && !param.name.contains("size") {
            // Look for corresponding size parameter
            if let Some(size_param) = func.params.iter().find(|p| {
                (p.name.contains("size") || p.name.contains("Size") || p.name.contains("count"))
                    && p.pointer_depth == 0
            }) {
                transformations.push(Transformation::ArrayToSlice {
                    ptr_param: param.name.clone(),
                    len_param: size_param.name.clone(),
                });
                break;
            }
        }
    }

    transformations
}

/// Calculate confidence in the categorization
fn calculate_confidence(
    categorization: &CategorizationReason,
    patterns: &[DetectedPattern],
) -> f32 {
    let base_confidence = match categorization {
        CategorizationReason::LifecyclePair { .. } => 0.95,
        CategorizationReason::ReceiverParameter { .. } => 0.85,
        CategorizationReason::OutputParameter { .. } => 0.80,
        CategorizationReason::Standalone { .. } => 0.70,
        CategorizationReason::Builder { .. } => 0.75,
    };

    // Boost confidence if multiple patterns detected
    let pattern_boost = (patterns.len() as f32 * 0.05).min(0.15);

    (base_confidence + pattern_boost).min(1.0)
}

/// Detect async candidates
fn detect_async_candidates(ffi_functions: &[FfiFunction]) -> Vec<AsyncCandidate> {
    let mut candidates = Vec::new();

    for func in ffi_functions {
        // Functions with callbacks are async candidates
        if func
            .params
            .iter()
            .any(|p| p.ty.contains("Callback") || p.ty.contains("callback"))
        {
            candidates.push(AsyncCandidate {
                function: func.name.clone(),
                reason: "Has callback parameter".to_string(),
                pattern: AsyncPattern::Callback,
                confidence: 0.85,
            });
        }

        // Functions with "Async" in name
        if func.name.contains("Async") || func.name.contains("async") {
            candidates.push(AsyncCandidate {
                function: func.name.clone(),
                reason: "Name contains 'Async'".to_string(),
                pattern: AsyncPattern::StreamOperation,
                confidence: 0.90,
            });
        }

        // Stream-based operations
        if func
            .params
            .iter()
            .any(|p| p.ty.contains("Stream") || p.name.contains("stream"))
        {
            candidates.push(AsyncCandidate {
                function: func.name.clone(),
                reason: "Uses stream parameter".to_string(),
                pattern: AsyncPattern::StreamOperation,
                confidence: 0.75,
            });
        }
    }

    candidates
}

/// Detect memory pool opportunities
fn detect_memory_pool_opportunities(ffi_functions: &[FfiFunction]) -> Vec<MemoryPoolOpportunity> {
    let mut opportunities = Vec::new();

    // Find workspace allocation patterns
    let workspace_queries: Vec<_> = ffi_functions
        .iter()
        .filter(|f| f.name.contains("GetWorkspaceSize") || f.name.contains("GetSize"))
        .map(|f| f.name.clone())
        .collect();

    if !workspace_queries.is_empty() {
        opportunities.push(MemoryPoolOpportunity {
            functions: workspace_queries.clone(),
            reason: "Multiple workspace size queries suggest temporary allocations".to_string(),
            estimated_benefit: "Pool could reduce allocation overhead by 50-80%".to_string(),
        });
    }

    // Find allocation/deallocation pairs
    let allocations: Vec<_> = ffi_functions
        .iter()
        .filter(|f| f.name.contains("Alloc") || f.name.contains("Create"))
        .map(|f| f.name.clone())
        .collect();

    if allocations.len() > 5 {
        opportunities.push(MemoryPoolOpportunity {
            functions: allocations,
            reason: "Many allocation functions suggest frequent object creation".to_string(),
            estimated_benefit: "Object pool could reduce allocation costs".to_string(),
        });
    }

    opportunities
}

/// Infer the return type for the wrapper
fn infer_return_type(func: &FfiFunction, transformations: &[Transformation]) -> String {
    // Check if we transform error to Result
    let has_error_transform = transformations
        .iter()
        .any(|t| matches!(t, Transformation::ErrorToResult { .. }));

    // Check for output parameters that become return values
    let output_transforms: Vec<_> = transformations
        .iter()
        .filter_map(|t| match t {
            Transformation::OutputToReturn { param_name, .. } => Some(param_name.clone()),
            _ => None,
        })
        .collect();

    if has_error_transform {
        if output_transforms.is_empty() {
            "Result<(), Error>".to_string()
        } else if output_transforms.len() == 1 {
            format!("Result<{}, Error>", "T") // Simplified
        } else {
            format!("Result<({}), Error>", "T, U") // Tuple return
        }
    } else {
        func.return_type.clone()
    }
}

/// Determine if the wrapper should be marked unsafe
fn requires_unsafe(func: &FfiFunction, transformations: &[Transformation]) -> bool {
    // Check for inherently unsafe patterns that can't be fully transformed
    let has_untransformed_raw_pointers = func.params.iter().any(|p| {
        p.pointer_depth > 0 && !transformations.iter().any(|t| {
            matches!(t, Transformation::PointerToReference { param_name, .. } if param_name == &p.name)
        })
    });

    // Check for variadic arguments (always unsafe) - detected via name patterns
    let is_variadic =
        func.name.contains("printf") || func.name.contains("scanf") || func.name.ends_with("_v");

    // Check for function pointers in parameters (usually unsafe)
    let has_fn_ptr = func
        .params
        .iter()
        .any(|p| p.ty_spec.fn_ptr.is_some() || p.ty.contains("(*"));

    // If we have untransformed unsafe aspects, mark as unsafe
    if has_untransformed_raw_pointers || is_variadic || has_fn_ptr {
        return true;
    }

    // If we successfully transform all unsafe aspects, mark as safe
    let has_pointer_transform = transformations
        .iter()
        .any(|t| matches!(t, Transformation::PointerToReference { .. }));

    let has_error_transform = transformations
        .iter()
        .any(|t| matches!(t, Transformation::ErrorToResult { .. }));

    // If we have both pointer and error handling, likely safe
    !(has_pointer_transform && has_error_transform)
}

// Re-use helper functions from original builder
fn is_output_parameter_function(func: &FfiFunction) -> bool {
    if let Some(first_param) = func.params.first() {
        if first_param.pointer_depth >= 1 {
            let first_is_mut = first_param.pointer_mut.first().copied().unwrap_or(false);
            if first_is_mut {
                return first_param.ty.contains("Handle")
                    || first_param.ty.ends_with("_t")
                    || first_param.ty.contains("Stream")
                    || first_param.ty.contains("Event");
            }
        }
    }
    false
}

fn to_wrapper_name(ffi_name: &str, source_library: Option<&str>) -> String {
    // Strip library prefix if known, otherwise use full name
    let name = if let Some(lib) = source_library {
        ffi_name.strip_prefix(lib).unwrap_or(ffi_name)
    } else {
        ffi_name
    };

    let mut result = String::new();
    let mut prev_lower = false;

    for (i, ch) in name.chars().enumerate() {
        if ch.is_uppercase() {
            if i > 0 && prev_lower {
                result.push('_');
            }
            result.push(ch.to_ascii_lowercase());
            prev_lower = false;
        } else {
            result.push(ch);
            prev_lower = ch.is_lowercase();
        }
    }

    result
}

fn extract_parameters(func: &FfiFunction, has_receiver: bool) -> Vec<WrapperParameter> {
    func.params
        .iter()
        .enumerate()
        .filter_map(|(i, param)| {
            // Skip first parameter if it's the receiver
            if i == 0 && has_receiver {
                return None;
            }

            Some(WrapperParameter {
                name: param.name.clone(),
                rust_type: param.ty.clone(),
                is_mut: param.pointer_depth > 0
                    && param.pointer_mut.first().copied().unwrap_or(false),
            })
        })
        .collect()
}

fn extract_constructor_parameters(func: &FfiFunction) -> Vec<WrapperParameter> {
    // Skip first parameter (output parameter that becomes return value)
    func.params
        .iter()
        .skip(1)
        .map(|param| WrapperParameter {
            name: param.name.clone(),
            rust_type: param.ty.clone(),
            is_mut: param.pointer_depth > 0 && param.pointer_mut.first().copied().unwrap_or(false),
        })
        .collect()
}
