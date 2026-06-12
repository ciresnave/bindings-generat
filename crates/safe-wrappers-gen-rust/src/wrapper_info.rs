//! Wrapper Information Tracking
//!
//! This module tracks the complete decision trail from FFI function to wrapper,
//! enabling better analysis, testing, and documentation with pattern detection,
//! transformation tracking, and confidence scoring.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Method kind (static function, instance method, or constructor)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MethodKind {
    StaticFunction,
    InstanceMethod,
    Constructor,
}

/// Wrapper parameter information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WrapperParameter {
    pub name: String,
    pub rust_type: String,
    pub is_mut: bool,
}

/// Error type information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorTypeInfo {
    pub name: String,
    pub variants: Vec<String>,
    pub is_simple: bool,
}

/// Complete information about generated wrappers with decision tracking
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WrapperInfo {
    /// Methods and functions that were generated
    pub methods: HashMap<String, WrapperMethod>,

    /// Wrapper types created (RAII handles)
    pub wrapper_types: Vec<WrapperType>,

    /// Error type information
    pub error_type: Option<ErrorTypeInfo>,

    /// Generation decisions and rationale
    pub decisions: GenerationDecisions,
}

impl WrapperInfo {
    /// Create a new empty WrapperInfo
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a method to the wrapper info
    pub fn add_method(&mut self, method: WrapperMethod) {
        self.methods.insert(method.wrapper_name.clone(), method);
    }

    /// Add a wrapper type
    pub fn add_wrapper_type(&mut self, wrapper_type: WrapperType) {
        self.wrapper_types.push(wrapper_type);
    }

    /// Set error type information
    pub fn set_error_type(&mut self, error_type: ErrorTypeInfo) {
        self.error_type = Some(error_type);
    }

    /// Get all methods for a specific wrapper type
    pub fn methods_for_type(&self, type_name: &str) -> Vec<&WrapperMethod> {
        self.methods
            .values()
            .filter(|m| {
                if let Some(ref receiver) = m.receiver_type {
                    receiver == type_name
                } else {
                    false
                }
            })
            .collect()
    }

    /// Get all static functions (not methods)
    pub fn static_functions(&self) -> Vec<&WrapperMethod> {
        self.methods
            .values()
            .filter(|m| matches!(m.method_kind, MethodKind::StaticFunction))
            .collect()
    }

    /// Get all constructors
    pub fn constructors(&self) -> Vec<&WrapperMethod> {
        self.methods
            .values()
            .filter(|m| matches!(m.method_kind, MethodKind::Constructor))
            .collect()
    }
}

/// Enhanced wrapper method with decision tracking
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WrapperMethod {
    // === Original Info ===
    /// Original FFI function name
    pub ffi_function: String,

    /// Name in the wrapper API
    pub wrapper_name: String,

    /// Is it a free function, method, or constructor?
    pub method_kind: MethodKind,

    /// If it's a method, what type does it belong to?
    pub receiver_type: Option<String>,

    /// Parameters in the safe wrapper
    pub parameters: Vec<WrapperParameter>,

    /// Return type
    pub return_type: String,

    /// Whether this is marked unsafe
    pub is_unsafe: bool,

    /// Documentation summary
    pub doc_summary: Option<String>,

    // === NEW: Decision Tracking ===
    /// Why was this categorized this way?
    pub categorization_reason: CategorizationReason,

    /// What patterns were detected?
    pub detected_patterns: Vec<DetectedPattern>,

    /// Source location in original header
    pub source_location: Option<SourceLocation>,

    /// Which library this function belongs to (e.g., "cuda", "cudnn")
    pub source_library: Option<String>,

    /// What transformations were applied?
    pub transformations: Vec<Transformation>,

    /// Alternative designs that were considered
    pub alternatives_considered: Vec<AlternativeDesign>,

    /// Confidence in this categorization (0.0 - 1.0)
    pub confidence: f32,
}

/// Why a function was categorized as static/method/constructor
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CategorizationReason {
    /// Part of RAII lifecycle pair
    LifecyclePair {
        pair_id: String,
        role: LifecycleRole,
    },

    /// First parameter matches a known handle type
    ReceiverParameter {
        handle_type: String,
        parameter_name: String,
        is_mutable: bool,
    },

    /// Output parameter pattern detected
    OutputParameter {
        parameter_name: String,
        creates_type: String,
    },

    /// Standalone function (no pattern detected)
    Standalone { reason: String },

    /// Builder pattern detected
    Builder {
        builder_type: String,
        phase: BuilderPhase,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LifecycleRole {
    Constructor,
    Destructor,
    Method,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BuilderPhase {
    SetParameter,
    Build,
    Validate,
}

/// Patterns detected in FFI function
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DetectedPattern {
    /// Error code return pattern
    ReturnsErrorCode {
        error_type: String,
        success_value: String,
    },

    /// Callback-based async pattern
    CallbackAsync {
        callback_param: String,
        user_data_param: Option<String>,
    },

    /// Workspace size query pattern
    WorkspaceQuery {
        size_param: String,
        follows_by: Vec<String>, // Functions that use the size
    },

    /// Memory allocation pattern
    MemoryAllocation {
        size_param: String,
        flags_param: Option<String>,
    },

    /// Stream-based operation
    StreamBased {
        stream_param: String,
        is_async: bool,
    },

    /// Batch operation pattern
    BatchOperation {
        batch_size_param: String,
        array_params: Vec<String>,
    },

    /// Configuration setter pattern
    ConfigSetter {
        configures_type: String,
        parameter_name: String,
    },

    /// Query/getter pattern
    QueryGetter {
        queries_type: String,
        output_params: Vec<String>,
    },
}

/// Source location in original header file
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceLocation {
    pub file: String,
    pub line: u32,
    pub column: Option<u32>,
    pub header_comment: Option<String>,
}

/// Transformation applied to FFI function
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Transformation {
    /// Error code converted to Result
    ErrorToResult {
        from_type: String,
        success_value: String,
    },

    /// Raw pointer converted to reference
    PointerToReference {
        param_name: String,
        is_mutable: bool,
    },

    /// Output parameter converted to return value
    OutputToReturn {
        param_name: String,
        moved_to_position: usize, // Position in tuple return
    },

    /// Callback converted to closure
    CallbackToClosure {
        callback_param: String,
        lifetime: Option<String>,
    },

    /// Array pointer + length converted to slice
    ArrayToSlice {
        ptr_param: String,
        len_param: String,
    },

    /// Optional pointer (nullable) converted to Option<T>
    NullableToOption { param_name: String },

    /// C string converted to &str
    CStrToStr { param_name: String },

    /// Enum value converted to type-safe enum
    EnumToSafe {
        param_name: String,
        enum_type: String,
    },
}

/// Alternative design that was considered but not chosen
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlternativeDesign {
    pub description: String,
    pub reason_rejected: String,
    pub would_enable: Vec<String>, // What this would have enabled
    pub trade_offs: Vec<String>,
}

/// Enhanced wrapper type with provenance tracking
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WrapperType {
    /// Wrapper type name
    pub name: String,

    /// FFI handle type
    pub ffi_handle_type: String,

    /// Constructor function
    pub create_function: Option<String>,

    /// Destructor function
    pub destroy_function: Option<String>,

    /// Has Drop implementation
    pub has_drop: bool,

    /// Send trait
    pub is_send: bool,

    /// Sync trait
    pub is_sync: bool,

    // === NEW: Decision Tracking ===
    /// Why this type was created
    pub creation_reason: TypeCreationReason,

    /// What lifecycle pattern was detected
    pub lifecycle_pattern: LifecyclePattern,

    /// Builder associated with this type
    pub builder: Option<String>,

    /// What memory management strategy is used
    pub memory_strategy: MemoryStrategy,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TypeCreationReason {
    /// RAII pattern detected
    RaiiPattern {
        confidence: f32,
        detected_pairs: Vec<String>,
    },

    /// Opaque handle (no lifecycle detected)
    OpaqueHandle { reason: String },

    /// Smart pointer wrapper
    SmartPointer { wraps: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum LifecyclePattern {
    /// Simple create/destroy pair
    Simple {
        create_fn: String,
        destroy_fn: String,
    },

    /// Multiple constructors
    MultiConstructor {
        constructors: Vec<String>,
        destructor: String,
        default_constructor: String,
    },

    /// Reference counted
    RefCounted {
        acquire_fn: Option<String>,
        release_fn: String,
    },

    /// No lifecycle management
    None,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MemoryStrategy {
    /// Rust owns, calls destructor in Drop
    RustOwned,

    /// Shared ownership (reference counted)
    Shared,

    /// No ownership (lifetime-bound reference)
    Borrowed,

    /// Manual management required
    Manual,
}

/// Global generation decisions
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GenerationDecisions {
    /// Functions that were skipped and why
    pub skipped_functions: HashMap<String, SkipReason>,

    /// Types that weren't wrapped and why
    pub unwrapped_types: HashMap<String, String>,

    /// Async candidates identified but not converted
    pub async_candidates: Vec<AsyncCandidate>,

    /// Memory pool opportunities identified
    pub memory_pool_opportunities: Vec<MemoryPoolOpportunity>,

    /// Higher-level abstraction suggestions
    pub abstraction_suggestions: Vec<AbstractionSuggestion>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SkipReason {
    /// Deprecated in library
    Deprecated { since: String },

    /// Platform-specific
    PlatformSpecific { platforms: Vec<String> },

    /// Unsafe and no safe wrapper possible
    InherentlyUnsafe { reason: String },

    /// Duplicate of another function
    Duplicate { preferred: String },

    /// Internal/private function
    Internal,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AsyncCandidate {
    pub function: String,
    pub reason: String,
    pub pattern: AsyncPattern,
    pub confidence: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AsyncPattern {
    Callback,
    StreamOperation,
    LongRunning,
    EventBased,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryPoolOpportunity {
    pub functions: Vec<String>,
    pub reason: String,
    pub estimated_benefit: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbstractionSuggestion {
    pub name: String,
    pub combines: Vec<String>, // Functions/types it would combine
    pub rationale: String,
    pub example_usage: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decision_tracking() {
        let mut info = WrapperInfo::default();

        // Example: Track why cudnnCreate became a constructor
        let method = WrapperMethod {
            ffi_function: "cudnnCreate".to_string(),
            wrapper_name: "new".to_string(),
            method_kind: MethodKind::Constructor,
            receiver_type: None,
            parameters: vec![],
            return_type: "Result<CudnnHandle, Error>".to_string(),
            is_unsafe: false,
            doc_summary: Some("Creates a new cuDNN handle".to_string()),
            categorization_reason: CategorizationReason::LifecyclePair {
                pair_id: "cudnnHandle_t".to_string(),
                role: LifecycleRole::Constructor,
            },
            detected_patterns: vec![DetectedPattern::ReturnsErrorCode {
                error_type: "cudnnStatus_t".to_string(),
                success_value: "CUDNN_STATUS_SUCCESS".to_string(),
            }],
            source_location: Some(SourceLocation {
                file: "cudnn.h".to_string(),
                line: 142,
                column: Some(1),
                header_comment: Some("Creates a cuDNN library handle".to_string()),
            }),
            source_library: Some("cudnn".to_string()),
            transformations: vec![
                Transformation::ErrorToResult {
                    from_type: "cudnnStatus_t".to_string(),
                    success_value: "0".to_string(),
                },
                Transformation::OutputToReturn {
                    param_name: "handle".to_string(),
                    moved_to_position: 0,
                },
            ],
            alternatives_considered: vec![AlternativeDesign {
                description: "Return raw handle, require manual destroy".to_string(),
                reason_rejected: "Violates Rust RAII principles".to_string(),
                would_enable: vec!["Manual resource control".to_string()],
                trade_offs: vec!["Easy to leak resources".to_string()],
            }],
            confidence: 0.95,
        };

        info.methods.insert(method.wrapper_name.clone(), method);
        assert_eq!(info.methods.len(), 1);
    }
}
