# LLM + WrapperInfo Integration Plan

## Current Gap

**Issue**: The LLM orchestrator exists but doesn't receive WrapperInfo, so it can't make informed suggestions.

### What the LLM Currently Gets:
```rust
// From llm_doc_orchestrator.rs:172
async fn enhance_function_docs(&self, ffi_info: &FfiInfo) -> Result<Vec<EnhancedFunctionDoc>> {
    let prompt = format!(
        "Enhance documentation for this C function:\n\
         Function: {}\n\
         Return type: {}\n\
         Parameters: {}\n\
         Existing docs: {:?}\n\n",
        func.name, func.return_type, params, func.docs
    );
}
```

**Problem**: This only provides:
- Function name
- Types
- Parameter names
- Raw documentation

### What the LLM SHOULD Get (WrapperInfo):
- ✅ Detected patterns (callback, stream, memory allocation, etc.)
- ✅ Categorization reason (why it's a method vs static function)
- ✅ Confidence score (how sure we are about the categorization)
- ✅ Applied transformations (error handling, pointer conversions)
- ✅ Alternative designs considered
- ✅ Async candidates
- ✅ Memory pool opportunities

## Implementation Phases

### Phase 1: Enhance LLM Prompt with WrapperInfo ⭐ HIGH PRIORITY

#### 1.1 Update LLM Orchestrator Function Signature

**File**: `crates/ffi-analysis/src/analyzer/llm_doc_orchestrator.rs`

```rust
// Add WrapperInfo parameter
pub async fn enhance_documentation(
    &self, 
    ffi_info: &FfiInfo,
    wrapper_info: &WrapperInfo,  // NEW
) -> Result<EnhancedDocumentation>
```

#### 1.2 Create Rich Context Builder

**New function**: Build comprehensive context for LLM

```rust
fn build_function_context(
    func: &FfiFunction,
    wrapper_method: &WrapperMethod,
) -> String {
    format!(
        r#"=== Function Context ===
FFI Function: {}
Wrapper Name: {}
Kind: {:?}

=== Pattern Detection ===
Detected Patterns:
{}

=== Categorization ===
Reason: {:?}
Confidence: {:.0}%

=== Applied Transformations ===
{}

=== Alternative Designs Considered ===
{}

=== Recommendations Needed ===
1. Should this use async/await? (Callback pattern detected: {})
2. Suggest better parameter names if needed
3. Recommend additional safety checks
4. Suggest documentation improvements
5. Identify any missing error handling
"#,
        func.name,
        wrapper_method.wrapper_name,
        wrapper_method.method_kind,
        format_patterns(&wrapper_method.detected_patterns),
        wrapper_method.categorization_reason,
        wrapper_method.confidence * 100.0,
        format_transformations(&wrapper_method.transformations),
        format_alternatives(&wrapper_method.alternatives_considered),
        has_callback_pattern(&wrapper_method.detected_patterns)
    )
}
```

#### 1.3 Update Prompt Generation

**Enhanced prompt** with WrapperInfo context:

```rust
async fn enhance_function_docs(
    &self, 
    ffi_info: &FfiInfo,
    wrapper_info: &WrapperInfo,  // NEW
) -> Result<Vec<EnhancedFunctionDoc>> {
    for func in &ffi_info.functions {
        // Find corresponding wrapper method
        if let Some(method) = wrapper_info.methods.values()
            .find(|m| m.ffi_function == func.name) 
        {
            let context = build_function_context(func, method);
            
            let prompt = format!(
                "{}\n\n\
                Based on the pattern detection and confidence score above, provide:\n\
                1. Enhanced documentation\n\
                2. Async/await recommendation (if callback pattern detected)\n\
                3. Memory pool suggestion (if allocation pattern detected)\n\
                4. Additional safety checks needed\n\
                5. Better naming suggestions\n\
                6. Usage examples specific to detected patterns",
                context
            );
            
            // Query LLM with rich context
            let response = llm.query(&prompt).await?;
            
            // Parse and apply suggestions
            apply_llm_suggestions(method, &response);
        }
    }
}
```

### Phase 2: Parse and Apply LLM Suggestions

#### 2.1 Create Suggestion Parser

**New struct** to capture LLM suggestions:

```rust
#[derive(Debug, Clone)]
pub struct LlmSuggestions {
    /// Better function/parameter names
    pub naming_improvements: Vec<NamingImprovement>,
    
    /// Async conversion recommendation
    pub async_recommendation: Option<AsyncRecommendation>,
    
    /// Memory pool recommendation  
    pub memory_pool_suggestion: Option<MemoryPoolSuggestion>,
    
    /// Additional safety checks
    pub safety_checks: Vec<SafetyCheck>,
    
    /// Enhanced documentation
    pub enhanced_docs: String,
    
    /// Code examples
    pub examples: Vec<CodeExample>,
}

#[derive(Debug, Clone)]
pub struct AsyncRecommendation {
    pub should_convert: bool,
    pub confidence: f32,
    pub reasoning: String,
    pub example_code: String,
}

#[derive(Debug, Clone)]
pub struct MemoryPoolSuggestion {
    pub pool_type: String,  // "Fixed", "Growing", "Per-Thread"
    pub reasoning: String,
    pub estimated_benefit: String,
}
```

#### 2.2 Apply Suggestions to Generated Code

**File**: `crates/safe-wrappers-gen-rust/src/generator/mod.rs`

```rust
pub fn generate_code(
    ffi_info: &FfiInfo,
    analysis: &AnalysisResult,
    lib_name: &str,
    llm_enhancements: Option<&LlmSuggestions>,  // Changed from placeholder
) -> Result<GeneratedCode> {
    // Build WrapperInfo first
    let wrapper_info = build_wrapper_info(ffi_info, analysis);
    
    // Get LLM suggestions based on WrapperInfo
    let llm_suggestions = if let Some(llm) = llm_client {
        llm.enhance_with_wrapper_info(&wrapper_info).await?
    } else {
        None
    };
    
    // Apply suggestions during generation
    for method in &wrapper_info.methods {
        if let Some(suggestions) = llm_suggestions.get(&method.wrapper_name) {
            // Apply async conversion if recommended
            if let Some(async_rec) = &suggestions.async_recommendation {
                if async_rec.should_convert && async_rec.confidence > 0.7 {
                    generate_async_wrapper(method, async_rec);
                }
            }
            
            // Apply better naming
            let final_name = suggestions.naming_improvements
                .first()
                .map(|n| &n.suggested_name)
                .unwrap_or(&method.wrapper_name);
            
            // Use enhanced docs
            let docs = &suggestions.enhanced_docs;
        }
    }
}
```

### Phase 3: Implement Async Wrapper Generation

**New generator** for async conversions:

```rust
// File: crates/safe-wrappers-gen-rust/src/generator/async_wrappers.rs

pub fn generate_async_wrapper(
    method: &WrapperMethod,
    recommendation: &AsyncRecommendation,
) -> String {
    format!(
        r#"
/// Async version of {}
/// 
/// {}
pub async fn {}_async(&self, /* params */) -> Result<T, Error> {{
    let (tx, rx) = tokio::sync::oneshot::channel();
    
    // Call FFI with callback that sends to channel
    unsafe {{
        {}(
            self.handle,
            /* params */,
            Box::into_raw(Box::new(tx)) as *mut _,
            Some(async_callback),
        )
    }}?;
    
    // Await the result
    rx.await.map_err(|_| Error::CallbackFailed)?
}}

extern "C" fn async_callback(result: *mut T, user_data: *mut c_void) {{
    let tx = unsafe {{ Box::from_raw(user_data as *mut oneshot::Sender<T>) }};
    let _ = tx.send(unsafe {{ *result }});
}}
"#,
        method.wrapper_name,
        recommendation.reasoning,
        method.wrapper_name,
        method.ffi_function,
    )
}
```

### Phase 4: Real LLM Client Implementation

**Replace placeholder** with actual API call:

```rust
// File: crates/ffi-analysis/src/analyzer/llm_client.rs

use reqwest::Client;
use serde_json::json;

pub struct LlmClient {
    client: Client,
    api_key: String,
    model: String,  // "claude-3-5-sonnet-20241022", "gpt-4", etc.
}

impl LlmClient {
    pub fn new(api_key: String, model: String) -> Self {
        Self {
            client: Client::new(),
            api_key,
            model,
        }
    }
    
    pub async fn query(&self, prompt: &str) -> Result<String> {
        // Anthropic API (Claude)
        let response = self.client
            .post("https://api.anthropic.com/v1/messages")
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&json!({
                "model": self.model,
                "max_tokens": 4096,
                "messages": [{
                    "role": "user",
                    "content": prompt
                }]
            }))
            .send()
            .await?;
            
        let data: serde_json::Value = response.json().await?;
        let content = data["content"][0]["text"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Invalid response"))?;
            
        Ok(content.to_string())
    }
}
```

## Benefits Once Implemented

### 1. Smarter Naming
**Before** (pattern-based):
```rust
pub fn logs_register_callback(...)  // Generic
```

**After** (LLM-suggested):
```rust
pub fn register_logging_callback(...)  // More idiomatic
```

### 2. Automatic Async Conversion
**Input** (WrapperInfo):
```
Detected: CallbackAsync pattern with 85% confidence
Callback param: callbackFunc
User data param: userData
```

**LLM Output**:
```rust
// Automatically generates both sync and async versions:
pub fn logs_register_callback(...) -> Result<()>  // Original sync
pub async fn logs_register_callback_async(...) -> Result<()>  // New async
```

### 3. Memory Pool Recommendations
**Input** (WrapperInfo):
```
Detected: 36 functions with MemoryAllocation pattern
Average allocation size: 1KB-10MB
```

**LLM Output**:
```rust
// Suggests and generates:
pub struct CudaMemoryPool {
    small_pool: Pool<1KB>,
    medium_pool: Pool<1MB>,
    large_pool: Pool<10MB>,
}

impl CudnnHandle {
    pub fn with_pooled_memory(&self) -> PooledAllocator { ... }
}
```

### 4. Better Documentation
**Before**:
```rust
/// Function cudaDeviceRegisterAsyncNotification
pub fn device_register_async_notification(...) { }
```

**After** (LLM-enhanced):
```rust
/// Registers an asynchronous notification callback for device events
///
/// # Pattern Detected
/// This function uses a callback-based async pattern. Consider using
/// the async version (`device_register_async_notification_async`) for
/// tokio-based applications.
///
/// # Examples
/// ```rust
/// // Sync version
/// handle.device_register_async_notification(|event| {
///     println!("Event: {:?}", event);
/// })?;
///
/// // Async version (recommended)
/// let event = handle.device_register_async_notification_async().await?;
/// ```
pub fn device_register_async_notification(...) { }
```

## Implementation Checklist

### Phase 1: LLM Context Enhancement
- [ ] Update `llm_doc_orchestrator.rs` to accept `WrapperInfo`
- [ ] Create `build_function_context()` helper
- [ ] Format pattern detection for LLM consumption
- [ ] Format confidence scores and transformations
- [ ] Update all prompt generation to include WrapperInfo

### Phase 2: Suggestion Parsing
- [ ] Define `LlmSuggestions` struct
- [ ] Define `AsyncRecommendation` struct  
- [ ] Define `MemoryPoolSuggestion` struct
- [ ] Create parser for LLM JSON responses
- [ ] Handle parsing errors gracefully

### Phase 3: Code Generation Integration
- [ ] Update `generator/mod.rs` to pass WrapperInfo to LLM
- [ ] Apply naming suggestions
- [ ] Apply documentation improvements
- [ ] Generate async wrappers for recommendations
- [ ] Generate memory pool helpers

### Phase 4: Async Wrapper Generation
- [ ] Create `async_wrappers.rs` generator
- [ ] Generate tokio-based async versions
- [ ] Handle oneshot channels for callbacks
- [ ] Generate proper error handling
- [ ] Add async examples to docs

### Phase 5: LLM Client Implementation
- [ ] Replace placeholder `LlmClient`
- [ ] Add Anthropic API support (Claude)
- [ ] Add OpenAI API support (GPT-4)
- [ ] Add rate limiting
- [ ] Add retry logic
- [ ] Add cost tracking
- [ ] Make API key configurable

### Phase 6: Testing & Validation
- [ ] Test with actual CUDA bindings
- [ ] Validate async wrapper generation
- [ ] Verify memory pool suggestions are sound
- [ ] Check naming improvements are idiomatic
- [ ] Measure LLM API costs
- [ ] Create opt-in flag for LLM enhancement

## Configuration

**New config file**: `bindings-generat.toml`

```toml
[llm]
enabled = true
provider = "anthropic"  # or "openai"
model = "claude-3-5-sonnet-20241022"
api_key_env = "ANTHROPIC_API_KEY"
max_tokens = 4096
temperature = 0.3  # Lower for more deterministic output

[llm.features]
async_conversion = true
memory_pool_suggestions = true
naming_improvements = true
documentation_enhancement = true
safety_checks = true

[llm.thresholds]
async_confidence_min = 0.7  # Only convert if 70%+ confident
naming_confidence_min = 0.8  # Only rename if 80%+ confident
```

## Cost Estimation

**Per function enhancement** (with Claude 3.5 Sonnet):
- Input: ~1,500 tokens (WrapperInfo context)
- Output: ~500 tokens (suggestions)
- Cost: ~$0.006 per function

**For 430 CUDA functions**:
- Total cost: ~$2.58 per generation
- With caching: ~$0.50 per incremental update

**Value**: Worth the cost for production-ready bindings

## Next Steps

1. **Immediate**: Implement Phase 1 (LLM context enhancement)
2. **Week 1**: Implement Phase 2-3 (parsing and integration)
3. **Week 2**: Implement Phase 4-5 (async gen + real LLM client)
4. **Week 3**: Testing and validation
5. **Production**: Deploy with opt-in flag

## Success Metrics

- ✅ LLM receives complete WrapperInfo context
- ✅ 80%+ of async candidates get generated async versions
- ✅ 50%+ naming improvements accepted
- ✅ All suggestions are sound and compilable
- ✅ Generated code is more idiomatic than pattern-only version
- ✅ API costs stay under $5 per generation

---

**Status**: Not yet implemented, but WrapperInfo foundation is ready
**Next Action**: Implement Phase 1 - enhance LLM prompts with WrapperInfo
