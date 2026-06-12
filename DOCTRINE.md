# bindings-generat Universal Doctrine

## Purpose

This document defines the **universal principles** that guide FFI wrapper generation for **any** C library, regardless of domain. It replaces domain-specific doctrines with a single set of rules applied adaptively based on discovered library characteristics.

---

## Part 1: Immutable Principles

These apply to **every** generated wrapper, no exceptions.

### 1. Safety First: Make Invalid States Unrepresentable

Use Rust's type system to enforce invariants at compile time.

**Examples:**

- Null pointers → `Option<NonNull<T>>` or never exposed
- Handle validity → RAII types that can't be used after drop
- Initialization order → Type states (e.g., `Config<Uninitialized>` → `Config<Ready>`)

**Anti-pattern:** Exposing raw pointers and trusting documentation

### 2. Unsafe is Quarantined

All `unsafe` code must be:

- Isolated in the `-sys` crate (raw FFI bindings)
- Wrapped immediately in safe abstractions
- Documented with SAFETY comments explaining invariants
- Auditable (minimal surface area)

**The rule:** Public API of the safe wrapper crate contains zero `unsafe` blocks visible to users.

### 3. RAII for Resource Management

Every C resource with manual lifetime management becomes a Rust type with automatic cleanup.

**Pattern:**

```rust
pub struct Handle(NonNull<ffi::Handle>);

impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { ffi::destroy_handle(self.0.as_ptr()) }
    }
}
```

**The rule:** Users cannot leak resources through normal use (no manual cleanup calls).

### 4. Result for Fallibility

Functions that can fail return `Result<T, E>`, never raw error codes or null pointers.

**Pattern:**

```rust
// C: int cudnnCreate(cudnnHandle_t* handle);
// Rust:
pub fn create() -> Result<Handle, Error> { ... }
```

**The rule:** Success/failure is explicit in the type signature.

### 5. Compile-Time Safety Guarantees

Lifetime parameters enforce borrowing relationships at compile time.

**Pattern:**

```rust
pub struct Tensor<'ctx> {
    ptr: NonNull<ffi::TensorDescriptor>,
    _marker: PhantomData<&'ctx Context>,
}
```

**The rule:** If the C library documents "X must outlive Y", the Rust API enforces it with lifetimes.

### 6. Zero-Cost Abstractions

Safe wrappers should compile to the same machine code as calling raw FFI.

**Implementation:**

- Mark all methods with `#[inline]`
- Use `#[repr(transparent)]` for handle wrappers
- Avoid unnecessary copies or allocations

**The rule:** Safety should not cost runtime performance.

### 7. Idiomatic Rust Naming

Convert C naming conventions to Rust idioms automatically.

**Conversions:**

- `SCREAMING_SNAKE_CASE` → `SCREAMING_SNAKE_CASE` (constants)
- `camelCase` / `PascalCase` → `snake_case` (functions/methods)
- `T*` / `T_t` → `T` (remove pointer/typedef suffixes)

### 8. Documentation is Mandatory

Every public item must have documentation explaining:

- What it does (behavior)
- When it fails (errors)
- Safety requirements (if any `unsafe` exposure)
- Examples (when non-obvious)

**The rule:** `#![deny(missing_docs)]` in generated crates.

---

---

## Part 2: Adaptive Policies

These rules apply based on **discovered characteristics** of the C library, not assumptions about its domain.

### Handle Organization Policy

**Decision:** How to organize functions that operate on handles?

#### Rule 1: Context Pattern (Concentration > 70%)

**When:** One handle type dominates (appears in >70% of functions as first parameter).

**Generate:**

```rust
pub struct Context {
    handle: NonNull<ffi::ContextHandle>,
}

impl Context {
    pub fn operation_one(&mut self) -> Result<()> { ... }
    pub fn operation_two(&self, data: &[u8]) -> Result<Vec<u8>> { ... }
}
```

**Example:** cuDNN (`cudnnHandle_t` in 89% of functions) → `Cudnn` struct with methods like `cudnn.conv_forward()`, `cudnn.pool_forward()`, etc.

#### Rule 2: Module Functions (No Clear Concentration)

**When:** Functions distributed across multiple handle types, no clear primary.

**Generate:**

```rust
pub fn operation_with_handle_a(handle: &HandleA) -> Result<()> { ... }
pub fn operation_with_handle_b(handle: &HandleB) -> Result<()> { ... }
```

**Example:** OpenGL (many object types: textures, buffers, shaders) → module-level functions

#### Rule 3: Hybrid (Multiple Related Handles)

**When:** Clear hierarchy (parent creates children, children borrow from parent).

**Generate:**

```rust
pub struct Parent { ... }

impl Parent {
    pub fn create_child(&self) -> Child<'_> { ... }
}

pub struct Child<'parent> {
    handle: NonNull<ffi::ChildHandle>,
    _parent: PhantomData<&'parent Parent>,
}
```

**Example:** Vulkan (Instance → Device → Queue) → hierarchical types with lifetimes

**User Override:**

```toml
[handles.MyHandle]
pattern = "context"  # Force context even if heuristic says module
```

---

### Module Structure Policy

**Decision:** How to organize generated code into modules?

#### Rule 1: Flat Structure (< 50 functions)

**When:** Small library with few functions.

**Generate:**

``` text
lib.rs
  - All code in one file
```

#### Rule 2: By Handle Type (50-200 functions)

**When:** Medium library with multiple handle types.

**Generate:**

``` text
lib.rs
  mod context;
  mod descriptor;
  mod operations;
```

#### Rule 3: By Operation Family (> 200 functions)

**When:** Large library with clear function prefixes indicating families.

**Generate:**

``` text
lib.rs
  mod context;
  mod ops/
    mod conv;      // cudnnConv*
    mod pool;      // cudnnPool*
    mod activation; // cudnnActivation*
```

**Heuristic:** Detect common prefixes (70%+ of functions match pattern).

**User Override:**

```toml
[structure]
split_threshold = 30  # Split into modules at 30 functions instead of 50
family_detection = true  # Enable prefix-based family detection
```

---

### Error Handling Policy

**Decision:** How to represent errors?

#### Rule 1: Typed Error Enum (Clear Error Enum)

**When:** C library has enum with distinct error codes.

**Generate:**

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidValue,
    OutOfMemory,
    NotSupported,
    Unknown(i32),
}

impl std::error::Error for Error {}
impl std::fmt::Display for Error { ... }
```

#### Rule 2: Error with Message (String Errors)

**When:** C library provides error description strings.

**Generate:**

```rust
#[derive(Debug, Clone)]
pub struct Error {
    code: ErrorCode,
    message: String,
}
```

#### Rule 3: Simple Wrapper (Opaque Errors)

**When:** Can't determine error structure from headers.

**Generate:**

```rust
#[derive(Debug)]
pub struct Error(i32);
```

**User Override:**

```toml
[errors]
include_raw_code = true   # Add raw_code() method to Error
provide_context = true    # Add context strings from enrichment
```

---

### String Handling Policy

**Decision:** How to handle C strings (`const char*`, `char*`)?

#### Rule 1: UTF-8 with Validation (Default)

**When:** Library documented as UTF-8 or no encoding specified.

**Generate:**

```rust
// Input: &str (validates UTF-8)
// Output: Result<String, Utf8Error>
```

#### Rule 2: Lossy UTF-8

**When:** User prefers convenience over strict validation.

**Generate:**

```rust
// Input: &str
// Output: String (replaces invalid UTF-8 with �)
```

#### Rule 3: Bytes

**When:** Library explicitly uses non-UTF-8 encoding.

**Generate:**

```rust
// Input: &[u8]
// Output: Vec<u8>
```

**User Override:**

```toml
[strings]
handling = "lossy_utf8"  # Options: "utf8" | "lossy_utf8" | "bytes"
```

---

### Threading Policy

**Decision:** Should types be `Send` and `Sync`?

#### Rule 1: Thread-Safe (Documented as Thread-Safe)

**When:** Documentation explicitly states thread safety.

**Generate:**

```rust
unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}
```

#### Rule 2: Not Thread-Safe (Default)

**When:** No documentation about threading or explicit warnings.

**Generate:**

```rust
// No Send/Sync implementations
// PhantomData<*const ()> to prevent auto-impl
```

#### Rule 3: Mutex-Wrapped (Partial Thread Safety)

**When:** Type is thread-safe with external synchronization.

**Generate:**

```rust
pub struct ThreadSafeHandle {
    inner: Arc<Mutex<Handle>>,
}
```

**User Override:**

```toml
[handles.MyHandle]
thread_safety = "send_sync"  # Options: "none" | "send" | "send_sync" | "mutex"
```

---

### Builder Pattern Policy

**Decision:** When to generate builder pattern?

#### Rule 1: Complex Constructor (≥ 3 Parameters)

**When:** Create function has 3+ parameters.

**Generate:**

```rust
pub struct TensorDescriptorBuilder { ... }

impl TensorDescriptorBuilder {
    pub fn new() -> Self { ... }
    pub fn data_type(mut self, dt: DataType) -> Self { ... }
    pub fn dimensions(mut self, dims: &[i32]) -> Self { ... }
    pub fn build(self) -> Result<TensorDescriptor, Error> { ... }
}
```

#### Rule 2: Simple Constructor (< 3 Parameters)

**When:** Create function has < 3 parameters.

**Generate:**

```rust
impl Handle {
    pub fn new(param: i32) -> Result<Self, Error> { ... }
}
```

**User Override:**

```toml
[builders]
threshold = 2  # Generate builders for 2+ parameter constructors
required_validation = true  # Add compile-time validation with type states
```

---

## Part 3: User Override System

All adaptive policies can be overridden via configuration.

### Configuration File Format

`bindings-generat.toml`:

```toml
[doctrine]
# Global overrides
prefer_context_pattern = false
error_style = "result_simple"
string_handling = "utf8"

[structure]
split_threshold = 30
enable_submodules = true

[handles.SpecificHandle]
pattern = "context"
ownership = "unique"
thread_safety = "send_sync"

[builders]
threshold = 2
enable_type_states = true
```

### Override Priority

1. Explicit config file overrides (highest priority)
2. Heuristic-based policies
3. Conservative defaults (lowest priority)

---

## Part 4: The "Zen of FFI Wrappers"

Aphorisms for design decisions:

1. **Unsafe is a quarantine zone** — Put it in `-sys` and never let it escape
2. **Expose invariants as types, not comments** — `NonNull<T>`, not "`ptr` must not be null"
3. **Make the safe path the easy path** — Users shouldn't reach for `unsafe` to get work done
4. **Prefer lifetimes when honest; ownership when unclear** — Don't guess lifetime relationships
5. **Threading is part of the API** — Default to `!Send !Sync` unless proven safe
6. **Errors should be shaped, not sprayed** — `Result<T, E>` where `E` is meaningful
7. **Drop must mean "resource released"** — RAII is non-negotiable
8. **Generated docs are not optional** — Code without docs is just prettier C
9. **Consistency beats cleverness** — Predictable trumps ingenious
10. **Keep decisions deferrable** — Don't hardcode what can be discovered or configured
