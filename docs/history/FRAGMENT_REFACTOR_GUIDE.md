# Fragment System Refactor - Implementation Guide

## Quick Reference

This document ties together the architectural vision with concrete implementation steps.

**Related Documents:**

- [ARCHITECTURE.md](ARCHITECTURE.md) - Layered boundaries and North Star principles
- [DOCTRINE.md](DOCTRINE.md) - Universal FFI wrapping principles
- [FRAGMENT_SYSTEM.md](FRAGMENT_SYSTEM.md) - Technical implementation details
- [ROADMAP.md](ROADMAP.md#sprint-65-fragment-based-generation-architecture-) - Sprint 6.5 timeline
- [GENERATION_PIPELINE_OVERVIEW.md](GENERATION_PIPELINE_OVERVIEW.md) - Current architecture (to be replaced)

---

## The Vision

**One sentence:** Generate code as files in a temporary directory, then assemble them based on index files that describe module order.

**Core idea:** Deduplication becomes a filesystem operation (`if file_exists("tests/cudagraph_tests.rs")`), not complex state management.

---

## Why This Fixes Everything

### Current Problem: Duplicate Test Modules

```rust
// Current code in functional_tests.rs (line ~314)
for wrapper_type in wrapper_info.wrapper_types {  // Vec, not Set!
    writeln!(tests, "mod {}_tests {{", wrapper_type.name)?;
    // If wrapper_types contains "cudagraph" twice → duplicate mod cudagraph_tests
}
```

**Why this happens:** `WrapperInfo.wrapper_types` is a `Vec` without deduplication.

### Fragment-Based Solution

```rust
// New approach
for wrapper_type in wrapper_info.wrapper_types {
    let test_file = format!("tests/{}_tests.rs", wrapper_type.name);
    
    // Only write if doesn't already exist
    if !fragment_writer.exists(&test_file) {
        fragment_writer.write(&test_file, &generate_tests(wrapper_type))?;
        fragment_writer.append_to_index("tests.rs.index", &format!("mod {}_tests;", wrapper_type.name))?;
    }
}
```

**Result:** Even if `wrapper_types` contains duplicates, filesystem deduplicates automatically.

---

## Implementation Roadmap

### Week 1: Infrastructure

**Goal:** Working fragment read/write system

**Tasks:**

1. Create `src/generator/fragments/mod.rs`
2. Implement `FragmentWriter` struct
3. Implement `FragmentAssembler` struct
4. Add unit tests
5. Document API

**Success:** Can write fragments, read them back, assemble into coherent file

### Week 2: First Conversion

**Goal:** Fix duplicate test bug

**Tasks:**

1. Convert `src/generator/functional_tests.rs` to use `FragmentWriter`
2. Update tests to verify no duplicates
3. Run on cudnn-sys-test, verify clean compilation
4. Compare generated output to current (should be equivalent except ordering)

**Success:** cudnn-sys-test compiles without duplicate module errors

### Week 3: Characteristic-Based Layout

**Goal:** Enable adaptive doctrine

**Tasks:**

1. Implement `LibraryCharacteristics` struct
2. Add detection logic (handle concentration, function families)
3. Implement `GeneratedLayout` determination
4. Wire in user overrides from `bindings-generat.toml`

**Success:** Layout changes based on library structure, not hardcoded assumptions

### Weeks 4-5: Migrate Generators

**Goal:** All generators use fragments

**Tasks:**

1. Convert `wrappers.rs` (RAII wrappers)
2. Convert `errors.rs` (error enums)
3. Convert `methods.rs` (wrapper methods)
4. Convert `builders.rs` (builder patterns)
5. Convert `runtime_tests.rs` (integration tests)

**Success:** No more direct string appending anywhere in generation

### Week 6: Cleanup

**Goal:** Remove legacy code

**Tasks:**

1. Delete `GeneratedCode` struct
2. Remove all string buffer code
3. Update integration tests
4. Update documentation
5. Optional: Enable parallel generation

**Success:** Clean, maintainable generation pipeline

---

## Key Design Decisions

### 1. Fragment Granularity: Complete Logical Units

**Decision:** Fragments are complete, parseable Rust files (full module, struct + impl, etc.)

**Rationale:**

- Easy to inspect/debug
- Can be formatted independently
- Natural deduplication boundary

**Not:** Individual functions or impl blocks (too granular, coordination nightmare)

### 2. Index File Format: Plain Text Declarations

**Decision:** Index files contain module declarations in order, one per line

```text
mod errors;
mod context;
pub use errors::Error;
```

**Rationale:**

- Human readable
- Easy to parse
- Order is explicit
- Can be generated incrementally (append)

**Not:** JSON/TOML (over-engineered), binary (not inspectable)

### 3. Assembly Timing: After All Fragments Generated

**Decision:** Assembly is a separate phase after all generators complete

**Rationale:**

- Generators don't block each other
- Can parallelize generation (future)
- Easy to debug (inspect fragments before assembly)

**Not:** Incremental assembly (would reintroduce order dependencies)

### 4. Deduplication Strategy: Filesystem Check

**Decision:** `if !fragment_writer.exists(path) { write }`

**Rationale:**

- Simple
- Natural fit for file system
- No state to manage

**Not:** HashSet tracking (more state), content hashing (slower)

### 5. User Overrides: Configuration File

**Decision:** `bindings-generat.toml` overrides heuristics

**Rationale:**

- Explicit
- Version-controllable
- Per-project customization

**Not:** CLI flags (ephemeral), environment vars (hidden)

---

## Testing Strategy

### Unit Tests

- Fragment writing/reading
- Index file parsing
- Deduplication logic
- Characteristic detection
- Layout determination

### Integration Tests

- Full pipeline with fragment system
- Verify generated output matches expected
- Test with small, medium, large libraries
- Test deduplication (intentionally duplicate input)

### Regression Tests

- Compare generated code before/after refactor
- Should be equivalent (except maybe ordering)
- Use snapshot testing

---

## Migration Checklist

**Infrastructure:**

- [ ] `FragmentWriter` implemented
- [ ] `FragmentAssembler` implemented
- [ ] Unit tests passing
- [ ] API documented

**First Conversion:**

- [ ] `functional_tests.rs` converted
- [ ] Duplicate test bug fixed
- [ ] cudnn-sys-test compiles cleanly

**Characteristics System:**

- [ ] `LibraryCharacteristics` implemented
- [ ] Detection logic working
- [ ] `GeneratedLayout` determination
- [ ] User overrides wired in

**Generator Migration:**

- [ ] `wrappers.rs` converted
- [ ] `errors.rs` converted
- [ ] `methods.rs` converted
- [ ] `builders.rs` converted
- [ ] `runtime_tests.rs` converted

**Cleanup:**

- [ ] `GeneratedCode` deleted
- [ ] String buffer code removed
- [ ] Integration tests updated
- [ ] Documentation updated
- [ ] All tests passing

---

## Success Metrics

**Primary:**

- cudnn-sys-test compiles without duplicate module errors
- All existing tests pass
- Generated code quality unchanged (or better)

**Secondary:**

- Memory usage reduced for large libraries (measured)
- Generation time comparable (within 10%)
- Code is more maintainable (subjective but reviewable)

**Future:**

- Parallel generation enabled (2-3x speedup)
- New generators added without touching existing code
- Community contributors find it easy to extend

---

## When to Start

**Prerequisites:**

- ✅ Architecture documented (this document + related)
- ✅ Team alignment on approach
- ✅ Current test suite passing

**Ready to begin:** Yes, all prerequisites met.

**Recommendation:** Start Week 1 (Infrastructure) immediately.
