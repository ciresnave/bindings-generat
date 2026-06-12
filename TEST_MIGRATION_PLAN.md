# Test Migration Plan

## Summary
Successfully fixed all 14 production code compilation errors in the split crates. All three crates now compile:
- ✅ `ffi-analysis` - Compiles with warnings
- ✅ `ffi-bindings-gen-rust` - Compiles with 1 warning  
- ✅ `safe-wrappers-gen-rust` - Compiles with 53 warnings

Tests have been re-enabled. Currently **63 test compilation errors** remain.

## Error Analysis

### Error Categories (by frequency)

1. **Missing `return_spec` field** - 62 errors
   - FfiFunction structs missing the new required `return_spec: Option<TypeSpec>` field
   - Affects all test FFI function initializations

2. **FfiParam field changes** - 32 errors total
   - `is_pointer` removed → use `pointer_depth: usize`
   - `is_mut` removed → use `pointer_mut: Vec<bool>`
   - Affects ~26 test files with FfiParam initialization

3. **Duplicate `parsed_from` field** - 5 errors
   - Some tests specify `parsed_from` twice
   - Easy fix: remove duplicate

4. **Missing imports in main crate** - 4 errors
   - `crate::ffi::parser` doesn't exist (moved to crates)
   - `crate::analyzer::raii` import issues
   - These are in the old bindings-generat crate (can be ignored or fixed separately)

5. **Type mismatches** - 3 errors
   - Various type compatibility issues
   - Need case-by-case analysis

## Migration Strategy Options

### Option 1: Fully Automated Script (Recommended)
Create a PowerShell/Rust script that:
1. Finds all `FfiFunction` struct initializations in test code
2. Adds `return_spec: None,` field automatically
3. Finds all `FfiParam` struct initializations
4. Converts `is_pointer: true/false` → `pointer_depth: 1/0`
5. Converts `is_mut: true/false` → `pointer_mut: vec![true]/vec![]`
6. Removes duplicate `parsed_from` fields

**Pros:**
- Fast (< 5 minutes to write + run)
- Consistent fixes across all files
- Can handle 80-90% of errors automatically

**Cons:**
- May need manual fixes for complex cases
- Regex patterns need to be carefully crafted

**Estimated time:** 30 minutes total

### Option 2: Helper Functions + Manual Updates
Create test helper functions in each crate:
```rust
// In ffi-analysis/src/test_helpers.rs
pub fn make_test_function(name: &str, params: Vec<FfiParam>) -> FfiFunction {
    FfiFunction {
        name: name.to_string(),
        params,
        return_type: "void".to_string(),
        return_spec: None,  // Default for tests
        parsed_from: "test".to_string(),
        docs: None,
        // ... other defaults
    }
}

pub fn make_test_param(name: &str, ty: &str, is_pointer: bool, is_mut: bool) -> FfiParam {
    FfiParam {
        name: name.to_string(),
        ty: ty.to_string(),
        ty_spec: TypeSpec::Primitive,  // Default for tests
        pointer_depth: if is_pointer { 1 } else { 0 },
        pointer_mut: if is_mut { vec![true] } else { vec![] },
        parsed_from: "test".to_string(),
    }
}
```

Then manually update tests to use these helpers.

**Pros:**
- More maintainable long-term
- Type-safe
- Easier to update in future

**Cons:**
- More manual work (dozens of files to update)
- Takes longer

**Estimated time:** 2-3 hours

### Option 3: Hybrid Approach (Best Balance)
1. Create helper functions (10 minutes)
2. Use automated script for mechanical changes (20 minutes)
3. Manual cleanup for edge cases (30 minutes)

**Estimated time:** 1 hour

## Recommended Automated Script

```powershell
# Fix missing return_spec fields
Get-ChildItem -Path "crates" -Recurse -Filter "*.rs" | ForEach-Object {
    $content = Get-Content $_.FullName -Raw
    $original = $content
    
    # Add return_spec to FfiFunction initializations
    $content = $content -replace '(FfiFunction\s*\{[^}]*)(params:\s*vec!\[[^\]]*\])', '$1$2,
            return_spec: None'
    
    # Fix is_pointer -> pointer_depth
    $content = $content -replace 'is_pointer:\s*true', 'pointer_depth: 1'
    $content = $content -replace 'is_pointer:\s*false', 'pointer_depth: 0'
    
    # Fix is_mut -> pointer_mut  
    $content = $content -replace 'is_mut:\s*true', 'pointer_mut: vec![true]'
    $content = $content -replace 'is_mut:\s*false', 'pointer_mut: vec![]'
    
    if ($content -ne $original) {
        Set-Content $_.FullName -Value $content -NoNewline
        Write-Host "Fixed: $($_.FullName)"
    }
}
```

## Implementation Plan

### Phase 1: Automated Fixes (30 min)
1. ✅ Create test helper functions in both crates
2. Run automated PowerShell script to fix:
   - Missing `return_spec` fields
   - `is_pointer` → `pointer_depth` conversions  
   - `is_mut` → `pointer_mut` conversions
3. Verify compilation with `cargo test --no-run --workspace`

### Phase 2: Manual Cleanup (30 min)
1. Fix remaining compilation errors (type mismatches, etc.)
2. Review automated changes for correctness
3. Add `ty_spec` fields where needed

### Phase 3: Validation (30 min)
1. Compile all tests: `cargo test --no-run --workspace`
2. Run tests: `cargo test --workspace`
3. Fix any logic errors (not just compilation)
4. Document any tests that need more work

### Phase 4: Documentation (15 min)
1. Update README with migration status
2. Document any remaining TODOs
3. Create issues for deferred work

## Next Steps

**Immediate action required:**
Choose migration approach:
- [ ] Option 1: Fully Automated Script
- [ ] Option 2: Helper Functions + Manual
- [ ] Option 3: Hybrid Approach (Recommended)

**After choosing approach:**
1. Create test helper functions
2. Run automated fixes
3. Manually fix remaining errors
4. Run full test suite
5. Update documentation

## Success Criteria

- ✅ All production code compiles (DONE)
- [ ] All test code compiles
- [ ] All tests pass (or failures are documented)
- [ ] Migration complete marker: Remove all `#[cfg(all())]` comments
- [ ] Clean `cargo check --workspace` output
- [ ] Clean `cargo test --workspace` output

## Current Status

**Production Code:** ✅ COMPLETE
- ffi-analysis: ✅ Compiles
- ffi-bindings-gen-rust: ✅ Compiles  
- safe-wrappers-gen-rust: ✅ Compiles

**Test Code:** 🚧 IN PROGRESS  
- Tests re-enabled: ✅ Done
- Test errors identified: ✅ 63 errors categorized
- Test fixes: ⏳ Waiting for approach selection
