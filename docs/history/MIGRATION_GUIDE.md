# Crate Separation Migration Guide

This directory contains scripts to migrate the monolithic `bindings-generat` crate into three separate workspace crates.

## 🎯 Goal

Separate the codebase into:
- **ffi-analysis** - Language-agnostic FFI pattern detection
- **ffi-bindings-gen-rust** - Unsafe Rust FFI bindings generation
- **safe-wrappers-gen-rust** - Safe, idiomatic Rust wrapper generation

## 📋 Prerequisites

- All existing code must be working and compiling
- Workspace must be on Rust 2024 edition
- No uncommitted changes (recommended)

## 🚀 Migration Steps

### Step 1: Run the Migration Script

```powershell
.\migrate-to-crates.ps1
```

This script will:
1. Create the three new crate directories
2. Copy all source files from `src/` to the appropriate crates
3. Update all imports to use the correct crate names
4. Comment out problematic `discovery` module references

**Expected Duration**: ~30 seconds

### Step 2: Verify the Migration

```powershell
.\verify-migration.ps1
```

This will:
- Check that all files were copied correctly
- Scan for common import issues
- Attempt to compile each crate individually
- Report any errors

### Step 3: Fix Compilation Errors

If the verification script reports errors, address them:

#### Common Issues:

**1. Discovery Module**
```
error[E0432]: unresolved import `crate::discovery`
```
**Fix**: The discovery module needs to be either:
- Moved to `ffi-analysis` crate
- Made into a separate workspace crate
- Removed if not needed for multi-language support

**2. Missing Dependencies**
```
error[E0433]: failed to resolve: use of unresolved crate
```
**Fix**: Add missing dependencies to the crate's `Cargo.toml`

**3. Cross-Crate Type References**
```
error[E0412]: cannot find type `SomeType` in this scope
```
**Fix**: Ensure the type is re-exported in the source crate's `lib.rs`

### Step 4: Update Main Crate

After the three new crates compile successfully, update the main crate:

#### 4a. Update `Cargo.toml` Dependencies

Add to `[dependencies]`:
```toml
ffi-analysis = { path = "crates/ffi-analysis" }
ffi-bindings-gen-rust = { path = "crates/ffi-bindings-gen-rust" }
safe-wrappers-gen-rust = { path = "crates/safe-wrappers-gen-rust" }
```

#### 4b. Update `src/lib.rs`

Remove old module declarations:
```rust
// DELETE THESE:
pub mod analyzer;
pub mod enrichment;
pub mod ffi;
pub mod generator;
pub mod assertions;
pub mod testing;
pub mod tooling;
```

Add new external crate references:
```rust
// ADD THESE:
pub use ffi_analysis as analyzer;
pub use ffi_bindings_gen_rust as ffi;
pub use safe_wrappers_gen_rust as generator;
```

Or use explicit imports:
```rust
use ffi_analysis::analyzer;
use ffi_bindings_gen_rust::ffi;
use safe_wrappers_gen_rust::generator;
```

#### 4c. Update `src/main.rs` and Other Files

Replace imports throughout the main crate:
```rust
// OLD:
use crate::analyzer::AnalysisResult;
use crate::ffi::FfiInfo;
use crate::generator::GeneratedCode;

// NEW:
use ffi_analysis::analyzer::AnalysisResult;
use c_header_analyzer::FfiInfo;
use safe_wrappers_gen_rust::generator::GeneratedCode;
```

### Step 5: Final Verification

```powershell
cargo check --workspace
cargo test --workspace
```

If everything compiles and tests pass, the migration is complete!

### Step 6: Test Bug Fixes

Regenerate and test with the three bug fixes:
```powershell
cargo run -- generate --lib cudnn --output ../cudnn-sys-test
cd ..\cudnn-sys-test
cargo check
```

Verify:
- ✅ No duplicate alias name errors
- ✅ Only valid RAII functions have builders
- ✅ Primitive types are correctly named (lowercase)

## 🔄 Rollback

If you encounter issues and want to revert:

```powershell
.\rollback-migration.ps1
```

This will delete the three new crates and restore the workspace to its original state.

## 📊 Migration Checklist

- [ ] Run `migrate-to-crates.ps1`
- [ ] Run `verify-migration.ps1`
- [ ] Fix any compilation errors in new crates
- [ ] Update main crate dependencies
- [ ] Update `src/lib.rs` module declarations
- [ ] Update imports in `src/main.rs` and other files
- [ ] Run `cargo check --workspace`
- [ ] Run `cargo test --workspace`
- [ ] Test bug fixes with cudnn generation
- [ ] Commit changes

## 🐛 Troubleshooting

### Files Not Copied

If `verify-migration.ps1` shows file count mismatches:
```powershell
# Re-run just the copy portion
.\migrate-to-crates.ps1
```

### Persistent Import Errors

Manually fix specific files:
```powershell
# Find all problematic imports
Select-String -Path "crates\ffi-analysis\src\**\*.rs" -Pattern "use crate::ffi::"
```

### Discovery Module Errors

The `discovery` module contains types like `ChangelogEntry` that are used in:
- `enrichment::context::EnhancedContext`
- `analyzer::AnalysisResult`

**Options:**
1. **Move to ffi-analysis** (if language-agnostic)
2. **Create separate crate** (if complex)
3. **Remove temporarily** (already commented out by migration script)

## 📚 Architecture Reference

See `CRATE_BOUNDARIES.md` for detailed information about:
- What data crosses each crate boundary
- API contracts between crates
- Future multi-language support design

## ✅ Success Criteria

The migration is successful when:
1. All three new crates compile independently
2. Main workspace compiles with new crate structure
3. All tests pass
4. Generated code (cudnn-sys-test) compiles
5. All three bug fixes work correctly

## 🎉 Post-Migration

After successful migration:
1. Remove old `src/analyzer`, `src/enrichment`, `src/ffi`, `src/generator` directories
2. Update documentation
3. Test thoroughly
4. Consider future Python/Go generator crates!

---

**Need Help?**  
Check `CRATE_BOUNDARIES.md` for architecture details or review the todo list for what remains.
