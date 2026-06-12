# Cross-Platform Testing

This document describes the cross-platform testing infrastructure for generated bindings.

## Overview

The bindings generator automatically creates platform-aware code with:
- `#[cfg(target_os = "...")]` attributes for platform-specific functions
- Conditional compilation for Windows, Linux, macOS
- Cross-platform test modules that verify behavior on each platform

## Platform Detection

### Supported Platforms

| Platform | `target_os` | `target_family` |
|----------|-------------|-----------------|
| Windows  | `windows`   | `windows`       |
| Linux    | `linux`     | `unix`          |
| macOS    | `macos`     | `unix`          |
| Android  | `android`   | `unix`          |
| iOS      | `ios`       | `unix`          |

### Architecture Support

| Architecture | `target_arch` |
|--------------|---------------|
| x86-64       | `x86_64`      |
| ARM64        | `aarch64`     |
| x86          | `x86`         |
| ARM          | `arm`         |

## Generated Test Structure

The generator creates platform-specific tests:

```rust
#[test]
fn test_windows_specific_function() {
    #[cfg(target_os = "windows")]
    {
        // Test Windows-specific implementation
        let result = ffi::windows_only_func();
        assert!(result.is_ok());
    }
    
    #[cfg(not(target_os = "windows"))]
    {
        // Verify function is not available
        // (will not compile on other platforms)
    }
}

#[test]
fn test_cross_platform_function() {
    // Available on all platforms
    let result = ffi::universal_func();
    assert!(result.is_ok());
}
```

## Local Testing

### Test on Current Platform

```powershell
# Run all tests
cargo test

# Run specific platform tests
cargo test --test cross_platform

# With verbose output
cargo test -- --nocapture
```

### Simulate Other Platforms

Use Docker for testing Linux binaries on Windows:

```powershell
# Build Linux binary in Docker
docker run --rm -v ${PWD}:/workspace -w /workspace rust:latest cargo test --target x86_64-unknown-linux-gnu

# Build for musl (static Linux)
docker run --rm -v ${PWD}:/workspace -w /workspace rust:latest cargo test --target x86_64-unknown-linux-musl
```

## CI/CD Integration

### GitHub Actions Matrix

```yaml
name: Cross-Platform Tests

on: [push, pull_request]

jobs:
  test:
    strategy:
      matrix:
        os: [ubuntu-latest, windows-latest, macos-latest]
        rust: [stable, beta]
    
    runs-on: ${{ matrix.os }}
    
    steps:
      - uses: actions/checkout@v3
      
      - name: Setup Rust
        uses: actions-rust-lang/setup-rust-toolchain@v1
        with:
          toolchain: ${{ matrix.rust }}
      
      - name: Run tests
        run: cargo test --all-features
      
      - name: Run cross-platform tests
        run: cargo test --test cross_platform
```

### Platform-Specific Tests

```yaml
jobs:
  windows-specific:
    runs-on: windows-latest
    steps:
      - uses: actions/checkout@v3
      - run: cargo test --features windows-only
  
  linux-specific:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - run: cargo test --features linux-only
  
  macos-specific:
    runs-on: macos-latest
    steps:
      - uses: actions/checkout@v3
      - run: cargo test --features macos-only
```

## Platform-Specific Features

### Conditional Compilation

Generated code uses Rust's cfg system:

```rust
// Windows-only function
#[cfg(target_os = "windows")]
pub fn create_window(hwnd: HWND) -> Result<Window, Error> {
    // Windows implementation
}

// Unix-only function
#[cfg(target_family = "unix")]
pub fn create_socket(fd: i32) -> Result<Socket, Error> {
    // Unix implementation
}

// Cross-platform with platform-specific impl
pub fn create_file(path: &str) -> Result<File, Error> {
    #[cfg(windows)]
    {
        // Windows file handling
    }
    
    #[cfg(unix)]
    {
        // Unix file handling
    }
}
```

### Feature Flags

Enable platform-specific features:

```toml
[features]
default = []
windows-specific = []
linux-specific = []
macos-specific = []
unix-family = ["linux-specific", "macos-specific"]
```

Test with specific features:

```powershell
# Test Windows-specific code
cargo test --features windows-specific

# Test all Unix variants
cargo test --features unix-family
```

## Testing Strategies

### 1. Compile-Time Verification

Tests that verify code compiles on target platforms:

```rust
#[test]
#[cfg(windows)]
fn test_windows_compilation() {
    // Just needs to compile
    let _ = ffi::WindowsSpecificStruct::new();
}
```

### 2. Runtime Verification

Tests that verify behavior:

```rust
#[test]
fn test_path_handling() {
    #[cfg(windows)]
    {
        assert_eq!(normalize_path("C:\\Users\\test"), "C:/Users/test");
    }
    
    #[cfg(unix)]
    {
        assert_eq!(normalize_path("/home/test"), "/home/test");
    }
}
```

### 3. Platform Detection Tests

Tests that verify correct platform detection:

```rust
#[test]
fn test_platform_detection() {
    #[cfg(windows)]
    assert_eq!(detect_platform(), Platform::Windows);
    
    #[cfg(target_os = "linux")]
    assert_eq!(detect_platform(), Platform::Linux);
    
    #[cfg(target_os = "macos")]
    assert_eq!(detect_platform(), Platform::MacOS);
}
```

## Common Patterns

### Pattern 1: Platform-Specific Types

```rust
#[cfg(windows)]
pub type Handle = winapi::HANDLE;

#[cfg(unix)]
pub type Handle = libc::c_int;
```

### Pattern 2: Platform-Specific Imports

```rust
#[cfg(windows)]
use windows::Win32::Foundation::HWND;

#[cfg(unix)]
use libc::{c_int, c_void};
```

### Pattern 3: Platform-Specific Constants

```rust
#[cfg(windows)]
pub const PATH_SEPARATOR: char = '\\';

#[cfg(unix)]
pub const PATH_SEPARATOR: char = '/';
```

## Troubleshooting

### Issue: Tests Pass Locally but Fail on CI

**Cause**: Different platforms or Rust versions

**Solution**:
```powershell
# Test with exact CI Rust version
rustup install 1.75.0
cargo +1.75.0 test

# Check platform-specific code
cargo check --target x86_64-pc-windows-msvc
cargo check --target x86_64-unknown-linux-gnu
```

### Issue: Platform-Specific Function Not Available

**Cause**: Missing cfg attribute

**Solution**: Verify the function has the correct attribute:
```rust
#[cfg(target_os = "windows")]
pub fn windows_func() { }
```

### Issue: Cross-Platform Test Fails on One Platform

**Cause**: Platform-specific behavior differences

**Solution**: Use conditional assertions:
```rust
#[test]
fn test_file_permissions() {
    let file = create_file("test.txt");
    
    #[cfg(unix)]
    assert_eq!(file.permissions().mode() & 0o777, 0o644);
    
    #[cfg(windows)]
    assert!(file.permissions().readonly() == false);
}
```

## Best Practices

1. **Always test on all target platforms** before release
2. **Use feature flags** for optional platform support
3. **Document platform requirements** in function docs
4. **Provide fallbacks** when possible
5. **Test both compilation and runtime** behavior

## Example: Complete Cross-Platform Test

```rust
#[cfg(test)]
mod cross_platform_tests {
    use super::*;

    #[test]
    fn test_library_initialization() {
        // Platform-agnostic setup
        let config = Config::default();
        
        // Platform-specific initialization
        #[cfg(windows)]
        let result = init_library_windows(&config);
        
        #[cfg(unix)]
        let result = init_library_unix(&config);
        
        // Platform-agnostic assertions
        assert!(result.is_ok());
        
        // Platform-specific verification
        #[cfg(windows)]
        assert!(result.unwrap().uses_win32_api());
        
        #[cfg(unix)]
        assert!(result.unwrap().uses_posix_api());
    }

    #[test]
    #[cfg(all(windows, target_arch = "x86_64"))]
    fn test_windows_x64_specific() {
        // Test specific to Windows x64
        assert!(std::mem::size_of::<usize>() == 8);
    }

    #[test]
    #[cfg(all(unix, not(target_os = "macos")))]
    fn test_linux_specific() {
        // Test for Linux (but not macOS)
        assert!(Path::new("/proc").exists());
    }
}
```

## Summary

- Cross-platform tests are **automatically generated** by the bindings generator
- Use `#[cfg(...)]` attributes for platform-specific code
- Test on **all target platforms** in CI/CD
- Use Docker for **local cross-platform testing**
- Document **platform requirements** clearly

The generated bindings include comprehensive cross-platform support out of the box!
