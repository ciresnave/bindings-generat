# GPU Integration Testing Guide

This document explains how to run integration tests that require GPU hardware (specifically NVIDIA RTX 4070).

## Prerequisites

1. **NVIDIA GPU**: RTX 4070 or compatible CUDA-capable GPU
2. **CUDA Toolkit**: Install from [NVIDIA CUDA Downloads](https://developer.nvidia.com/cuda-downloads)
3. **cuDNN** (optional): For deep learning library tests
4. **Vulkan SDK** (optional): For Vulkan API tests

## Checking GPU Availability

Run the GPU detection script:

```powershell
.\scripts\check_gpu.ps1
```

This will display:
- GPU model and compute capability
- CUDA version
- Available VRAM
- Driver version

## Running GPU Tests

### 1. Basic Runtime Tests

Runtime tests verify that FFI bindings work correctly with actual libraries:

```powershell
# Run all runtime tests
cargo test --features runtime-tests

# Run specific library tests
cargo test --features runtime-tests cuda
cargo test --features runtime-tests vulkan
```

### 2. GPU-Specific Integration Tests

These tests actually allocate GPU memory and perform operations:

```powershell
# Generate bindings for CUDA
bindings-generat --lib-name cuda --output cuda-bindings

# Build and test the generated bindings
cd cuda-bindings
cargo test --features runtime-tests

# Run with GPU validation
cargo test --features runtime-tests,gpu-validation
```

### 3. Performance Benchmarks

```powershell
# Run GPU performance benchmarks
cargo bench --features benchmarks,gpu-tests
```

## Test Categories

### Category 1: FFI Availability Tests
- **Purpose**: Verify FFI functions can be called
- **Requirements**: Library installed (e.g., CUDA runtime)
- **GPU Usage**: None (just checks symbols exist)

```rust
#[test]
fn test_cuda_malloc_available() {
    // Just checks function can be called
    assert!(ffi::cudaMalloc.is_some());
}
```

### Category 2: Lifecycle Tests  
- **Purpose**: Test create→use→destroy patterns
- **Requirements**: GPU present and initialized
- **GPU Usage**: Minimal (creates/destroys handles)

```rust
#[test]
#[cfg(feature = "runtime-tests")]
fn test_cuda_context_lifecycle() {
    let ctx = CudaContext::new().expect("Failed to create CUDA context");
    // Context automatically destroyed via Drop
}
```

### Category 3: Functional Tests
- **Purpose**: Verify actual GPU operations
- **Requirements**: GPU with sufficient VRAM
- **GPU Usage**: Allocates memory, runs kernels

```rust
#[test]
#[cfg(feature = "runtime-tests")]
fn test_cuda_memory_allocation() {
    let mut ptr = std::ptr::null_mut();
    let size = 1024 * 1024; // 1MB
    unsafe {
        let result = ffi::cudaMalloc(&mut ptr as *mut _ as *mut *mut c_void, size);
        assert_eq!(result, 0, "cudaMalloc failed");
        assert!(!ptr.is_null(), "Allocated pointer is null");
        ffi::cudaFree(ptr);
    }
}
```

### Category 4: Stress Tests
- **Purpose**: Test limits and error handling
- **Requirements**: GPU with VRAM monitoring
- **GPU Usage**: Heavy (tests memory limits, concurrent ops)

```rust
#[test]
#[cfg(all(feature = "runtime-tests", feature = "stress-tests"))]
fn test_cuda_memory_limits() {
    // Try to allocate increasingly large buffers until failure
    let mut size = 1024 * 1024; // Start at 1MB
    loop {
        let mut ptr = std::ptr::null_mut();
        let result = unsafe { ffi::cudaMalloc(&mut ptr as *mut _ as *mut *mut c_void, size) };
        if result != 0 {
            println!("Hit memory limit at {} bytes", size);
            break;
        }
        unsafe { ffi::cudaFree(ptr); }
        size *= 2;
    }
}
```

## Continuous Integration

### Local Testing

For development, run quick smoke tests:

```powershell
# Fast tests (no GPU required)
cargo test

# Medium tests (require GPU, but fast)
cargo test --features runtime-tests -- --test-threads=1

# Full suite (slow, runs all stress tests)
cargo test --all-features -- --test-threads=1
```

### CI/CD Integration

For automated testing on GPU runners:

```yaml
# .github/workflows/gpu-tests.yml
name: GPU Tests
on: [push, pull_request]

jobs:
  gpu-tests:
    runs-on: [self-hosted, gpu, rtx-4070]
    steps:
      - uses: actions/checkout@v3
      - name: Check GPU
        run: nvidia-smi
      - name: Run GPU tests
        run: cargo test --features runtime-tests
```

## Troubleshooting

### Test Failures

**Problem**: Tests fail with "CUDA not found"
**Solution**: 
```powershell
# Check CUDA installation
nvcc --version
# Verify GPU is visible
nvidia-smi
# Set CUDA paths if needed
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0"
```

**Problem**: Tests fail with "Out of memory"
**Solution**:
```powershell
# Check available VRAM
nvidia-smi
# Run tests sequentially to avoid contention
cargo test --features runtime-tests -- --test-threads=1
```

**Problem**: Tests timeout
**Solution**:
```powershell
# Increase test timeout
cargo test --features runtime-tests -- --test-threads=1 --nocapture
```

### Performance Issues

**Monitor GPU during tests**:
```powershell
# In separate terminal
nvidia-smi -l 1  # Update every second
```

**Profile GPU usage**:
```powershell
# Use Nsight Systems
nsys profile cargo test --features runtime-tests
```

## Test Organization

Generated test structure:

```
<output-dir>/
├── tests/
│   ├── integration_tests.rs      # FFI availability tests
│   ├── lifecycle_tests.rs        # Create/destroy tests  
│   ├── functional_tests.rs       # Actual GPU operations
│   └── stress_tests.rs           # Memory limits, concurrency
└── benches/
    └── gpu_benchmarks.rs         # Performance tests
```

## Best Practices

1. **Run tests sequentially** when using GPU:
   ```powershell
   cargo test --features runtime-tests -- --test-threads=1
   ```

2. **Clean up resources** between tests:
   ```rust
   #[test]
   fn test_something() {
       // Test code
       // Drop handles explicitly if needed
   }
   ```

3. **Use feature flags** to control test scope:
   ```toml
   [features]
   runtime-tests = []
   gpu-validation = ["runtime-tests"]
   stress-tests = ["gpu-validation"]
   ```

4. **Document GPU requirements** in test docs:
   ```rust
   /// # GPU Requirements
   /// - Minimum 4GB VRAM
   /// - Compute capability 7.5+
   /// - CUDA 11.0+
   #[test]
   #[cfg(feature = "gpu-validation")]
   fn test_heavy_computation() { }
   ```

## Examples

### Example: CUDA Memory Test

```rust
#[cfg(test)]
#[cfg(feature = "runtime-tests")]
mod cuda_memory_tests {
    use super::*;

    #[test]
    fn test_cuda_malloc_free() {
        const SIZE: usize = 1024 * 1024; // 1MB
        
        unsafe {
            let mut device_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            
            // Allocate
            let result = ffi::cudaMalloc(
                &mut device_ptr as *mut _ as *mut *mut std::ffi::c_void,
                SIZE
            );
            assert_eq!(result, 0, "cudaMalloc failed with code {}", result);
            assert!(!device_ptr.is_null(), "Allocated pointer is null");
            
            // Free
            let result = ffi::cudaFree(device_ptr);
            assert_eq!(result, 0, "cudaFree failed with code {}", result);
        }
    }

    #[test]
    fn test_cuda_memcpy() {
        const SIZE: usize = 1024;
        let host_data: Vec<u8> = (0..SIZE as u8).collect();
        
        unsafe {
            let mut device_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            
            // Allocate
            ffi::cudaMalloc(&mut device_ptr as *mut _ as *mut *mut std::ffi::c_void, SIZE);
            
            // Copy to device
            ffi::cudaMemcpy(
                device_ptr,
                host_data.as_ptr() as *const std::ffi::c_void,
                SIZE,
                ffi::cudaMemcpyKind::cudaMemcpyHostToDevice,
            );
            
            // Copy back
            let mut host_result = vec![0u8; SIZE];
            ffi::cudaMemcpy(
                host_result.as_mut_ptr() as *mut std::ffi::c_void,
                device_ptr,
                SIZE,
                ffi::cudaMemcpyKind::cudaMemcpyDeviceToHost,
            );
            
            assert_eq!(host_data, host_result);
            
            // Cleanup
            ffi::cudaFree(device_ptr);
        }
    }
}
```

### Example: Vulkan Instance Test

```rust
#[cfg(test)]
#[cfg(feature = "runtime-tests")]
mod vulkan_tests {
    use super::*;

    #[test]
    fn test_vulkan_instance_creation() {
        let app_info = ffi::VkApplicationInfo {
            sType: ffi::VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pNext: std::ptr::null(),
            pApplicationName: b"Test App\0".as_ptr() as *const i8,
            applicationVersion: 1,
            pEngineName: b"No Engine\0".as_ptr() as *const i8,
            engineVersion: 1,
            apiVersion: ffi::VK_API_VERSION_1_0,
        };

        let create_info = ffi::VkInstanceCreateInfo {
            sType: ffi::VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            pApplicationInfo: &app_info,
            enabledLayerCount: 0,
            ppEnabledLayerNames: std::ptr::null(),
            enabledExtensionCount: 0,
            ppEnabledExtensionNames: std::ptr::null(),
        };

        let mut instance: ffi::VkInstance = std::ptr::null_mut();
        let result = unsafe {
            ffi::vkCreateInstance(&create_info, std::ptr::null(), &mut instance)
        };

        assert_eq!(result, ffi::VK_SUCCESS);
        assert!(!instance.is_null());

        unsafe {
            ffi::vkDestroyInstance(instance, std::ptr::null());
        }
    }
}
```

## Summary

- **GPU tests are already generated** by the bindings generator
- **Enable with `--features runtime-tests`** flag
- **Run sequentially** with `--test-threads=1` to avoid GPU contention
- **Monitor GPU** with `nvidia-smi` during test runs
- **Stress tests** available with `--features stress-tests`

The RTX 4070 is more than capable of running all integration tests!
