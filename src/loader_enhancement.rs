use std::env;
/// Enhanced Library Loader with Smart Discovery
///
/// This module provides intelligent library discovery using multiple strategies:
/// 1. Environment variable (BINDINGS_GENERAT_LIBRARY)
/// 2. System PATH search
/// 3. Windows Registry (for NVIDIA/CUDA libraries)
/// 4. pkg-config database
/// 5. Common installation directories
/// 6. Recursive filesystem search (fallback)
use std::path::{Path, PathBuf};
use tracing::info;

/// Configuration for library loader
pub struct LoaderConfig {
    /// Exact library name (without lib prefix or extension)
    pub library_name: String,
    /// Additional search paths to check first
    pub search_paths: Vec<PathBuf>,
    /// Whether to search system PATH
    pub search_system_path: bool,
    /// Whether to use Windows Registry (Windows only)
    pub search_registry: bool,
    /// Whether to try pkg-config
    pub use_pkg_config: bool,
    /// Whether to do fallback recursive search
    pub allow_recursive_search: bool,
}

impl Default for LoaderConfig {
    fn default() -> Self {
        Self {
            library_name: String::new(),
            search_paths: vec![],
            search_system_path: true,
            search_registry: true,
            use_pkg_config: true,
            allow_recursive_search: true,
        }
    }
}

/// Find library using smart discovery
pub fn find_library(config: LoaderConfig) -> Result<PathBuf, String> {
    info!("🔍 Library Loader: Searching for '{}'", config.library_name);

    // 1. Environment variable (highest priority)
    if let Ok(path) = env::var("BINDINGS_GENERAT_LIBRARY") {
        let pb = PathBuf::from(&path);
        if pb.exists() {
            info!("✓ Found via BINDINGS_GENERAT_LIBRARY: {}", pb.display());
            return Ok(pb);
        }
        info!(
            "⚠ BINDINGS_GENERAT_LIBRARY set but file not found: {}",
            path
        );
    }

    // 2. Custom search paths
    for search_path in &config.search_paths {
        if let Some(found) = check_directory_for_library(search_path, &config.library_name) {
            info!("✓ Found in custom search path: {}", found.display());
            return Ok(found);
        }
    }

    // 3. System PATH
    if config.search_system_path {
        if let Some(found) = search_system_path(&config.library_name) {
            info!("✓ Found in system PATH: {}", found.display());
            return Ok(found);
        }
    }

    // 4. Windows Registry (NVIDIA CUDA/cuDNN paths)
    #[cfg(target_os = "windows")]
    if config.search_registry {
        if let Some(found) = registry_support::search_windows_registry(&config.library_name) {
            info!("✓ Found via Windows Registry: {}", found.display());
            return Ok(found);
        }
    }

    // 5. pkg-config
    if config.use_pkg_config {
        if let Some(found) = search_pkg_config(&config.library_name) {
            info!("✓ Found via pkg-config: {}", found.display());
            return Ok(found);
        }
    }

    // 6. Common installation directories
    if let Some(found) = search_common_directories(&config.library_name) {
        info!("✓ Found in common directory: {}", found.display());
        return Ok(found);
    }

    // 7. Recursive filesystem search (last resort)
    if config.allow_recursive_search {
        info!("⚠ Starting recursive filesystem search (this may take a while)...");
        if let Some(found) = search_recursive(&config.library_name) {
            info!("✓ Found via recursive search: {}", found.display());
            return Ok(found);
        }
    }

    Err(format!(
        "Could not find library '{}'. Try setting BINDINGS_GENERAT_LIBRARY environment variable.",
        config.library_name
    ))
}

/// Check if library exists in a directory
fn check_directory_for_library(dir: &Path, lib_name: &str) -> Option<PathBuf> {
    if !dir.is_dir() {
        return None;
    }

    // Try exact filename
    let exact_path = dir.join(lib_name);
    if exact_path.exists() {
        return Some(exact_path);
    }

    // Try with common library extensions
    let extensions = get_library_extensions();
    for ext in extensions {
        let full_name = format!("{}{}", lib_name, ext);
        let lib_path = dir.join(&full_name);
        if lib_path.exists() {
            return Some(lib_path);
        }
    }

    // Try with lib prefix (Unix convention)
    let with_prefix = format!("lib{}", lib_name);
    for ext in get_library_extensions() {
        let full_name = format!("{}{}", with_prefix, ext);
        let lib_path = dir.join(&full_name);
        if lib_path.exists() {
            return Some(lib_path);
        }
    }

    None
}

/// Get platform-specific library extensions
fn get_library_extensions() -> Vec<&'static str> {
    #[cfg(target_os = "windows")]
    return vec![".dll", ".lib"];
    #[cfg(target_os = "macos")]
    return vec![".dylib", ".a"];
    #[cfg(target_os = "linux")]
    return vec![".so", ".a"];
    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    return vec![".so"];
}

/// Search system PATH for library
fn search_system_path(lib_name: &str) -> Option<PathBuf> {
    if let Ok(path_var) = env::var("PATH") {
        for path_str in env::split_paths(&path_var) {
            if let Some(found) = check_directory_for_library(&path_str, lib_name) {
                return Some(found);
            }
        }
    }
    None
}

/// Windows Registry support for improved library discovery
#[cfg(feature = "registry-lookup")]
mod registry_support {
    // use std::path::Path; // Unused
    use std::path::PathBuf;
    use winreg::RegKey;

    /// Search Windows Registry for common library installation paths
    pub fn search_windows_registry(lib_name: &str) -> Option<PathBuf> {
        // Check NVIDIA CUDA paths (cuDNN often installed here)
        let cuda_paths = vec![
            r"SOFTWARE\NVIDIA Corporation\NVIDIA CUDA Toolkit",
            r"SOFTWARE\NVIDIA\NCCL",
            r"SOFTWARE\NVIDIA\cuDNN",
        ];

        for reg_path in cuda_paths {
            let hklm = RegKey::predef(winreg::enums::HKEY_LOCAL_MACHINE);
            if let Ok(key) = hklm.open_subkey(reg_path) {
                if let Ok(install_path) = key.get_value::<String, _>("InstallPath") {
                    let bin_path = PathBuf::from(&install_path).join("bin");
                    if let Some(found) = super::check_directory_for_library(&bin_path, lib_name) {
                        return Some(found);
                    }
                    let lib_path = PathBuf::from(&install_path).join("lib");
                    if let Some(found) = super::check_directory_for_library(&lib_path, lib_name) {
                        return Some(found);
                    }
                }
            }
        }

        None
    }
}

/// Fallback: No Windows Registry support
#[cfg(not(feature = "registry-lookup"))]
mod registry_support {
    use std::path::PathBuf;

    pub fn search_windows_registry(_lib_name: &str) -> Option<PathBuf> {
        None
    }
}

/// Search pkg-config database for library
#[cfg(feature = "pkg-config-search")]
fn search_pkg_config(lib_name: &str) -> Option<PathBuf> {
    match pkg_config::probe_library(lib_name) {
        Ok(lib) => {
            // Try to get the library file path
            if let Some(link_path) = lib.link_paths.first() {
                return check_directory_for_library(link_path, lib_name);
            }
        }
        Err(_) => {}
    }
    None
}

#[cfg(not(feature = "pkg-config-search"))]
fn search_pkg_config(_lib_name: &str) -> Option<PathBuf> {
    None
}

/// Search common installation directories
fn search_common_directories(lib_name: &str) -> Option<PathBuf> {
    let search_dirs = get_common_search_directories();

    for base_dir in search_dirs {
        let base_path = PathBuf::from(&base_dir);

        // Check directly in base
        if let Some(found) = check_directory_for_library(&base_path, lib_name) {
            return Some(found);
        }

        // Check in bin subdirectory
        if let Some(found) = check_directory_for_library(&base_path.join("bin"), lib_name) {
            return Some(found);
        }

        // Check in lib subdirectory
        if let Some(found) = check_directory_for_library(&base_path.join("lib"), lib_name) {
            return Some(found);
        }

        // Check in x86_64 subdirectory (Windows CUDA)
        if let Some(found) =
            check_directory_for_library(&base_path.join("lib").join("x64"), lib_name)
        {
            return Some(found);
        }
    }

    None
}

/// Get common library installation directories
fn get_common_search_directories() -> Vec<&'static str> {
    #[cfg(target_os = "windows")]
    return vec![
        r"C:\Program Files\NVIDIA",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA",
        r"C:\Program Files (x86)\NVIDIA",
        r"C:\nvidia",
    ];

    #[cfg(target_os = "macos")]
    return vec!["/usr/local/cuda", "/opt/local", "/usr/local/opt"];

    #[cfg(target_os = "linux")]
    return vec!["/usr/local/cuda", "/opt/cuda", "/usr", "/usr/local"];

    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    return vec![];
}

/// Recursive directory search (last resort - slow)
fn search_recursive(lib_name: &str) -> Option<PathBuf> {
    let max_depth = 4; // Limit recursion depth to avoid searching entire filesystem

    #[cfg(target_os = "windows")]
    {
        search_recursive_from(Path::new(r"C:\"), lib_name, 0, max_depth)
    }

    #[cfg(target_os = "macos")]
    {
        search_recursive_from(Path::new("/"), lib_name, 0, max_depth)
    }

    #[cfg(target_os = "linux")]
    {
        search_recursive_from(Path::new("/"), lib_name, 0, max_depth)
    }
}

/// Helper for recursive search with depth limiting
fn search_recursive_from(
    dir: &Path,
    lib_name: &str,
    depth: usize,
    max_depth: usize,
) -> Option<PathBuf> {
    if depth > max_depth {
        return None;
    }

    // Check current directory
    if let Some(found) = check_directory_for_library(dir, lib_name) {
        return Some(found);
    }

    // Skip large/system directories to save time
    let skip_dirs = vec![
        "$RECYCLE.BIN",
        "System Volume Information",
        ".git",
        "node_modules",
    ];

    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                let dir_name = path.file_name().unwrap_or_default().to_string_lossy();
                if skip_dirs.iter().any(|skip| dir_name.contains(skip)) {
                    continue;
                }

                if let Some(found) = search_recursive_from(&path, lib_name, depth + 1, max_depth) {
                    return Some(found);
                }
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_get_library_extensions() {
        let exts = get_library_extensions();
        assert!(!exts.is_empty());

        #[cfg(target_os = "windows")]
        assert!(exts.contains(&".dll"));

        #[cfg(target_os = "macos")]
        assert!(exts.contains(&".dylib"));

        #[cfg(target_os = "linux")]
        assert!(exts.contains(&".so"));
    }

    #[test]
    fn test_check_directory_for_library() {
        // This will find system libraries
        let system_root = if cfg!(target_os = "windows") {
            Path::new(r"C:\Windows\System32")
        } else {
            Path::new("/usr/lib")
        };

        // Just test that the function doesn't panic
        let _ = check_directory_for_library(system_root, "nonexistent");
    }
}
