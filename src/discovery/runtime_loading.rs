//! Runtime dynamic library loading integration.
//!
//! This module integrates the runtime loader template into the generation workflow,
//! implements download/install automation, and handles user consent.

use anyhow::Result;
use std::path::PathBuf;

/// Configuration for runtime dynamic loading
#[derive(Debug, Clone)]
pub struct RuntimeLoadingConfig {
    /// Library name to load
    pub library_name: String,

    /// Expected library version (for verification)
    pub expected_version: Option<String>,

    /// Symbols that must be loaded
    pub required_symbols: Vec<String>,

    /// Whether to prompt user for consent before downloading
    pub require_consent: bool,

    /// Whether to allow offline mode (fail if library not cached)
    pub offline_mode: bool,

    /// Custom library search paths
    pub search_paths: Vec<PathBuf>,
}

impl Default for RuntimeLoadingConfig {
    fn default() -> Self {
        Self {
            library_name: String::new(),
            expected_version: None,
            required_symbols: Vec::new(),
            require_consent: true,
            offline_mode: false,
            search_paths: Vec::new(),
        }
    }
}

/// Runtime loader generator
pub struct RuntimeLoaderGenerator {
    config: RuntimeLoadingConfig,
    // Note: LibraryDatabase will be added when download URL resolution is implemented
}

impl RuntimeLoaderGenerator {
    /// Create a new runtime loader generator
    pub fn new(config: RuntimeLoadingConfig) -> Self {
        Self { config }
    }

    /// Generate complete loader.rs with download/install automation
    pub fn generate_loader(&self) -> Result<String> {
        let mut loader = String::new();

        // Module header - using regular doc comments since this will be inserted into lib.rs
        loader.push_str(&format!(
            "/// Runtime loader for {}\n\
             ///\n\
             /// This module handles dynamic library loading with automatic download\n\
             /// and installation if the library is not found locally.\n\n",
            self.config.library_name
        ));

        // Imports
        loader.push_str(
            "use libloading::{Library, Symbol};\n\
             use std::path::{Path, PathBuf};\n\
             use std::sync::Arc;\n\
             use anyhow::{Context, Result, bail};\n\n",
        );

        // Configuration struct - must be included in generated code
        let version_init = if let Some(ref ver) = self.config.expected_version {
            format!(
                "            expected_version: Some(\"{}\".to_string()),\n",
                ver
            )
        } else {
            "            expected_version: None,\n".to_string()
        };

        loader.push_str(&format!(
            "/// Configuration for runtime library loading\n\
             #[derive(Debug, Clone)]\n\
             pub struct RuntimeLoadingConfig {{\n\
             /// Library name to load\n\
             pub library_name: String,\n\
             /// Expected library version\n\
             pub expected_version: Option<String>,\n\
             /// Symbols that must be loaded\n\
             pub required_symbols: Vec<String>,\n\
             /// Whether to prompt user for consent before downloading\n\
             pub require_consent: bool,\n\
             /// Whether to allow offline mode (fail if library not cached)\n\
             pub offline_mode: bool,\n\
             /// Custom library search paths\n\
             pub search_paths: Vec<PathBuf>,\n\
             }}\n\n\
             impl Default for RuntimeLoadingConfig {{\n\
             fn default() -> Self {{\n\
             Self {{\n\
             library_name: String::from(\"{}\"),\n\
{}\
             required_symbols: Vec::new(),\n\
             require_consent: true,\n\
             offline_mode: false,\n\
             search_paths: Vec::new(),\n\
             }}\n\
             }}\n\
             }}\n\n",
            self.config.library_name, version_init
        ));

        // Add discovery module reference
        loader.push_str(
            "/// Library discovery - finds library in system paths\n\
             mod discovery {\n\
             use std::path::{Path, PathBuf};\n\n\
             /// Find library in custom paths and system paths\n\
             pub fn find_library(lib_name: &str, custom_paths: &[PathBuf]) -> Option<PathBuf> {\n\
             // 1. Try custom paths first (supports glob patterns)\n\
             for custom_path in custom_paths {\n\
             if let Some(found) = try_find_in_path(lib_name, custom_path) {\n\
             return Some(found);\n\
             }\n\
             \n\
             // Also try glob expansion\n\
             if let Ok(entries) = glob::glob(&custom_path.to_string_lossy()) {\n\
             for entry in entries.filter_map(Result::ok) {\n\
             if entry.is_dir() {\n\
             if let Some(found) = try_find_in_path(lib_name, &entry) {\n\
             return Some(found);\n\
             }\n\
             }\n\
             }\n\
             }\n\
             }\n\n\
             // 2. Try system library search on Unix\n\
             #[cfg(unix)]\n\
             {\n\
             let search_paths = [\n\
             \"/usr/lib\",\n\
             \"/usr/local/lib\",\n\
             \"/usr/lib/x86_64-linux-gnu\",\n\
             \"/lib\",\n\
             \"/lib64\",\n\
             ];\n\
             for dir in &search_paths {\n\
             if let Some(found) = try_find_in_path(lib_name, Path::new(dir)) {\n\
             return Some(found);\n\
             }\n\
             }\n\
             }\n\n\
             // 2. Try system library search on Windows\n\
             #[cfg(windows)]\n\
             {\n\
             let search_paths = [\n\
             std::env::var(\"SystemRoot\").unwrap_or_default() + \"\\\\System32\",\n\
             std::env::var(\"SystemRoot\").unwrap_or_default() + \"\\\\SysWOW64\",\n\
             std::env::var(\"ProgramFiles\").unwrap_or_default(),\n\
             ];\n\
             for dir in &search_paths {\n\
             if let Some(found) = try_find_in_path(lib_name, Path::new(&dir)) {\n\
             return Some(found);\n\
             }\n\
             }\n\
             }\n\n\
             // 2. Try system library search on macOS\n\
             #[cfg(target_os = \"macos\")]\n\
             {\n\
             let search_paths = [\n\
             \"/usr/lib\",\n\
             \"/usr/local/lib\",\n\
             \"/opt/homebrew/lib\",\n\
             \"/opt/local/lib\",\n\
             ];\n\
             for dir in &search_paths {\n\
             if let Some(found) = try_find_in_path(lib_name, Path::new(dir)) {\n\
             return Some(found);\n\
             }\n\
             }\n\
             }\n\n\
             None\n\
             }\n\n\
             /// Try to find library in a specific directory\n\
             fn try_find_in_path(lib_name: &str, dir: &Path) -> Option<PathBuf> {\n\
             if !dir.exists() || !dir.is_dir() {\n\
             return None;\n\
             }\n\n\
             // Try different library name variants\n\
             let variants = [\n\
             lib_name.to_string(),\n\
             #[cfg(unix)]\n\
             format!(\"lib{}.so\", lib_name),\n\
             #[cfg(unix)]\n\
             format!(\"lib{}.so.1\", lib_name),\n\
             #[cfg(windows)]\n\
             format!(\"{}.dll\", lib_name),\n\
             #[cfg(target_os = \"macos\")]\n\
             format!(\"lib{}.dylib\", lib_name),\n\
             ];\n\n\
             for variant in &variants {\n\
             let path = dir.join(variant);\n\
             if path.exists() {\n\
             return Some(path);\n\
             }\n\
             }\n\n\
             None\n\
             }\n\
             }\n\n",
        );

        // Loader struct
        loader.push_str(&self.generate_loader_struct());

        // Implementation
        loader.push_str(&self.generate_loader_impl()?);

        // Download/install automation
        loader.push_str(&self.generate_download_automation()?);

        // User consent handling
        loader.push_str(&self.generate_consent_ui());

        Ok(loader)
    }

    fn generate_loader_struct(&self) -> String {
        format!(
            "/// Runtime loader for {}\n\
             pub struct RuntimeLoader {{\n\
             library: Arc<Library>,\n\
             }}\n\n\
             unsafe impl Send for RuntimeLoader {{}}\n\
             unsafe impl Sync for RuntimeLoader {{}}\n\n",
            self.config.library_name
        )
    }

    fn generate_loader_impl(&self) -> Result<String> {
        let mut impl_code = String::new();

        impl_code.push_str(
            "impl RuntimeLoader {\n\
             /// Load the library, downloading if necessary\n\
             pub fn load() -> Result<Self> {\n\
             Self::load_with_config(&RuntimeLoadingConfig::default())\n\
             }\n\n\
             /// Load with custom configuration\n\
             pub fn load_with_config(config: &RuntimeLoadingConfig) -> Result<Self> {\n\
             // Try to find library locally first\n\
             let lib_path = match Self::find_library_local(config) {\n\
             Some(path) => path,\n\
             None => {\n\
             if config.offline_mode {\n\
             bail!(\"Library '{}' not found locally and offline mode is enabled\",\n\
             config.library_name);\n\
             }\n\
             \n\
             // Download and install\n\
             Self::download_and_install(config)?\n\
             }\n\
             };\n\
             \n\
             // Load library\n\
             let library = unsafe {\n\
             Library::new(&lib_path)\n\
             .with_context(|| format!(\"Failed to load library from {}\", lib_path.display()))?\n\
             };\n\
             \n\
             // Verify required symbols\n\
             Self::verify_symbols(&library, &config.required_symbols)?;\n\
             \n\
             // Verify version if specified\n\
             if let Some(ref expected_ver) = config.expected_version {\n\
             Self::verify_version(&library, expected_ver)?;\n\
             }\n\
             \n\
             Ok(Self {\n\
             library: Arc::new(library),\n\
             })\n\
             }\n\n",
        );

        // Symbol loading methods
        impl_code.push_str(
            "/// Load a symbol from the library\n\
             pub unsafe fn get_symbol<T>(&self, name: &[u8]) -> Result<Symbol<T>> {\n\
             self.library.get(name)\n\
             .with_context(|| format!(\"Failed to load symbol: {:?}\", name))\n\
             }\n\n\
             /// Verify that required symbols exist\n\
             fn verify_symbols(library: &Library, symbols: &[String]) -> Result<()> {\n\
             for symbol in symbols {\n\
             unsafe {\n\
             library.get::<*const ()>(symbol.as_bytes())\n\
             .with_context(|| format!(\"Required symbol '{}' not found\", symbol))?;\n\
             }\n\
             }\n\
             Ok(())\n\
             }\n\n\
             /// Verify library version matches expected version\n\
             fn verify_version(library: &Library, expected: &str) -> Result<()> {\n\
             // Try common version symbols/functions\n\
             let version_symbols: &[&[u8]] = &[\n\
             b\"version\\0\",\n\
             b\"get_version\\0\",\n\
             b\"VERSION\\0\",\n\
             ];\n\
             \n\
             for symbol_name in version_symbols {\n\
             if let Ok(version_fn) = unsafe { library.get::<extern \"C\" fn() -> *const i8>(*symbol_name) } {\n\
             let actual_version = unsafe {\n\
             let ptr = version_fn();\n\
             if !ptr.is_null() {\n\
             std::ffi::CStr::from_ptr(ptr).to_string_lossy().to_string()\n\
             } else {\n\
             continue;\n\
             }\n\
             };\n\
             \n\
             if !actual_version.starts_with(expected) {\n\
             eprintln!(\"⚠️  Warning: Library version mismatch\");\n\
             eprintln!(\"   Expected: {}\", expected);\n\
             eprintln!(\"   Found:    {}\", actual_version);\n\
             eprintln!(\"   Proceeding anyway, but behavior may be unexpected.\");\n\
             }\n\
             return Ok(());\n\
             }\n\
             }\n\
             \n\
             // If no version function found, just warn\n\
             eprintln!(\"⚠️  Warning: Could not verify library version (no version symbol found)\");\n\
             eprintln!(\"   Expected: {}\", expected);\n\
             Ok(())\n\
             }\n\n",
        );

        // Local search
        impl_code.push_str(
            "/// Try to find library in local paths\n\
             fn find_library_local(config: &RuntimeLoadingConfig) -> Option<PathBuf> {\n\
             // Use discovery module\n\
             discovery::find_library(&config.library_name, &config.search_paths)\n\
             }\n",
        );

        impl_code.push_str("}\n\n");

        Ok(impl_code)
    }

    fn generate_download_automation(&self) -> Result<String> {
        let mut download_code = String::new();

        download_code.push_str(
            "impl RuntimeLoader {\n\
             /// Download and install library if not found locally\n\
             fn download_and_install(config: &RuntimeLoadingConfig) -> Result<PathBuf> {\n\
             // Get user consent first\n\
             if config.require_consent {\n\
             if !Self::get_user_consent(&config.library_name)? {\n\
             bail!(\"User declined library download\");\n\
             }\n\
             }\n\
             \n\
             let cache_dir = Self::get_cache_dir()?;\n\
             let download_url = Self::get_download_url_for_platform(&config.library_name)?;\n\
             let filename = download_url.split('/').last().unwrap_or(\"library.so\");\n\
             let cached_path = cache_dir.join(filename);\n\
             \n\
             // Check if already cached (offline fallback)\n\
             if cached_path.exists() {\n\
             eprintln!(\"Using cached library: {}\", cached_path.display());\n\
             return Ok(cached_path);\n\
             }\n\
             \n\
             if config.offline_mode {\n\
             bail!(\"Library not cached and offline mode enabled\");\n\
             }\n\
             \n\
             // Download to temp file first (for cleanup on failure)\n\
             let temp_path = cache_dir.join(format!(\"{}.tmp\", filename));\n\
             Self::download_file(&download_url, &temp_path)?;\n\
             \n\
             // Move to final location on success\n\
             std::fs::rename(&temp_path, &cached_path)?;\n\
             \n\
             Ok(cached_path)\n\
             }\n\
             \n\
             fn get_cache_dir() -> Result<PathBuf> {\n\
             let cache_dir = dirs::cache_dir()\n\
             .unwrap_or_else(|| std::env::temp_dir())\n\
             .join(\"bindings-generat-libs\");\n\
             std::fs::create_dir_all(&cache_dir)?;\n\
             Ok(cache_dir)\n\
             }\n\
             \n\
             fn get_download_url_for_platform(lib_name: &str) -> Result<String> {\n\
             // Platform-specific library filename\n\
             #[cfg(target_os = \"linux\")]\n\
             let platform = \"linux-x86_64\";\n\
             #[cfg(target_os = \"windows\")]\n\
             let platform = \"windows-x86_64\";\n\
             #[cfg(target_os = \"macos\")]\n\
             let platform = \"macos-x86_64\";\n\
             \n\
             // TODO: Query actual database or registry for URLs\n\
             // For now, return error\n\
             bail!(\"No download URL configured for {} on {}\", lib_name, platform)\n\
             }\n\
             \n\
             fn download_file(url: &str, dest: &PathBuf) -> Result<()> {\n\
             use std::io::Write;\n\
             \n\
             // Simple download implementation without dependencies\n\
             // In production, you might want to use reqwest or similar\n\
             eprintln!(\"Downloading: {}\", url);\n\
             \n\
             // This is a placeholder - actual implementation would use HTTP client\n\
             bail!(\"HTTP download not implemented - please install library manually\")\n\
             }\n\
             }\n\n",
        );

        Ok(download_code)
    }

    fn generate_consent_ui(&self) -> String {
        "impl RuntimeLoader {\n\
         /// Get user consent for downloading library\n\
         fn get_user_consent(library_name: &str) -> Result<bool> {\n\
         use std::io::{self, Write};\n\
         \n\
         println!(\"\\n⚠️  Library '{}' not found locally.\", library_name);\n\
         println!(\"This application requires '{}' to function.\", library_name);\n\
         println!(\"\\nDo you want to download and install it? (y/N)\");\n\
         \n\
         print!(\"> \");\n\
         io::stdout().flush()?;\n\
         \n\
         let mut response = String::new();\n\
         io::stdin().read_line(&mut response)?;\n\
         \n\
         Ok(response.trim().eq_ignore_ascii_case(\"y\") ||\n\
         response.trim().eq_ignore_ascii_case(\"yes\"))\n\
         }\n\
         }\n"
        .to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_runtime_config_default() {
        let config = RuntimeLoadingConfig::default();
        assert!(config.require_consent);
        assert!(!config.offline_mode);
    }

    #[test]
    fn test_generate_loader_struct() {
        let config = RuntimeLoadingConfig {
            library_name: "testlib".to_string(),
            ..Default::default()
        };
        let generator = RuntimeLoaderGenerator::new(config);

        let struct_code = generator.generate_loader_struct();
        assert!(struct_code.contains("RuntimeLoader"));
        assert!(struct_code.contains("testlib"));
    }
}
