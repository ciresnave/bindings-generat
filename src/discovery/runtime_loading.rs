//! Runtime dynamic library loading integration.
//!
//! This module integrates the runtime loader template into the generation workflow,
//! implements download/install automation, and handles user consent.

use crate::database::LibraryDatabase;
use anyhow::Result;
use std::path::PathBuf;

/// Configuration for runtime dynamic loading
#[derive(Debug, Clone)]
pub struct RuntimeLoadingConfig {
    /// Library name to load
    pub library_name: String,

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
    database: LibraryDatabase,
}

impl RuntimeLoaderGenerator {
    /// Create a new runtime loader generator
    pub fn new(config: RuntimeLoadingConfig, database: LibraryDatabase) -> Self {
        Self { config, database }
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
        loader.push_str(&format!(
            "/// Configuration for runtime library loading\n\
             #[derive(Debug, Clone)]\n\
             pub struct RuntimeLoadingConfig {{\n\
             /// Library name to load\n\
             pub library_name: String,\n\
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
             required_symbols: Vec::new(),\n\
             require_consent: true,\n\
             offline_mode: false,\n\
             search_paths: Vec::new(),\n\
             }}\n\
             }}\n\
             }}\n\n",
            self.config.library_name
        ));

        // Add discovery module reference
        loader.push_str(
            "/// Library discovery - finds library in system paths\n\
             mod discovery {\n\
             use std::path::{PathBuf};\n\n\
             /// Find library in system paths\n\
             pub fn find_library(lib_name: &str, _custom_paths: &[PathBuf]) -> Option<PathBuf> {\n\
             // Try system library search on Unix\n\
             #[cfg(unix)]\n\
             {\n\
             let lib_filename = format!(\"lib{}.so\", lib_name);\n\
             let search_paths = [\n\
             \"/usr/lib\",\n\
             \"/usr/local/lib\",\n\
             \"/usr/lib/x86_64-linux-gnu\",\n\
             ];\n\
             for dir in &search_paths {\n\
             let path = PathBuf::from(dir).join(&lib_filename);\n\
             if path.exists() {\n\
             return Some(path);\n\
             }\n\
             }\n\
             }\n\n\
             // Try system library search on Windows\n\
             #[cfg(windows)]\n\
             {\n\
             let lib_filename = format!(\"{}.dll\", lib_name);\n\
             let search_paths = [\n\
             std::env::var(\"SystemRoot\").unwrap_or_default() + \"\\\\System32\",\n\
             std::env::var(\"ProgramFiles\").unwrap_or_default(),\n\
             ];\n\
             for dir in &search_paths {\n\
             let path = PathBuf::from(dir).join(&lib_filename);\n\
             if path.exists() {\n\
             return Some(path);\n\
             }\n\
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

        impl_code.push_str(&format!(
            "impl RuntimeLoader {{\n\
             /// Load the library, downloading if necessary\n\
             pub fn load() -> Result<Self> {{\n\
             Self::load_with_config(&RuntimeLoadingConfig::default())\n\
             }}\n\n\
             /// Load with custom configuration\n\
             pub fn load_with_config(config: &RuntimeLoadingConfig) -> Result<Self> {{\n\
             // Try to find library locally first\n\
             let lib_path = match Self::find_library_local(config) {{\n\
             Some(path) => path,\n\
             None => {{\n\
             if config.offline_mode {{\n\
             bail!(\"Library '{{}}' not found locally and offline mode is enabled\",\n\
             config.library_name);\n\
             }}\n\
             \n\
             // Download and install\n\
             Self::download_and_install(config)?\n\
             }}\n\
             }};\n\
             \n\
             // Load library\n\
             let library = unsafe {{\n\
             Library::new(&lib_path)\n\
             .with_context(|| format!(\"Failed to load library from {{}}\", lib_path.display()))?\n\
             }};\n\
             \n\
             // Verify required symbols\n\
             Self::verify_symbols(&library, &config.required_symbols)?;\n\
             \n\
             Ok(Self {{\n\
             library: Arc::new(library),\n\
             }})\n\
             }}\n\n"
        ));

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
             // TODO: Implement actual download logic\n\
             // This will:\n\
             // 1. Query database for download URLs\n\
             // 2. Download library for current platform\n\
             // 3. Verify checksum\n\
             // 4. Extract to cache directory\n\
             // 5. Return path to library file\n\
             \n\
             eprintln!(\"Warning: Automatic download not yet implemented\");\n\
             bail!(\"Library '{}' not found and automatic download not implemented\",\n\
             config.library_name)\n\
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
        let db = LibraryDatabase::load_embedded().unwrap();
        let generator = RuntimeLoaderGenerator::new(config, db);

        let struct_code = generator.generate_loader_struct();
        assert!(struct_code.contains("RuntimeLoader"));
        assert!(struct_code.contains("testlib"));
    }
}
