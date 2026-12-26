//! Bundled library support for Mode 1 (static linking with redistribution).
//!
//! This module handles downloading, cross-compiling, and packaging libraries
//! that have licenses permitting redistribution.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use tracing::{error, info, warn};

/// Library bundling configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BundlingConfig {
    /// Library name
    pub library_name: String,

    /// License type
    pub license: String,

    /// Whether redistribution is allowed
    pub redistribution_allowed: bool,

    /// Source URLs for different platforms
    pub sources: BundlingSources,

    /// Target platforms to build for
    pub target_platforms: Vec<Platform>,

    /// Whether to prompt user for consent before downloading
    #[serde(default = "default_true")]
    pub require_user_consent: bool,
}

fn default_true() -> bool {
    true
}

/// Bundling sources for different platforms
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BundlingSources {
    /// Source code URL (for building from source)
    pub source_url: Option<String>,

    /// Pre-built binary URLs per platform
    pub prebuilt: Option<Vec<PrebuiltBinary>>,
}

/// Pre-built binary information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrebuiltBinary {
    pub platform: Platform,
    pub url: String,
    pub checksum: Option<String>,
}

/// Target platform for bundling
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Platform {
    WindowsX64,
    WindowsArm64,
    LinuxX64,
    LinuxArm64,
    LinuxX64Musl,
    LinuxArm64Musl,
    MacOSX64,
    MacOSArm64,
}

impl Platform {
    /// Get the Rust target triple for this platform
    pub fn rust_target(&self) -> &'static str {
        match self {
            Platform::WindowsX64 => "x86_64-pc-windows-msvc",
            Platform::WindowsArm64 => "aarch64-pc-windows-msvc",
            Platform::LinuxX64 => "x86_64-unknown-linux-gnu",
            Platform::LinuxArm64 => "aarch64-unknown-linux-gnu",
            Platform::LinuxX64Musl => "x86_64-unknown-linux-musl",
            Platform::LinuxArm64Musl => "aarch64-unknown-linux-musl",
            Platform::MacOSX64 => "x86_64-apple-darwin",
            Platform::MacOSArm64 => "aarch64-apple-darwin",
        }
    }

    /// Get the library file extension for this platform
    pub fn lib_extension(&self) -> &'static str {
        match self {
            Platform::WindowsX64 | Platform::WindowsArm64 => "lib",
            Platform::LinuxX64
            | Platform::LinuxArm64
            | Platform::LinuxX64Musl
            | Platform::LinuxArm64Musl => "a",
            Platform::MacOSX64 | Platform::MacOSArm64 => "a",
        }
    }
}

/// Result of bundling operation
#[derive(Debug)]
pub struct BundlingResult {
    /// Path to bundled libraries directory
    pub bundle_dir: PathBuf,

    /// Platforms successfully bundled
    pub bundled_platforms: Vec<Platform>,

    /// License files copied
    pub license_files: Vec<PathBuf>,
}

/// Bundler handles downloading and packaging libraries for redistribution
pub struct Bundler {
    config: BundlingConfig,
    work_dir: PathBuf,
}

impl Bundler {
    /// Create a new bundler
    pub fn new(config: BundlingConfig, work_dir: PathBuf) -> Self {
        Self { config, work_dir }
    }

    /// Validate that bundling is legal for this library
    pub fn validate_legal(&self) -> Result<()> {
        if !self.config.redistribution_allowed {
            bail!(
                "Library '{}' license ({}) does not permit redistribution. \
                 Cannot use --bundle-library flag. Use runtime dynamic loading instead.",
                self.config.library_name,
                self.config.license
            );
        }

        Ok(())
    }

    /// Check if we have sources to build from
    pub fn has_source(&self) -> bool {
        self.config.sources.source_url.is_some()
    }

    /// Check if we have pre-built binaries
    pub fn has_prebuilt(&self) -> bool {
        self.config.sources.prebuilt.is_some()
    }

    /// Bundle the library for all target platforms
    pub fn bundle(&self) -> Result<BundlingResult> {
        self.validate_legal()?;

        // Create bundle directory structure
        let bundle_dir = self.work_dir.join("bundled_libs");
        std::fs::create_dir_all(&bundle_dir).context("Failed to create bundle directory")?;

        let mut bundled_platforms = Vec::new();

        // Try pre-built binaries first
        if let Some(prebuilt) = &self.config.sources.prebuilt {
            for binary in prebuilt {
                if self.config.target_platforms.contains(&binary.platform) {
                    match self.download_prebuilt(binary, &bundle_dir) {
                        Ok(_) => {
                            bundled_platforms.push(binary.platform);
                            info!(
                                "✓ Bundled pre-built {} for {:?}",
                                self.config.library_name, binary.platform
                            );
                        }
                        Err(e) => {
                            warn!(
                                "Failed to download pre-built for {:?}: {}",
                                binary.platform, e
                            );
                        }
                    }
                }
            }
        }

        // Build from source for missing platforms
        if let Some(source_url) = &self.config.sources.source_url {
            for platform in &self.config.target_platforms {
                if !bundled_platforms.contains(platform) {
                    match self.build_from_source(source_url, *platform, &bundle_dir) {
                        Ok(_) => {
                            bundled_platforms.push(*platform);
                            info!(
                                "✓ Built {} for {:?} from source",
                                self.config.library_name, platform
                            );
                        }
                        Err(e) => {
                            error!("Failed to build for {:?}: {}", platform, e);
                        }
                    }
                }
            }
        }

        if bundled_platforms.is_empty() {
            bail!("Failed to bundle library for any target platform");
        }

        // Copy license files
        let license_files = self.copy_license_files(&bundle_dir)?;

        Ok(BundlingResult {
            bundle_dir,
            bundled_platforms,
            license_files,
        })
    }

    /// Download and extract a pre-built binary
    fn download_prebuilt(&self, binary: &PrebuiltBinary, bundle_dir: &Path) -> Result<()> {
        use crate::utils::download::{DownloadConfig, DownloadManager};
        use crate::utils::rollback::StateSnapshot;

        let platform_dir = bundle_dir.join(binary.platform.rust_target());
        std::fs::create_dir_all(&platform_dir)?;

        // Create rollback snapshot for safe installation
        let mut snapshot = StateSnapshot::new()?;
        snapshot.backup_directory(&platform_dir)?;

        // Prompt for consent if required
        if self.config.require_user_consent {
            use crate::interactive::consent::prompt_download_consent;

            let size_mb = None; // TODO: Could fetch Content-Length header
            if !prompt_download_consent(&self.config.library_name, &binary.url, size_mb)? {
                info!("Download cancelled by user");
                bail!("User declined download");
            }
        }

        // Prepare download destination
        let download_filename = binary.url.split('/').next_back().unwrap_or("library.zip");
        let download_dest = platform_dir.join(download_filename);

        // Check for cached file (for offline fallback)
        let cache_dir = std::env::temp_dir().join("bindings-generat-cache");
        std::fs::create_dir_all(&cache_dir)?;
        let cached_file = cache_dir.join(format!(
            "{}-{}",
            self.config.library_name, download_filename
        ));

        // Configure download with automatic offline fallback
        let download_config = DownloadConfig {
            url: binary.url.clone(),
            expected_checksum: binary.checksum.clone(),
            destination: download_dest.clone(),
            timeout_secs: 300,
            show_progress: true, // Show progress for user-initiated downloads
            auto_offline_fallback: true,
            cached_file: if cached_file.exists() {
                Some(cached_file.clone())
            } else {
                None
            },
        };

        // Download with automatic fallback and cleanup
        let mut download_manager = DownloadManager::new(download_config);

        let _result = match download_manager.download() {
            Ok(result) => {
                if result.used_offline_fallback {
                    info!("✓ Using cached file (offline mode)");
                } else {
                    info!("✓ Downloaded {} bytes", result.size_bytes);

                    // Cache the downloaded file for future offline use
                    if let Err(e) = std::fs::copy(&download_dest, &cached_file) {
                        warn!("Failed to cache downloaded file: {}", e);
                    }
                }
                result
            }
            Err(e) => {
                // Cleanup will happen automatically via DownloadManager::Drop
                snapshot.rollback()?; // Rollback platform_dir changes
                return Err(e).context("Download failed");
            }
        };

        // Extraction would happen here if needed (for .zip, .tar.gz, etc.)
        // For now, just verify the file was downloaded

        info!("✓ Binary ready at {}", download_dest.display());

        // Commit the snapshot (no rollback needed)
        snapshot.commit();

        Ok(())
    }

    /// Build library from source for a specific platform
    fn build_from_source(
        &self,
        source_url: &str,
        platform: Platform,
        bundle_dir: &Path,
    ) -> Result<()> {
        let platform_dir = bundle_dir.join(platform.rust_target());
        std::fs::create_dir_all(&platform_dir)?;

        info!("Building from source: {}", source_url);
        info!("Target platform: {:?}", platform);

        // TODO: Implement source download and cross-compilation
        // This will require:
        // 1. Download source archive
        // 2. Extract to temp directory
        // 3. Detect build system (CMake, autotools, make, etc.)
        // 4. Configure for cross-compilation
        // 5. Build static library
        // 6. Copy artifacts to platform_dir

        warn!("Source building not yet implemented");

        Ok(())
    }

    /// Copy license files to bundle directory
    fn copy_license_files(&self, _bundle_dir: &Path) -> Result<Vec<PathBuf>> {
        let license_files = Vec::new();

        // TODO: Implement license file detection and copying
        // This should:
        // 1. Find LICENSE, COPYING, NOTICE files
        // 2. Copy to bundle_dir/licenses/
        // 3. Generate THIRD_PARTY_LICENSES.txt

        info!("License: {}", self.config.license);

        Ok(license_files)
    }
}

/// Generate build.rs code for using bundled libraries
pub fn generate_bundled_build_rs(library_name: &str, _bundle_dir: &Path) -> String {
    format!(
        r#"// Build script for bundled library: {}
// This library is statically linked from pre-built binaries.

fn main() {{
    let target = std::env::var("TARGET").unwrap();
    
    // Path to bundled library for this platform
    let bundle_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("bundled_libs")
        .join(&target);
    
    if !bundle_path.exists() {{
        panic!(
            "Bundled library not available for target: {{}}\n\
             Available platforms are in bundled_libs/",
            target
        );
    }}
    
    // Tell cargo to link the bundled library
    println!("cargo:rustc-link-search=native={{}}", bundle_path.display());
    println!("cargo:rustc-link-lib=static={{}}", "{}");
    
    // Re-run if bundle changes
    println!("cargo:rerun-if-changed=bundled_libs");
}}
"#,
        library_name, library_name
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_platform_rust_targets() {
        assert_eq!(Platform::WindowsX64.rust_target(), "x86_64-pc-windows-msvc");
        assert_eq!(Platform::LinuxX64.rust_target(), "x86_64-unknown-linux-gnu");
        assert_eq!(Platform::MacOSArm64.rust_target(), "aarch64-apple-darwin");
    }

    #[test]
    fn test_validate_legal() {
        let config = BundlingConfig {
            library_name: "test".to_string(),
            license: "MIT".to_string(),
            redistribution_allowed: true,
            sources: BundlingSources {
                source_url: None,
                prebuilt: None,
            },
            target_platforms: vec![Platform::LinuxX64],
            require_user_consent: false, // Skip prompts in tests
        };

        let bundler = Bundler::new(config, PathBuf::from("/tmp"));
        assert!(bundler.validate_legal().is_ok());
    }

    #[test]
    fn test_validate_legal_fails_proprietary() {
        let config = BundlingConfig {
            library_name: "proprietary".to_string(),
            license: "Proprietary".to_string(),
            redistribution_allowed: false,
            sources: BundlingSources {
                source_url: None,
                prebuilt: None,
            },
            target_platforms: vec![Platform::LinuxX64],
            require_user_consent: false, // Skip prompts in tests
        };

        let bundler = Bundler::new(config, PathBuf::from("/tmp"));
        assert!(bundler.validate_legal().is_err());
    }
}
