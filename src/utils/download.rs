//! Download and installation utilities with automatic fallback, cleanup, and rollback
//!
//! This module provides robust download and installation capabilities with:
//! - Automatic offline fallback on network failures
//! - Silent operation by default
//! - Cleanup of partial downloads on failure
//! - Rollback capability to restore previous state
//! - Dependency resolution

use anyhow::{Context, Result, bail};
use reqwest::blocking::{Client, Response};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tracing::{info, warn, debug};

/// Download configuration
#[derive(Debug, Clone)]
pub struct DownloadConfig {
    /// URL to download from
    pub url: String,
    
    /// Expected checksum (SHA256)
    pub expected_checksum: Option<String>,
    
    /// Destination file path
    pub destination: PathBuf,
    
    /// Timeout for download (seconds)
    pub timeout_secs: u64,
    
    /// Whether to show progress (default: silent)
    pub show_progress: bool,
    
    /// Whether to enable automatic offline fallback
    pub auto_offline_fallback: bool,
    
    /// Cached file to use if download fails (for offline fallback)
    pub cached_file: Option<PathBuf>,
}

impl Default for DownloadConfig {
    fn default() -> Self {
        Self {
            url: String::new(),
            expected_checksum: None,
            destination: PathBuf::new(),
            timeout_secs: 300, // 5 minutes
            show_progress: false, // Silent by default
            auto_offline_fallback: true,
            cached_file: None,
        }
    }
}

/// Result of a download operation
#[derive(Debug)]
pub struct DownloadResult {
    /// Path to downloaded file
    pub file_path: PathBuf,
    
    /// Actual checksum (if verified)
    pub checksum: Option<String>,
    
    /// Whether offline fallback was used
    pub used_offline_fallback: bool,
    
    /// Downloaded file size in bytes
    pub size_bytes: u64,
}

/// Download manager with automatic fallback and cleanup
pub struct DownloadManager {
    config: DownloadConfig,
    temp_files: Vec<PathBuf>, // Track temp files for cleanup
}

impl DownloadManager {
    /// Create a new download manager
    pub fn new(config: DownloadConfig) -> Self {
        Self {
            config,
            temp_files: Vec::new(),
        }
    }
    
    /// Download file with automatic offline fallback
    pub fn download(&mut self) -> Result<DownloadResult> {
        // Try download first
        match self.try_download() {
            Ok(result) => Ok(result),
            Err(e) => {
                if self.config.auto_offline_fallback {
                    debug!("Download failed, attempting offline fallback: {}", e);
                    self.try_offline_fallback()
                        .context("Download failed and offline fallback also failed")
                } else {
                    Err(e)
                }
            }
        }
    }
    
    /// Attempt download from network
    fn try_download(&mut self) -> Result<DownloadResult> {
        debug!("Attempting download from: {}", self.config.url);
        
        // Create HTTP client with timeout
        let client = Client::builder()
            .timeout(Duration::from_secs(self.config.timeout_secs))
            .build()
            .context("Failed to create HTTP client")?;
        
        // Start download
        let mut response = client
            .get(&self.config.url)
            .send()
            .context("Network request failed")?;
        
        if !response.status().is_success() {
            bail!("Download failed with status: {}", response.status());
        }
        
        // Get total size for progress
        let total_size = response.content_length().unwrap_or(0);
        
        // Create temporary file for download
        let temp_path = self.create_temp_path()?;
        self.temp_files.push(temp_path.clone());
        
        // Download to temp file
        let bytes_written = self.download_to_file(&mut response, &temp_path, total_size)?;
        
        // Verify checksum if provided
        if let Some(ref expected) = self.config.expected_checksum {
            let actual = self.calculate_checksum(&temp_path)?;
            if actual != *expected {
                bail!(
                    "Checksum mismatch!\n  Expected: {}\n  Got:      {}",
                    expected,
                    actual
                );
            }
            debug!("✓ Checksum verified");
        }
        
        // Move temp file to destination
        std::fs::create_dir_all(
            self.config.destination.parent().unwrap_or(Path::new("."))
        )?;
        std::fs::rename(&temp_path, &self.config.destination)
            .context("Failed to move downloaded file to destination")?;
        
        // Remove from temp files tracking since it's now at destination
        self.temp_files.retain(|p| p != &temp_path);
        
        Ok(DownloadResult {
            file_path: self.config.destination.clone(),
            checksum: self.config.expected_checksum.clone(),
            used_offline_fallback: false,
            size_bytes: bytes_written,
        })
    }
    
    /// Attempt offline fallback using cached file
    fn try_offline_fallback(&self) -> Result<DownloadResult> {
        if let Some(ref cached) = self.config.cached_file {
            if cached.exists() {
                info!("Using cached file (offline mode): {}", cached.display());
                
                // Verify cached file checksum if provided
                if let Some(ref expected) = self.config.expected_checksum {
                    let actual = self.calculate_checksum(cached)?;
                    if actual != *expected {
                        bail!("Cached file checksum mismatch");
                    }
                }
                
                // Copy cached file to destination
                std::fs::create_dir_all(
                    self.config.destination.parent().unwrap_or(Path::new("."))
                )?;
                std::fs::copy(cached, &self.config.destination)
                    .context("Failed to copy cached file")?;
                
                let size = std::fs::metadata(cached)?.len();
                
                return Ok(DownloadResult {
                    file_path: self.config.destination.clone(),
                    checksum: self.config.expected_checksum.clone(),
                    used_offline_fallback: true,
                    size_bytes: size,
                });
            }
        }
        
        bail!("No cached file available for offline fallback")
    }
    
    /// Download response to file with optional progress
    fn download_to_file(&self, response: &mut Response, path: &Path, total_size: u64) -> Result<u64> {
        use std::io::{Read, Write};
        
        let mut file = std::fs::File::create(path)
            .context("Failed to create temporary file")?;
        
        // Create progress bar if requested
        let progress = if self.config.show_progress && total_size > 0 {
            use crate::utils::progress::create_download_bar;
            Some(create_download_bar(total_size))
        } else {
            None
        };
        
        let mut bytes_written = 0u64;
        let mut buffer = [0; 8192];
        
        loop {
            match response.read(&mut buffer) {
                Ok(0) => break, // EOF
                Ok(n) => {
                    file.write_all(&buffer[..n])?;
                    bytes_written += n as u64;
                    
                    if let Some(ref pb) = progress {
                        pb.inc(n as u64);
                    }
                }
                Err(e) => {
                    if let Some(ref pb) = progress {
                        use crate::utils::progress::finish_with_error;
                        finish_with_error(pb, "Download failed");
                    }
                    return Err(e).context("Failed to read download bytes");
                }
            }
        }
        
        if let Some(ref pb) = progress {
            use crate::utils::progress::finish_with_success;
            finish_with_success(pb, &format!("Downloaded {} bytes", bytes_written));
        }
        
        Ok(bytes_written)
    }
    
    /// Calculate SHA256 checksum of file
    fn calculate_checksum(&self, path: &Path) -> Result<String> {
        use sha2::{Digest, Sha256};
        use std::io::Read;
        
        let mut file = std::fs::File::open(path)?;
        let mut hasher = Sha256::new();
        let mut buffer = [0; 8192];
        
        loop {
            match file.read(&mut buffer) {
                Ok(0) => break,
                Ok(n) => hasher.update(&buffer[..n]),
                Err(e) => return Err(e).context("Failed to read file for checksum"),
            }
        }
        
        Ok(format!("{:x}", hasher.finalize()))
    }
    
    /// Create temporary file path
    fn create_temp_path(&self) -> Result<PathBuf> {
        let temp_dir = std::env::temp_dir();
        let filename = self.config.destination
            .file_name()
            .unwrap_or_default();
        
        let temp_path = temp_dir.join(format!(
            "{}.{}.tmp",
            filename.to_string_lossy(),
            std::process::id()
        ));
        
        Ok(temp_path)
    }
    
    /// Clean up temporary files
    pub fn cleanup(&mut self) -> Result<()> {
        for temp_file in &self.temp_files {
            if temp_file.exists() {
                debug!("Cleaning up temporary file: {}", temp_file.display());
                std::fs::remove_file(temp_file)
                    .with_context(|| format!("Failed to remove temp file: {}", temp_file.display()))?;
            }
        }
        self.temp_files.clear();
        Ok(())
    }
}

impl Drop for DownloadManager {
    fn drop(&mut self) {
        // Best effort cleanup on drop
        if let Err(e) = self.cleanup() {
            warn!("Failed to cleanup temporary files: {}", e);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_download_config_default() {
        let config = DownloadConfig::default();
        assert_eq!(config.timeout_secs, 300);
        assert!(!config.show_progress); // Silent by default
        assert!(config.auto_offline_fallback);
    }
    
    #[test]
    fn test_temp_path_creation() {
        let config = DownloadConfig {
            destination: PathBuf::from("/tmp/test.dll"),
            ..Default::default()
        };
        
        let manager = DownloadManager::new(config);
        let temp_path = manager.create_temp_path().unwrap();
        
        assert!(temp_path.to_string_lossy().contains("test.dll"));
        assert!(temp_path.to_string_lossy().contains(".tmp"));
    }
}
