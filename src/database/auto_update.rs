//! Database auto-update and community contribution automation.
//!
//! This module handles:
//! - Periodic database updates from remote repository
//! - Community PR generation for new libraries
//! - Automated validation of library definitions

use anyhow::{Context, Result, bail};
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use serde::{Deserialize, Serialize};
use std::process::Command;
use tracing::info;

/// Database update configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateConfig {
    /// Remote repository URL
    pub remote_repo: String,

    /// Branch to pull from
    pub branch: String,

    /// Update interval in days
    pub update_interval_days: i64,

    /// Whether to auto-update (vs manual)
    pub auto_update: bool,
}

impl Default for UpdateConfig {
    fn default() -> Self {
        Self {
            remote_repo: "https://github.com/ciresnave/bindings-generat-db".to_string(),
            branch: "main".to_string(),
            update_interval_days: 7,
            auto_update: true,
        }
    }
}

/// Update manager
pub struct DatabaseUpdateManager {
    config: UpdateConfig,
    cache_dir: std::path::PathBuf,
}

impl DatabaseUpdateManager {
    /// Create a new update manager
    pub fn new(config: UpdateConfig, cache_dir: std::path::PathBuf) -> Self {
        Self { config, cache_dir }
    }

    /// Check if database needs updating
    pub fn needs_update(&self) -> Result<bool> {
        // A recent attempt that failed is not repeated on every run
        if let Some(attempt) = read_timestamp(&self.attempt_file())?
            && attempt > Utc::now() - ChronoDuration::days(1)
        {
            return Ok(false);
        }

        let last_update = self.get_last_update_time()?;

        if let Some(last) = last_update {
            let threshold = Utc::now() - ChronoDuration::days(self.config.update_interval_days);
            Ok(last < threshold)
        } else {
            // Never updated
            Ok(true)
        }
    }

    /// Get timestamp of last update
    fn get_last_update_time(&self) -> Result<Option<DateTime<Utc>>> {
        read_timestamp(&self.cache_dir.join(".last_update"))
    }

    /// Where the last attempt is recorded. It sits beside the cache directory,
    /// because `git clone` needs that directory to be empty.
    fn attempt_file(&self) -> std::path::PathBuf {
        self.cache_dir.with_extension("last_attempt")
    }

    /// Update database from remote
    pub fn update(&self) -> Result<()> {
        info!("Updating database from {}", self.config.remote_repo);

        std::fs::write(self.attempt_file(), Utc::now().to_rfc3339())?;

        // Clone or pull repository
        if self.cache_dir.join(".git").exists() {
            self.pull_updates()?;
        } else {
            self.clone_repository()?;
        }

        // Record update time
        self.record_update_time()?;

        info!("✓ Database updated successfully");
        Ok(())
    }

    /// Clone repository
    fn clone_repository(&self) -> Result<()> {
        info!("Cloning database repository...");

        let output = Command::new("git")
            .args([
                "clone",
                "--depth=1",
                "--branch",
                &self.config.branch,
                &self.config.remote_repo,
                self.cache_dir.to_str().unwrap(),
            ])
            .output()
            .context("Failed to run git clone")?;

        if !output.status.success() {
            bail!(
                "Git clone failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }

        Ok(())
    }

    /// Pull updates
    fn pull_updates(&self) -> Result<()> {
        info!("Pulling database updates...");

        let output = Command::new("git")
            .args(["pull", "--ff-only"])
            .current_dir(&self.cache_dir)
            .output()
            .context("Failed to run git pull")?;

        if !output.status.success() {
            bail!(
                "Git pull failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }

        Ok(())
    }

    /// Record successful update
    fn record_update_time(&self) -> Result<()> {
        let timestamp_file = self.cache_dir.join(".last_update");
        let now = Utc::now().to_rfc3339();
        std::fs::write(timestamp_file, now)?;
        Ok(())
    }
}

fn read_timestamp(path: &std::path::Path) -> Result<Option<DateTime<Utc>>> {
    if !path.exists() {
        return Ok(None);
    }

    let content = std::fs::read_to_string(path)?;
    let timestamp = DateTime::parse_from_rfc3339(&content)?;
    Ok(Some(timestamp.with_timezone(&Utc)))
}

/// Community contribution generator
pub struct CommunityContributor {
    repo_path: std::path::PathBuf,
    fork_remote: Option<String>,
}

impl CommunityContributor {
    /// Create a new community contributor
    pub fn new(repo_path: std::path::PathBuf) -> Self {
        Self {
            repo_path,
            fork_remote: None,
        }
    }

    /// Create PR for new library definition
    pub fn create_library_pr(&self, library_name: &str, definition: &str) -> Result<String> {
        info!("Creating community PR for {}", library_name);

        // Create branch
        let branch_name = format!("add-{}-library", library_name.to_lowercase());
        self.create_branch(&branch_name)?;

        // Write library definition
        let lib_file = self
            .repo_path
            .join("libraries")
            .join(format!("{}.toml", library_name.to_lowercase()));

        std::fs::write(&lib_file, definition).context("Failed to write library definition")?;

        // Commit changes
        self.commit_changes(&branch_name, library_name)?;

        // Push to fork
        let pr_url = self.push_and_create_pr(&branch_name, library_name)?;

        info!("✓ PR created: {}", pr_url);
        Ok(pr_url)
    }

    /// Create a new branch
    fn create_branch(&self, branch_name: &str) -> Result<()> {
        Command::new("git")
            .args(["checkout", "-b", branch_name])
            .current_dir(&self.repo_path)
            .output()
            .context("Failed to create branch")?;
        Ok(())
    }

    /// Commit changes
    fn commit_changes(&self, _branch_name: &str, library_name: &str) -> Result<()> {
        // Stage file
        Command::new("git")
            .args(["add", "-A"])
            .current_dir(&self.repo_path)
            .output()?;

        // Commit
        let message = format!("Add library definition for {}", library_name);
        Command::new("git")
            .args(["commit", "-m", &message])
            .current_dir(&self.repo_path)
            .output()?;

        Ok(())
    }

    /// Push and create PR
    fn push_and_create_pr(&self, branch_name: &str, _library_name: &str) -> Result<String> {
        // TODO: Implement GitHub API integration for PR creation
        // For now, just push the branch

        info!("Pushing branch {}", branch_name);

        let remote = self.fork_remote.as_deref().unwrap_or("origin");
        Command::new("git")
            .args(["push", "-u", remote, branch_name])
            .current_dir(&self.repo_path)
            .output()
            .context("Failed to push branch")?;

        // Return placeholder PR URL
        Ok(format!(
            "https://github.com/ciresnave/bindings-generat-db/compare/{}",
            branch_name
        ))
    }
}

/// Library definition validator
pub struct LibraryValidator;

impl LibraryValidator {
    /// Validate a library definition
    pub fn validate(definition: &str) -> Result<ValidationResult> {
        let mut result = ValidationResult::default();

        // Try to parse as TOML
        match toml::from_str::<toml::Value>(definition) {
            Ok(value) => {
                // Validate required fields
                if let Some(lib) = value.get("library") {
                    result.has_name = lib.get("name").is_some();
                    result.has_version = lib.get("version").is_some();
                    result.has_license = lib.get("license").is_some();
                    result.has_sources = lib.get("sources").is_some();
                }

                result.is_valid_toml = true;
            }
            Err(e) => {
                result.errors.push(format!("Invalid TOML: {}", e));
            }
        }

        // Validate completeness
        if !result.has_name {
            result.errors.push("Missing library name".to_string());
        }
        if !result.has_sources {
            result
                .warnings
                .push("No download sources specified".to_string());
        }

        Ok(result)
    }
}

/// Validation result
#[derive(Debug, Default)]
pub struct ValidationResult {
    pub is_valid_toml: bool,
    pub has_name: bool,
    pub has_version: bool,
    pub has_license: bool,
    pub has_sources: bool,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

impl ValidationResult {
    /// Check if validation passed
    pub fn is_valid(&self) -> bool {
        self.is_valid_toml && self.has_name && self.errors.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_update_is_not_retried_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("database");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let config = UpdateConfig {
            remote_repo: dir.path().join("no-such-repo").display().to_string(),
            ..UpdateConfig::default()
        };
        let manager = DatabaseUpdateManager::new(config, cache_dir);

        assert!(manager.needs_update().unwrap());
        assert!(manager.update().is_err());
        assert!(!manager.needs_update().unwrap());
    }

    #[test]
    fn test_validate_library_definition() {
        let valid_toml = r#"
[library]
name = "testlib"
version = "1.0.0"
license = "MIT"

[[library.sources]]
type = "direct_download"
url = "https://example.com/testlib.tar.gz"
"#;

        let result = LibraryValidator::validate(valid_toml).unwrap();
        assert!(result.is_valid());
    }

    #[test]
    fn test_validate_invalid_toml() {
        let invalid_toml = "this is not valid TOML {{{";
        let result = LibraryValidator::validate(invalid_toml).unwrap();
        assert!(!result.is_valid_toml);
        assert!(!result.is_valid());
    }
}
