//! Rollback and state management for safe installations
//!
//! This module provides rollback capability to restore previous state
//! if installation fails.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use tracing::{debug, info, warn};

/// Backup entry for a file or directory
#[derive(Debug, Clone)]
pub struct BackupEntry {
    /// Original path
    pub original_path: PathBuf,

    /// Backup path
    pub backup_path: PathBuf,

    /// Whether this is a directory
    pub is_directory: bool,
}

/// State snapshot for rollback
pub struct StateSnapshot {
    /// Backed up files/directories
    backups: Vec<BackupEntry>,

    /// Directory for storing backups
    backup_dir: PathBuf,

    /// Whether snapshot is committed (don't rollback)
    committed: bool,
}

impl StateSnapshot {
    /// Create a new state snapshot
    pub fn new() -> Result<Self> {
        // Use timestamp to make backup directory unique even for parallel tests
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_micros();
        let backup_dir = std::env::temp_dir().join(format!(
            "bindings-generat-backup-{}-{}",
            std::process::id(),
            timestamp
        ));
        std::fs::create_dir_all(&backup_dir).context("Failed to create backup directory")?;

        Ok(Self {
            backups: Vec::new(),
            backup_dir,
            committed: false,
        })
    }

    /// Backup a file before modifying it
    pub fn backup_file(&mut self, path: &Path) -> Result<()> {
        if !path.exists() {
            debug!("Skipping backup of non-existent file: {}", path.display());
            return Ok(());
        }

        // Ensure backup directory exists
        if !self.backup_dir.exists() {
            std::fs::create_dir_all(&self.backup_dir).with_context(|| {
                format!(
                    "Failed to create backup directory: {}",
                    self.backup_dir.display()
                )
            })?;
        }

        let backup_name = format!(
            "{}_{}",
            path.file_name().unwrap_or_default().to_string_lossy(),
            self.backups.len()
        );
        let backup_path = self.backup_dir.join(backup_name);

        debug!(
            "Backing up: {} -> {}",
            path.display(),
            backup_path.display()
        );

        if path.is_dir() {
            self.copy_dir_recursive(path, &backup_path)?;

            self.backups.push(BackupEntry {
                original_path: path.to_path_buf(),
                backup_path,
                is_directory: true,
            });
        } else {
            std::fs::copy(path, &backup_path).with_context(|| {
                format!(
                    "Failed to backup file: {} to {}",
                    path.display(),
                    backup_path.display()
                )
            })?;

            self.backups.push(BackupEntry {
                original_path: path.to_path_buf(),
                backup_path,
                is_directory: false,
            });
        }

        Ok(())
    }

    /// Backup a directory before modifying it
    pub fn backup_directory(&mut self, path: &Path) -> Result<()> {
        self.backup_file(path)
    }

    /// Commit the changes (prevents automatic rollback)
    pub fn commit(mut self) {
        debug!("Committing state snapshot - rollback disabled");
        self.committed = true;
    }

    /// Manually trigger rollback
    pub fn rollback(mut self) -> Result<()> {
        self.do_rollback()
    }

    /// Perform the actual rollback
    fn do_rollback(&mut self) -> Result<()> {
        if self.committed {
            debug!("Snapshot already committed, skipping rollback");
            return Ok(());
        }

        if self.backups.is_empty() {
            debug!("No backups to rollback");
            return Ok(());
        }

        info!("Rolling back {} file(s)...", self.backups.len());

        let mut errors = Vec::new();

        // Restore in reverse order
        for entry in self.backups.iter().rev() {
            debug!(
                "Restoring: {} <- {}",
                entry.original_path.display(),
                entry.backup_path.display()
            );

            // Remove current file/dir if it exists
            if entry.original_path.exists() {
                let result = if entry.is_directory {
                    std::fs::remove_dir_all(&entry.original_path)
                } else {
                    std::fs::remove_file(&entry.original_path)
                };

                if let Err(e) = result {
                    errors.push(format!(
                        "Failed to remove {}: {}",
                        entry.original_path.display(),
                        e
                    ));
                    continue;
                }
            }

            // Restore from backup
            let result = if entry.is_directory {
                self.copy_dir_recursive(&entry.backup_path, &entry.original_path)
            } else {
                // Ensure parent directory exists
                if let Some(parent) = entry.original_path.parent() {
                    std::fs::create_dir_all(parent).with_context(|| {
                        format!(
                            "Failed to create parent dir for restore: {}",
                            parent.display()
                        )
                    })?;
                }

                std::fs::copy(&entry.backup_path, &entry.original_path)
                    .map(|_| ())
                    .with_context(|| {
                        format!(
                            "Failed to copy {} to {}",
                            entry.backup_path.display(),
                            entry.original_path.display()
                        )
                    })
            };

            if let Err(e) = result {
                errors.push(format!(
                    "Failed to restore {}: {}",
                    entry.original_path.display(),
                    e
                ));
            }
        }

        if !errors.is_empty() {
            warn!("Rollback completed with {} error(s):", errors.len());
            for error in &errors {
                warn!("  - {}", error);
            }
            anyhow::bail!("Rollback partially failed: {}", errors.join("; "));
        }

        info!("✓ Rollback completed successfully");
        Ok(())
    }

    /// Copy directory recursively
    fn copy_dir_recursive(&self, src: &Path, dst: &Path) -> Result<()> {
        std::fs::create_dir_all(dst)?;

        for entry in std::fs::read_dir(src)? {
            let entry = entry?;
            let src_path = entry.path();
            let dst_path = dst.join(entry.file_name());

            if src_path.is_dir() {
                self.copy_dir_recursive(&src_path, &dst_path)?;
            } else {
                std::fs::copy(&src_path, &dst_path)?;
            }
        }

        Ok(())
    }

    /// Clean up backup directory
    fn cleanup(&mut self) -> Result<()> {
        if self.backup_dir.exists() {
            debug!(
                "Cleaning up backup directory: {}",
                self.backup_dir.display()
            );
            std::fs::remove_dir_all(&self.backup_dir)
                .context("Failed to remove backup directory")?;
        }
        Ok(())
    }
}

impl Drop for StateSnapshot {
    fn drop(&mut self) {
        if !self.committed {
            // Automatic rollback on drop if not committed
            if !self.backups.is_empty() {
                warn!("StateSnapshot dropped without commit - performing automatic rollback");
                if let Err(e) = self.do_rollback() {
                    warn!("Automatic rollback failed: {}", e);
                }
            }
        }

        // Always cleanup backup directory
        if let Err(e) = self.cleanup() {
            warn!("Failed to cleanup backup directory: {}", e);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_state_snapshot_creation() {
        let snapshot = StateSnapshot::new().unwrap();
        assert!(snapshot.backup_dir.exists());
        assert_eq!(snapshot.backups.len(), 0);
        assert!(!snapshot.committed);
    }

    #[test]
    fn test_backup_and_rollback() -> Result<()> {
        let temp_dir = std::env::temp_dir();
        let test_file = temp_dir.join(format!("test_rollback_{}.txt", std::process::id()));

        // Create test file with original content
        {
            let mut file = std::fs::File::create(&test_file)?;
            file.write_all(b"original content")?;
        }

        let mut snapshot = StateSnapshot::new()?;

        // Backup the file
        snapshot.backup_file(&test_file)?;

        // Modify the file
        {
            let mut file = std::fs::File::create(&test_file)?;
            file.write_all(b"modified content")?;
        }

        // Verify modification
        let modified_content = std::fs::read_to_string(&test_file)?;
        assert_eq!(modified_content, "modified content");

        // Rollback
        snapshot.rollback()?;

        // Verify rollback
        let restored_content = std::fs::read_to_string(&test_file)?;
        assert_eq!(restored_content, "original content");

        // Cleanup
        std::fs::remove_file(&test_file)?;

        Ok(())
    }

    #[test]
    fn test_commit_prevents_rollback() -> Result<()> {
        let temp_dir = std::env::temp_dir();
        let test_file = temp_dir.join(format!("test_commit_{}.txt", std::process::id()));

        // Create test file
        {
            let mut file = std::fs::File::create(&test_file)?;
            file.write_all(b"original")?;
        }

        let mut snapshot = StateSnapshot::new()?;
        snapshot.backup_file(&test_file)?;

        // Modify
        {
            let mut file = std::fs::File::create(&test_file)?;
            file.write_all(b"modified")?;
        }

        // Commit (prevents rollback)
        snapshot.commit();

        // File should still be modified
        let content = std::fs::read_to_string(&test_file)?;
        assert_eq!(content, "modified");

        // Cleanup
        std::fs::remove_file(&test_file)?;

        Ok(())
    }
}
