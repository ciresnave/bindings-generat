// src/dashboard/configuration_persistence.rs
// Configuration persistence layer for saving and loading dashboard configurations
//
// This module handles serialization of library configs, prompt histories, and
// proven configurations to disk for reuse across sessions.

use crate::dashboard::{LibraryConfig, PhasePrompt};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::collections::HashMap;
use tracing::{info, warn};
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};

/// Configuration file format (TOML)
const CONFIG_FILE_EXTENSION: &str = "toml";

/// Directory for storing configurations
const CONFIG_DIR_NAME: &str = ".bindings-generat";

/// Versioned configuration for a library
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LibraryConfigFile {
    pub version: String,
    pub library_name: String,
    pub library_version: String,
    pub library_path: String,
    pub output_path: String,
    pub created_at: String,
    pub last_used: String,
    pub success_count: u32,
    pub generation_count: u32,
    pub notes: String,
    #[serde(default)]
    pub prompts: HashMap<String, PhasePrompt>,
    #[serde(default)]
    pub effectiveness_scores: HashMap<String, f32>,
}

impl LibraryConfigFile {
    /// Create from LibraryConfig
    pub fn from_config(config: &LibraryConfig) -> Self {
        Self {
            version: "1.0".to_string(),
            library_name: config.library_name.clone(),
            library_version: config.library_version.clone(),
            library_path: config.library_path.clone(),
            output_path: config.output_path.clone(),
            created_at: config.created.to_rfc3339(),
            last_used: config.last_used.to_rfc3339(),
            success_count: config.success_count,
            generation_count: config.generation_count,
            notes: config.notes.clone(),
            prompts: config.prompts.clone(),
            effectiveness_scores: HashMap::new(),
        }
    }

    /// Convert to LibraryConfig
    pub fn to_config(&self) -> Result<LibraryConfig> {
        let created = DateTime::parse_from_rfc3339(&self.created_at)
            .context("Failed to parse created_at")?
            .with_timezone(&Utc);
        let last_used = DateTime::parse_from_rfc3339(&self.last_used)
            .context("Failed to parse last_used")?
            .with_timezone(&Utc);

        Ok(LibraryConfig {
            library_name: self.library_name.clone(),
            library_version: self.library_version.clone(),
            library_path: self.library_path.clone(),
            output_path: self.output_path.clone(),
            prompts: self.prompts.clone(),
            approved: true,
            created,
            last_used,
            success_count: self.success_count,
            generation_count: self.generation_count,
            notes: self.notes.clone(),
        })
    }
}

/// Prompt history entry
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptHistoryEntry {
    pub phase: String,
    pub original_prompt: String,
    pub refined_prompt: Option<String>,
    pub effectiveness_score: f32,
    pub user_feedback: Option<String>,
    pub created_at: String,
}

/// Wrapper for prompt history TOML serialization
#[derive(Debug, Clone, Serialize, Deserialize)]
struct PromptHistoryFile {
    entries: Vec<PromptHistoryEntry>,
}

/// Configuration manager for persistence
pub struct ConfigurationManager {
    config_dir: PathBuf,
}

impl ConfigurationManager {
    /// Create a new configuration manager with default directory
    pub fn new() -> Result<Self> {
        let config_dir = Self::get_default_config_dir()?;
        Ok(Self { config_dir })
    }

    /// Create with custom directory
    pub fn with_dir(config_dir: PathBuf) -> Self {
        Self { config_dir }
    }

    /// Get default configuration directory
    fn get_default_config_dir() -> Result<PathBuf> {
        let home = dirs::home_dir().context("Could not determine home directory")?;
        Ok(home.join(CONFIG_DIR_NAME))
    }

    /// Ensure configuration directory exists
    pub fn ensure_config_dir(&self) -> Result<()> {
        if !self.config_dir.exists() {
            fs::create_dir_all(&self.config_dir)
                .context("Failed to create config directory")?;
            info!("Created config directory: {}", self.config_dir.display());
        }
        Ok(())
    }

    /// Save a library configuration
    pub fn save_config(&self, config: &LibraryConfig) -> Result<PathBuf> {
        self.ensure_config_dir()?;

        let file_config = LibraryConfigFile::from_config(config);
        let filename = format!("{}-{}.{}", config.library_name, config.library_version, CONFIG_FILE_EXTENSION);
        let filepath = self.config_dir.join(&filename);

        let toml_str = toml::to_string_pretty(&file_config)
            .context("Failed to serialize config")?;
        fs::write(&filepath, toml_str)
            .context("Failed to write config file")?;

        info!("Saved config to: {}", filepath.display());
        Ok(filepath)
    }

    /// Load a library configuration
    pub fn load_config(&self, library_name: &str, version: &str) -> Result<LibraryConfig> {
        let filename = format!("{}-{}.{}", library_name, version, CONFIG_FILE_EXTENSION);
        let filepath = self.config_dir.join(&filename);

        if !filepath.exists() {
            anyhow::bail!("Config file not found: {}", filepath.display());
        }

        let content = fs::read_to_string(&filepath)
            .context("Failed to read config file")?;
        let file_config: LibraryConfigFile = toml::from_str(&content)
            .context("Failed to parse config file")?;

        info!("Loaded config from: {}", filepath.display());
        file_config.to_config()
    }

    /// List all saved configurations
    pub fn list_configs(&self) -> Result<Vec<(String, String)>> {
        if !self.config_dir.exists() {
            return Ok(Vec::new());
        }

        let mut configs = Vec::new();

        for entry in fs::read_dir(&self.config_dir)
            .context("Failed to read config directory")?
        {
            let entry = entry.context("Failed to read directory entry")?;
            let path = entry.path();

            if path.is_file() && path.extension().map_or(false, |ext| ext == CONFIG_FILE_EXTENSION) {
                if let Ok(content) = fs::read_to_string(&path) {
                    if let Ok(file_config) = toml::from_str::<LibraryConfigFile>(&content) {
                        configs.push((file_config.library_name, file_config.library_version));
                    }
                }
            }
        }

        Ok(configs)
    }

    /// Delete a configuration
    pub fn delete_config(&self, library_name: &str, version: &str) -> Result<()> {
        let filename = format!("{}-{}.{}", library_name, version, CONFIG_FILE_EXTENSION);
        let filepath = self.config_dir.join(&filename);

        if filepath.exists() {
            fs::remove_file(&filepath)
                .context("Failed to delete config file")?;
            info!("Deleted config: {}", filepath.display());
        } else {
            warn!("Config file not found: {}", filepath.display());
        }

        Ok(())
    }

    /// Save prompt history
    pub fn save_prompt_history(
        &self,
        library_name: &str,
        entries: &[PromptHistoryEntry],
    ) -> Result<PathBuf> {
        self.ensure_config_dir()?;

        let filename = format!("{}-prompt-history.{}", library_name, CONFIG_FILE_EXTENSION);
        let filepath = self.config_dir.join(&filename);

        let history_file = PromptHistoryFile {
            entries: entries.to_vec(),
        };

        let toml_str = toml::to_string_pretty(&history_file)
            .context("Failed to serialize prompt history")?;
        fs::write(&filepath, toml_str)
            .context("Failed to write prompt history file")?;

        info!("Saved prompt history to: {}", filepath.display());
        Ok(filepath)
    }

    /// Load prompt history
    pub fn load_prompt_history(&self, library_name: &str) -> Result<Vec<PromptHistoryEntry>> {
        let filename = format!("{}-prompt-history.{}", library_name, CONFIG_FILE_EXTENSION);
        let filepath = self.config_dir.join(&filename);

        if !filepath.exists() {
            return Ok(Vec::new());
        }

        let content = fs::read_to_string(&filepath)
            .context("Failed to read prompt history file")?;
        let history_file: PromptHistoryFile = toml::from_str(&content)
            .context("Failed to parse prompt history file")?;

        info!("Loaded {} prompt history entries", history_file.entries.len());
        Ok(history_file.entries)
    }

    /// Get config directory path
    pub fn config_dir(&self) -> &Path {
        &self.config_dir
    }
}

impl Default for ConfigurationManager {
    fn default() -> Self {
        Self::new().unwrap_or_else(|_| {
            let temp_dir = std::env::temp_dir().join(CONFIG_DIR_NAME);
            Self::with_dir(temp_dir)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_config() -> LibraryConfig {
        LibraryConfig {
            library_name: "test-lib".to_string(),
            library_version: "1.0.0".to_string(),
            library_path: "/path/to/lib".to_string(),
            output_path: "/path/to/output".to_string(),
            prompts: HashMap::new(),
            approved: true,
            created: Utc::now(),
            last_used: Utc::now(),
            success_count: 5,
            generation_count: 10,
            notes: "Test library".to_string(),
        }
    }

    #[test]
    fn test_library_config_file_creation() {
        let config = create_test_config();
        let file = LibraryConfigFile::from_config(&config);

        assert_eq!(file.library_name, "test-lib");
        assert_eq!(file.version, "1.0");
        assert_eq!(file.success_count, 5);
    }

    #[test]
    fn test_library_config_file_roundtrip() {
        let config = create_test_config();
        let file = LibraryConfigFile::from_config(&config);
        let restored = file.to_config().unwrap();

        assert_eq!(restored.library_name, config.library_name);
        assert_eq!(restored.library_version, config.library_version);
        assert_eq!(restored.success_count, config.success_count);
    }

    #[test]
    fn test_configuration_manager_default() {
        let manager = ConfigurationManager::default();
        assert!(manager.config_dir.ends_with(CONFIG_DIR_NAME));
    }

    #[test]
    fn test_configuration_manager_custom_dir() {
        let temp_dir = std::env::temp_dir().join("test-configs");
        let manager = ConfigurationManager::with_dir(temp_dir.clone());
        assert_eq!(manager.config_dir(), temp_dir.as_path());
    }

    #[test]
    fn test_ensure_config_dir() {
        let temp_dir = std::env::temp_dir().join("test-config-create");
        if temp_dir.exists() {
            let _ = fs::remove_dir_all(&temp_dir);
        }

        let manager = ConfigurationManager::with_dir(temp_dir.clone());
        assert!(manager.ensure_config_dir().is_ok());
        assert!(temp_dir.exists());

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_save_and_load_config() {
        let temp_dir = std::env::temp_dir().join("test-save-load");
        if temp_dir.exists() {
            let _ = fs::remove_dir_all(&temp_dir);
        }

        let manager = ConfigurationManager::with_dir(temp_dir.clone());
        let config = create_test_config();

        let save_result = manager.save_config(&config);
        assert!(save_result.is_ok());

        let loaded = manager.load_config("test-lib", "1.0.0");
        assert!(loaded.is_ok());
        assert_eq!(loaded.unwrap().library_name, "test-lib");

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_list_configs() {
        let temp_dir = std::env::temp_dir().join("test-list");
        if temp_dir.exists() {
            let _ = fs::remove_dir_all(&temp_dir);
        }

        let manager = ConfigurationManager::with_dir(temp_dir.clone());
        let config1 = create_test_config();

        let mut config2 = create_test_config();
        config2.library_name = "lib2".to_string();

        let _ = manager.save_config(&config1);
        let _ = manager.save_config(&config2);

        let configs = manager.list_configs().unwrap();
        assert_eq!(configs.len(), 2);

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_delete_config() {
        let temp_dir = std::env::temp_dir().join("test-delete");
        if temp_dir.exists() {
            let _ = fs::remove_dir_all(&temp_dir);
        }

        let manager = ConfigurationManager::with_dir(temp_dir.clone());
        let config = create_test_config();

        let _ = manager.save_config(&config);
        assert!(manager.load_config("test-lib", "1.0.0").is_ok());

        assert!(manager.delete_config("test-lib", "1.0.0").is_ok());
        assert!(manager.load_config("test-lib", "1.0.0").is_err());

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_prompt_history_entry() {
        let entry = PromptHistoryEntry {
            phase: "Discovery".to_string(),
            original_prompt: "Find functions".to_string(),
            refined_prompt: Some("Discover all functions".to_string()),
            effectiveness_score: 0.85,
            user_feedback: Some("Good".to_string()),
            created_at: Utc::now().to_rfc3339(),
        };

        assert_eq!(entry.phase, "Discovery");
        assert!(entry.refined_prompt.is_some());
    }

    #[test]
    fn test_save_and_load_prompt_history() {
        let temp_dir = std::env::temp_dir().join("test-history");
        if temp_dir.exists() {
            let _ = fs::remove_dir_all(&temp_dir);
        }

        let manager = ConfigurationManager::with_dir(temp_dir.clone());
        
        let entries = vec![
            PromptHistoryEntry {
                phase: "Discovery".to_string(),
                original_prompt: "original".to_string(),
                refined_prompt: Some("refined".to_string()),
                effectiveness_score: 0.9,
                user_feedback: None,
                created_at: Utc::now().to_rfc3339(),
            }
        ];

        let _ = manager.save_prompt_history("test-lib", &entries);
        let loaded = manager.load_prompt_history("test-lib");

        assert!(loaded.is_ok());
        assert_eq!(loaded.unwrap().len(), 1);

        let _ = fs::remove_dir_all(&temp_dir);
    }
}
