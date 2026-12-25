//! Publishing workflow integration tests

use bindings_generat::publishing::{PublishConfig, PublishStatus, Publisher};
use tempfile::TempDir;

#[test]
fn test_publish_config_default() {
    let config = PublishConfig::default();
    assert!(!config.dry_run);
    assert!(config.publish_to_crates_io);
    assert!(config.create_github_repo);
}

#[test]
fn test_publisher_prerequisites_no_crate() {
    let temp_dir = TempDir::new().unwrap();
    let config = PublishConfig {
        crate_dir: temp_dir.path().to_path_buf(),
        // The default checks crates.io login first, which would return NotLoggedIn on any machine that is
        // not logged in and never reach the missing-Cargo.toml case this test is about.
        publish_to_crates_io: false,
        ..Default::default()
    };

    let publisher = Publisher::new(config);
    let result = publisher.check_prerequisites();

    // Should fail because no Cargo.toml exists
    assert!(result.is_err() || matches!(result.unwrap(), PublishStatus::MissingMetadata(_)));
}

#[test]
fn test_publisher_with_minimal_crate() {
    let temp_dir = TempDir::new().unwrap();
    let cargo_toml = temp_dir.path().join("Cargo.toml");

    // Create minimal Cargo.toml
    std::fs::write(
        &cargo_toml,
        r#"
[package]
name = "test-crate"
version = "0.1.0"
edition = "2021"
authors = ["Test Author <test@example.com>"]
license = "MIT"
description = "Test crate"
repository = "https://github.com/test/test-crate"
"#,
    )
    .unwrap();

    let config = PublishConfig {
        crate_dir: temp_dir.path().to_path_buf(),
        dry_run: true,
        ..Default::default()
    };

    let publisher = Publisher::new(config);
    let status = publisher.check_prerequisites().unwrap();

    // In dry run mode with complete metadata, should be ready or have minor issues
    assert!(matches!(
        status,
        PublishStatus::Ready | PublishStatus::GitNotAvailable | PublishStatus::NotLoggedIn
    ));
}

#[cfg(test)]
mod integration_tests {
    use super::*;
    use std::fs;

    /// Test that publishing wizard can be invoked (dry run)
    #[test]
    #[ignore] // Only run when explicitly requested
    fn test_publishing_wizard_dry_run() {
        let temp_dir = TempDir::new().unwrap();
        let crate_dir = temp_dir.path();

        // Create a complete test crate
        create_test_crate(crate_dir);

        // Test dry run (doesn't require user input with proper mocking)
        let config = PublishConfig {
            crate_dir: crate_dir.to_path_buf(),
            dry_run: true,
            publish_to_crates_io: false,
            create_github_repo: false,
            add_ci_workflows: false,
            license: "MIT".to_string(),
            ..Default::default()
        };

        let publisher = Publisher::new(config);
        let result = publisher.publish();

        // Dry run should succeed without actually publishing
        assert!(result.is_ok());
    }

    fn create_test_crate(dir: &std::path::Path) {
        // Cargo.toml
        fs::write(
            dir.join("Cargo.toml"),
            r#"
[package]
name = "test-publish-crate"
version = "0.1.0"
edition = "2021"
authors = ["Test <test@example.com>"]
license = "MIT"
description = "Test crate for publishing"
repository = "https://github.com/test/test-crate"

[dependencies]
"#,
        )
        .unwrap();

        // src/lib.rs
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(
            dir.join("src/lib.rs"),
            r#"
//! Test library

pub fn test_function() -> i32 {
    42
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_works() {
        assert_eq!(test_function(), 42);
    }
}
"#,
        )
        .unwrap();

        // README.md
        fs::write(
            dir.join("README.md"),
            "# Test Crate\n\nThis is a test crate.\n",
        )
        .unwrap();

        // LICENSE
        fs::write(
            dir.join("LICENSE"),
            "MIT License\n\nCopyright (c) 2025 Test\n",
        )
        .unwrap();
    }
}
