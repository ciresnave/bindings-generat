//! Changelog analysis for version tracking and migration guides
//!
//! Parses changelog files in various formats (Keep a Changelog, Conventional Commits)
//! and extracts deprecation info, API changes, and breaking changes.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Structured changelog entry
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChangelogEntry {
    /// Version number
    pub version: String,
    /// Release date
    pub date: Option<String>,
    /// List of changes in this version
    pub changes: Vec<Change>,
}

/// A single change in a version
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Change {
    /// Type of change
    pub change_type: ChangeType,
    /// Description of the change
    pub description: String,
    /// APIs affected by this change
    pub affected_apis: Vec<String>,
}

/// Type of change
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChangeType {
    /// New feature or API added
    Added,
    /// Feature or API deprecated
    Deprecated,
    /// Feature or API removed
    Removed,
    /// Existing API changed
    Changed,
    /// Bug fix
    Fixed,
    /// Security fix
    Security,
}

/// Analysis results from changelog
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChangelogAnalysis {
    /// APIs that have been deprecated
    pub deprecations: HashMap<String, DeprecationInfo>,
    /// Version when each API was added
    pub availability: HashMap<String, String>,
    /// Breaking changes across versions
    pub breaking_changes: Vec<BreakingChange>,
}

/// Deprecation information for an API
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeprecationInfo {
    /// Version when deprecated
    pub deprecated_in: String,
    /// Version when removed (if known)
    pub removed_in: Option<String>,
    /// Reason for deprecation
    pub reason: String,
    /// Suggested alternative
    pub alternative: Option<String>,
}

/// Breaking change information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BreakingChange {
    /// Version where breaking change occurred
    pub version: String,
    /// APIs affected
    pub apis: Vec<String>,
    /// Description of the breaking change
    pub description: String,
}

/// Analyzes changelog entries to extract version information
pub fn analyze_changelog(entries: &[serde_json::Value]) -> ChangelogAnalysis {
    let mut analysis = ChangelogAnalysis::default();

    for entry in entries {
        if let Some(parsed) = parse_changelog_entry(entry) {
            process_changelog_entry(&parsed, &mut analysis);
        }
    }

    // Link deprecations to removals
    link_deprecations_to_removals(&mut analysis);

    analysis
}

/// Parse a single changelog entry from JSON
fn parse_changelog_entry(entry: &serde_json::Value) -> Option<ChangelogEntry> {
    // Try to parse as ChangelogEntry
    serde_json::from_value(entry.clone()).ok()
}

/// Process a parsed changelog entry
fn process_changelog_entry(entry: &ChangelogEntry, analysis: &mut ChangelogAnalysis) {
    for change in &entry.changes {
        match change.change_type {
            ChangeType::Added => {
                // Track when APIs were added
                for api in &change.affected_apis {
                    analysis
                        .availability
                        .entry(api.clone())
                        .or_insert_with(|| entry.version.clone());
                }
            }
            ChangeType::Deprecated => {
                // Track deprecations
                for api in &change.affected_apis {
                    analysis.deprecations.insert(
                        api.clone(),
                        DeprecationInfo {
                            deprecated_in: entry.version.clone(),
                            removed_in: None, // Will be filled later
                            reason: change.description.clone(),
                            alternative: extract_alternative(&change.description),
                        },
                    );
                }
            }
            ChangeType::Removed => {
                // Track removals and update deprecation info
                for api in &change.affected_apis {
                    if let Some(deprecation) = analysis.deprecations.get_mut(api) {
                        deprecation.removed_in = Some(entry.version.clone());
                    }
                }
            }
            ChangeType::Changed => {
                // Check if this is a breaking change
                if is_breaking_change(change) {
                    analysis.breaking_changes.push(BreakingChange {
                        version: entry.version.clone(),
                        apis: change.affected_apis.clone(),
                        description: change.description.clone(),
                    });
                }
            }
            ChangeType::Fixed | ChangeType::Security => {
                // Don't track fixes for code generation
            }
        }
    }
}

/// Extract alternative API from description
fn extract_alternative(description: &str) -> Option<String> {
    // Look for patterns like "Use X instead", "Replaced by X", "See X"
    let patterns = [
        r"[Uu]se `?([a-zA-Z0-9_]+)`? instead",
        r"[Rr]eplaced by `?([a-zA-Z0-9_]+)`?",
        r"[Ss]ee `?([a-zA-Z0-9_]+)`?",
        r"[Mm]igrate to `?([a-zA-Z0-9_]+)`?",
    ];

    for pattern_str in &patterns {
        if let Ok(pattern) = regex::Regex::new(pattern_str) {
            if let Some(captures) = pattern.captures(description) {
                if let Some(alt) = captures.get(1) {
                    return Some(alt.as_str().to_string());
                }
            }
        }
    }

    None
}

/// Check if a change is breaking
fn is_breaking_change(change: &Change) -> bool {
    // Keywords that indicate breaking changes
    let breaking_keywords = [
        "breaking",
        "incompatible",
        "removed",
        "changed signature",
        "changed behavior",
        "no longer",
        "must now",
    ];

    let desc_lower = change.description.to_lowercase();
    breaking_keywords
        .iter()
        .any(|keyword| desc_lower.contains(keyword))
}

/// Link deprecations to their eventual removals
fn link_deprecations_to_removals(analysis: &mut ChangelogAnalysis) {
    // Look for breaking changes that indicate removal
    for breaking in &analysis.breaking_changes {
        for api in &breaking.apis {
            if let Some(deprecation) = analysis.deprecations.get_mut(api) {
                if deprecation.removed_in.is_none() {
                    deprecation.removed_in = Some(breaking.version.clone());
                }
            }
        }
    }
}

/// Generate a migration guide from changelog analysis
pub fn generate_migration_guide(
    old_version: &str,
    new_version: &str,
    analysis: &ChangelogAnalysis,
) -> String {
    let mut guide = format!(
        "# Migration Guide: {} → {}\n\n",
        old_version, new_version
    );

    // Deprecations
    if !analysis.deprecations.is_empty() {
        guide.push_str("## Deprecated APIs\n\n");
        for (api, info) in &analysis.deprecations {
            guide.push_str(&format!("### `{}`\n", api));
            guide.push_str(&format!("- **Deprecated in**: {}\n", info.deprecated_in));
            if let Some(removed) = &info.removed_in {
                guide.push_str(&format!("- **Removed in**: {}\n", removed));
            }
            guide.push_str(&format!("- **Reason**: {}\n", info.reason));
            if let Some(alt) = &info.alternative {
                guide.push_str(&format!("- **Use instead**: `{}`\n", alt));
            }
            guide.push_str("\n");
        }
    }

    // Breaking changes
    if !analysis.breaking_changes.is_empty() {
        guide.push_str("## Breaking Changes\n\n");
        for breaking in &analysis.breaking_changes {
            guide.push_str(&format!("### Version {}\n", breaking.version));
            guide.push_str(&format!("{}\n\n", breaking.description));
            if !breaking.apis.is_empty() {
                guide.push_str(&format!(
                    "**Affected APIs**: {}\n\n",
                    breaking.apis.join(", ")
                ));
            }
        }
    }

    // New features
    if !analysis.availability.is_empty() {
        guide.push_str("## New APIs\n\n");
        let mut apis_by_version: HashMap<String, Vec<String>> = HashMap::new();
        for (api, version) in &analysis.availability {
            apis_by_version
                .entry(version.clone())
                .or_default()
                .push(api.clone());
        }

        let mut versions: Vec<_> = apis_by_version.keys().collect();
        versions.sort();

        for version in versions {
            if let Some(apis) = apis_by_version.get(version) {
                guide.push_str(&format!("### Version {}\n", version));
                for api in apis {
                    guide.push_str(&format!("- `{}`\n", api));
                }
                guide.push_str("\n");
            }
        }
    }

    guide
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_alternative() {
        assert_eq!(
            extract_alternative("Use new_function instead"),
            Some("new_function".to_string())
        );
        assert_eq!(
            extract_alternative("Replaced by `better_api`"),
            Some("better_api".to_string())
        );
        assert_eq!(extract_alternative("Just deprecated"), None);
    }

    #[test]
    fn test_is_breaking_change() {
        let breaking = Change {
            change_type: ChangeType::Changed,
            description: "Breaking: changed signature".to_string(),
            affected_apis: vec![],
        };
        assert!(is_breaking_change(&breaking));

        let non_breaking = Change {
            change_type: ChangeType::Fixed,
            description: "Fixed bug".to_string(),
            affected_apis: vec![],
        };
        assert!(!is_breaking_change(&non_breaking));
    }

    #[test]
    fn test_changelog_analysis() {
        let entry = ChangelogEntry {
            version: "2.0.0".to_string(),
            date: Some("2025-01-01".to_string()),
            changes: vec![
                Change {
                    change_type: ChangeType::Deprecated,
                    description: "Use new_api instead".to_string(),
                    affected_apis: vec!["old_api".to_string()],
                },
                Change {
                    change_type: ChangeType::Added,
                    description: "New feature".to_string(),
                    affected_apis: vec!["new_api".to_string()],
                },
            ],
        };

        let mut analysis = ChangelogAnalysis::default();
        process_changelog_entry(&entry, &mut analysis);

        assert!(analysis.deprecations.contains_key("old_api"));
        assert!(analysis.availability.contains_key("new_api"));
        assert_eq!(analysis.availability.get("new_api").unwrap(), "2.0.0");
    }

    #[test]
    fn test_migration_guide_generation() {
        let mut analysis = ChangelogAnalysis::default();
        analysis.deprecations.insert(
            "old_func".to_string(),
            DeprecationInfo {
                deprecated_in: "2.0.0".to_string(),
                removed_in: Some("3.0.0".to_string()),
                reason: "Obsolete".to_string(),
                alternative: Some("new_func".to_string()),
            },
        );

        let guide = generate_migration_guide("1.0.0", "2.0.0", &analysis);
        assert!(guide.contains("Migration Guide"));
        assert!(guide.contains("old_func"));
        assert!(guide.contains("new_func"));
    }
}
