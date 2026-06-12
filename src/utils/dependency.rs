//! Dependency resolution for library installation
//!
//! This module handles automatic detection and installation of
//! transitive dependencies for libraries.

use crate::database::{LibraryDatabase, LibraryEntry};
use anyhow::Result;
use std::collections::{HashMap, HashSet, VecDeque};
use tracing::{debug, info, warn};

/// Dependency resolution result
#[derive(Debug, Clone)]
pub struct ResolvedDependency {
    /// Library name
    pub name: String,

    /// Library information from database
    pub entry: LibraryEntry,

    /// Depth in dependency tree (0 = root)
    pub depth: usize,

    /// Direct parent that requires this dependency
    pub required_by: Option<String>,
}

/// Dependency resolver
pub struct DependencyResolver {
    database: LibraryDatabase,

    /// Target platform for platform-specific dependencies
    platform: String,

    /// Already resolved dependencies (to avoid duplicates)
    resolved: HashMap<String, ResolvedDependency>,

    /// Libraries being processed (for cycle detection)
    processing: HashSet<String>,
}

impl DependencyResolver {
    /// Create a new dependency resolver
    pub fn new(database: LibraryDatabase, platform: String) -> Self {
        Self {
            database,
            platform,
            resolved: HashMap::new(),
            processing: HashSet::new(),
        }
    }

    /// Resolve all dependencies for a library
    pub fn resolve(&mut self, library_name: &str) -> Result<Vec<ResolvedDependency>> {
        self.resolved.clear();
        self.processing.clear();

        debug!("Resolving dependencies for: {}", library_name);

        // Start resolution from root library
        self.resolve_recursive(library_name, 0, None)?;

        // Convert to sorted list (depth-first order for installation)
        let mut dependencies: Vec<_> = self.resolved.values().cloned().collect();
        dependencies.sort_by_key(|d| d.depth);

        info!("Resolved {} total dependencies", dependencies.len());

        Ok(dependencies)
    }

    /// Recursively resolve dependencies
    fn resolve_recursive(
        &mut self,
        library_name: &str,
        depth: usize,
        required_by: Option<String>,
    ) -> Result<()> {
        // Check for circular dependencies
        if self.processing.contains(library_name) {
            warn!("Circular dependency detected: {}", library_name);
            return Ok(()); // Don't fail, just skip
        }

        // Check if already resolved
        if self.resolved.contains_key(library_name) {
            debug!("Already resolved: {}", library_name);
            return Ok(());
        }

        // Mark as being processed
        self.processing.insert(library_name.to_string());

        // Look up library in database
        let entry = match self.database.find_by_name(library_name) {
            Some(entry) => entry.clone(),
            None => {
                debug!(
                    "Library '{}' not found in database (might be a system library)",
                    library_name
                );
                self.processing.remove(library_name);
                return Ok(());
            }
        };

        debug!("Found library: {} (depth: {})", library_name, depth);

        // Collect all dependencies (cross-platform + platform-specific)
        let mut all_deps = entry.dependencies.clone();

        // Add platform-specific dependencies if available
        if let Some(platform_info) = entry.platforms.get(&self.platform) {
            if let Some(ref platform_deps) = platform_info.dependencies {
                all_deps.extend(platform_deps.iter().cloned());
            }
        }

        // Process dependencies first (depth-first)
        for dep_name in &all_deps {
            self.resolve_recursive(dep_name, depth + 1, Some(library_name.to_string()))?;
        }

        // Add to resolved set
        self.resolved.insert(
            library_name.to_string(),
            ResolvedDependency {
                name: library_name.to_string(),
                entry: entry.clone(),
                depth,
                required_by,
            },
        );

        // Remove from processing set
        self.processing.remove(library_name);

        Ok(())
    }

    /// Get installation order (dependencies first)
    pub fn get_install_order(&self) -> Vec<&ResolvedDependency> {
        let mut deps: Vec<_> = self.resolved.values().collect();

        // Sort by depth (install dependencies before dependents)
        deps.sort_by_key(|d| d.depth);

        deps
    }

    /// Print dependency tree
    pub fn print_tree(&self, root: &str) {
        if let Some(root_dep) = self.resolved.get(root) {
            self.print_tree_recursive(root_dep, 0);
        }
    }

    fn print_tree_recursive(&self, dep: &ResolvedDependency, indent: usize) {
        let indent_str = "  ".repeat(indent);
        println!(
            "{}├─ {} (v{})",
            indent_str,
            dep.name,
            dep.entry.version.as_deref().unwrap_or("unknown")
        );

        // Find direct children
        let children: Vec<_> = self
            .resolved
            .values()
            .filter(|d| {
                if let Some(ref parent) = d.required_by {
                    parent == &dep.name
                } else {
                    false
                }
            })
            .collect();

        for child in children {
            self.print_tree_recursive(child, indent + 1);
        }
    }
}

/// Perform breadth-first dependency resolution (alternative algorithm)
pub fn resolve_dependencies_bfs(
    database: &LibraryDatabase,
    library_name: &str,
    platform: &str,
) -> Result<Vec<ResolvedDependency>> {
    let mut resolved = HashMap::new();
    let mut queue = VecDeque::new();
    let mut visited = HashSet::new();

    // Start with root library
    queue.push_back((library_name.to_string(), 0, None));

    while let Some((lib_name, depth, required_by)) = queue.pop_front() {
        // Skip if already visited
        if visited.contains(&lib_name) {
            continue;
        }

        visited.insert(lib_name.clone());

        // Look up in database
        if let Some(entry) = database.find_by_name(&lib_name) {
            debug!("BFS: Found {} at depth {}", lib_name, depth);

            // Collect all dependencies
            let mut all_deps = entry.dependencies.clone();
            if let Some(platform_info) = entry.platforms.get(platform) {
                if let Some(ref platform_deps) = platform_info.dependencies {
                    all_deps.extend(platform_deps.iter().cloned());
                }
            }

            // Add to resolved
            resolved.insert(
                lib_name.clone(),
                ResolvedDependency {
                    name: lib_name.clone(),
                    entry: entry.clone(),
                    depth,
                    required_by: required_by.clone(),
                },
            );

            // Queue dependencies
            for dep_name in &all_deps {
                queue.push_back((dep_name.clone(), depth + 1, Some(lib_name.clone())));
            }
        }
    }

    // Convert to sorted list
    let mut dependencies: Vec<_> = resolved.values().cloned().collect();
    dependencies.sort_by_key(|d| d.depth);

    Ok(dependencies)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolver_creation() -> Result<()> {
        let db = LibraryDatabase::load_embedded()?;
        let resolver = DependencyResolver::new(db, "x86_64-pc-windows-msvc".to_string());

        assert_eq!(resolver.resolved.len(), 0);
        assert_eq!(resolver.processing.len(), 0);
        Ok(())
    }

    #[test]
    fn test_resolve_no_dependencies() -> Result<()> {
        let db = LibraryDatabase::load_embedded()?;
        let mut resolver = DependencyResolver::new(db, "x86_64-pc-windows-msvc".to_string());

        // Resolve a library (empty database)
        let result = resolver.resolve("test_lib");

        // Should not fail even if library doesn't exist
        assert!(result.is_ok());

        Ok(())
    }
}
