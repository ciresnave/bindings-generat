//! Module dependency graph construction

use anyhow::{Context, Result};
use petgraph::graph::{DiGraph, NodeIndex};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use syn::{Item, UseTree, visit::Visit};

/// A module in the dependency graph
#[derive(Debug, Clone)]
pub struct Module {
    pub name: String,
    pub path: PathBuf,
    pub lines: usize,
    pub is_public: bool,
}

/// Dependency between modules
#[derive(Debug, Clone)]
pub struct ModuleDependency {
    pub from: String,
    pub to: String,
    pub kind: DependencyKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DependencyKind {
    /// Direct `use` statement
    Use,
    /// Re-export via `pub use`
    PubUse,
    /// Implicit dependency (same namespace)
    Implicit,
}

/// Dependency graph of modules
pub struct DependencyGraph {
    graph: DiGraph<Module, DependencyKind>,
    module_map: HashMap<String, NodeIndex>,
}

impl DependencyGraph {
    /// Create a new empty dependency graph
    pub fn new() -> Self {
        Self {
            graph: DiGraph::new(),
            module_map: HashMap::new(),
        }
    }

    /// Build dependency graph from a source directory
    pub fn from_directory<P: AsRef<Path>>(dir: P) -> Result<Self> {
        let mut graph = Self::new();

        // Walk directory and parse all .rs files
        for entry in walkdir::WalkDir::new(dir.as_ref()) {
            let entry = entry?;
            if entry.file_type().is_file() && entry.path().extension().map_or(false, |e| e == "rs")
            {
                graph.add_module_from_file(entry.path())?;
            }
        }

        Ok(graph)
    }

    /// Add a module from a Rust source file
    fn add_module_from_file(&mut self, path: &Path) -> Result<()> {
        let content =
            std::fs::read_to_string(path).with_context(|| format!("Reading {}", path.display()))?;

        let syntax =
            syn::parse_file(&content).with_context(|| format!("Parsing {}", path.display()))?;

        // Extract module name from path
        let module_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();

        // Count lines
        let lines = content.lines().count();

        // Check if public
        let is_public = syntax.items.iter().any(
            |item| matches!(item, Item::Mod(m) if matches!(m.vis, syn::Visibility::Public(_))),
        );

        let module = Module {
            name: module_name.clone(),
            path: path.to_path_buf(),
            lines,
            is_public,
        };

        let node_idx = self.graph.add_node(module);
        self.module_map.insert(module_name.clone(), node_idx);

        // Extract dependencies
        let mut visitor = DependencyVisitor::new(&module_name);
        visitor.visit_file(&syntax);

        for dep in visitor.dependencies {
            self.add_dependency(dep);
        }

        Ok(())
    }

    /// Add a dependency edge
    fn add_dependency(&mut self, dep: ModuleDependency) {
        if let (Some(&from_idx), Some(&to_idx)) =
            (self.module_map.get(&dep.from), self.module_map.get(&dep.to))
        {
            self.graph.add_edge(from_idx, to_idx, dep.kind);
        }
    }

    /// Get the underlying graph
    pub fn graph(&self) -> &DiGraph<Module, DependencyKind> {
        &self.graph
    }

    /// Get module by name
    pub fn get_module(&self, name: &str) -> Option<&Module> {
        self.module_map
            .get(name)
            .and_then(|&idx| self.graph.node_weight(idx))
    }

    /// Get module index by name
    pub fn get_module_index(&self, name: &str) -> Option<NodeIndex> {
        self.module_map.get(name).copied()
    }

    /// Get all modules
    pub fn modules(&self) -> Vec<&Module> {
        self.graph.node_weights().collect()
    }
}

impl Default for DependencyGraph {
    fn default() -> Self {
        Self::new()
    }
}

/// Visitor to extract dependencies from AST
struct DependencyVisitor {
    module_name: String,
    dependencies: Vec<ModuleDependency>,
}

impl DependencyVisitor {
    fn new(module_name: &str) -> Self {
        Self {
            module_name: module_name.to_string(),
            dependencies: Vec::new(),
        }
    }

    fn extract_use_path(&mut self, tree: &UseTree, is_pub: bool) {
        match tree {
            UseTree::Path(path) => {
                let target = path.ident.to_string();
                self.dependencies.push(ModuleDependency {
                    from: self.module_name.clone(),
                    to: target,
                    kind: if is_pub {
                        DependencyKind::PubUse
                    } else {
                        DependencyKind::Use
                    },
                });
                self.extract_use_path(&path.tree, is_pub);
            }
            UseTree::Name(name) => {
                let target = name.ident.to_string();
                self.dependencies.push(ModuleDependency {
                    from: self.module_name.clone(),
                    to: target,
                    kind: if is_pub {
                        DependencyKind::PubUse
                    } else {
                        DependencyKind::Use
                    },
                });
            }
            UseTree::Glob(_) => {
                // Glob imports create implicit dependencies
            }
            UseTree::Group(group) => {
                for item in &group.items {
                    self.extract_use_path(item, is_pub);
                }
            }
            UseTree::Rename(rename) => {
                let target = rename.ident.to_string();
                self.dependencies.push(ModuleDependency {
                    from: self.module_name.clone(),
                    to: target,
                    kind: if is_pub {
                        DependencyKind::PubUse
                    } else {
                        DependencyKind::Use
                    },
                });
            }
        }
    }
}

impl<'ast> Visit<'ast> for DependencyVisitor {
    fn visit_item_use(&mut self, node: &'ast syn::ItemUse) {
        let is_pub = matches!(node.vis, syn::Visibility::Public(..));
        self.extract_use_path(&node.tree, is_pub);
    }
}
