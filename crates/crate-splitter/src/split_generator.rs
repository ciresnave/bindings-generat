//! Generate sub-crate splits with proper Cargo.toml and imports

use crate::dependency_graph::DependencyGraph;
use crate::quality_scorer::SplitQuality;
use crate::scc_detector::StronglyConnectedComponent;
use anyhow::Result;

/// A generated sub-crate split
#[derive(Debug, Clone)]
pub struct SubCrateSplit {
    pub name: String,
    pub modules: Vec<String>,
    pub cargo_toml: String,
    pub lib_rs: String,
    pub quality_score: f64,
}

/// Generator for sub-crate splits
pub struct SplitGenerator<'a> {
    graph: &'a DependencyGraph,
}

impl<'a> SplitGenerator<'a> {
    pub fn new(graph: &'a DependencyGraph) -> Self {
        Self { graph }
    }
    
    /// Generate a sub-crate split from an SCC
    pub fn generate_split(
        &self,
        scc: &StronglyConnectedComponent,
        quality: SplitQuality,
    ) -> Result<SubCrateSplit> {
        // Generate sub-crate name from module names
        let name = self.generate_crate_name(scc);
        
        // Generate Cargo.toml
        let cargo_toml = self.generate_cargo_toml(&name, scc)?;
        
        // Generate lib.rs with re-exports
        let lib_rs = self.generate_lib_rs(scc)?;
        
        Ok(SubCrateSplit {
            name,
            modules: scc.modules.clone(),
            cargo_toml,
            lib_rs,
            quality_score: quality.score(),
        })
    }
    
    fn generate_crate_name(&self, scc: &StronglyConnectedComponent) -> String {
        // Use the first module name or common prefix
        if let Some(first) = scc.modules.first() {
            // Extract common prefix from module names
            let prefix = self.find_common_prefix(&scc.modules);
            if !prefix.is_empty() && prefix.len() > 3 {
                return format!("{}-subcrate", prefix);
            }
            
            format!("{}-subcrate", first.replace('_', "-"))
        } else {
            "unnamed-subcrate".to_string()
        }
    }
    
    fn find_common_prefix(&self, names: &[String]) -> String {
        if names.is_empty() {
            return String::new();
        }
        
        let first = &names[0];
        let mut prefix_len = 0;
        
        for (i, ch) in first.chars().enumerate() {
            if names.iter().all(|name| {
                name.chars().nth(i) == Some(ch)
            }) {
                prefix_len = i + 1;
            } else {
                break;
            }
        }
        
        first.chars().take(prefix_len).collect()
    }
    
    fn generate_cargo_toml(&self, name: &str, _scc: &StronglyConnectedComponent) -> Result<String> {
        let toml = format!(
            r#"[package]
name = "{}"
version = "0.1.0"
edition = "2024"
license = "MIT OR Apache-2.0"

[dependencies]
# External dependencies will be added here

[features]
default = []
"#,
            name
        );
        
        Ok(toml)
    }
    
    fn generate_lib_rs(&self, scc: &StronglyConnectedComponent) -> Result<String> {
        let mut lib_rs = String::from("//! Auto-generated sub-crate\n\n");
        
        // Re-export all public modules
        for module in &scc.modules {
            if let Some(m) = self.graph.get_module(module) {
                if m.is_public {
                    lib_rs.push_str(&format!("pub mod {};\n", module));
                } else {
                    lib_rs.push_str(&format!("mod {};\n", module));
                }
            }
        }
        
        lib_rs.push_str("\n// Re-export commonly used items\n");
        
        Ok(lib_rs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_find_common_prefix() {
        let graph = DependencyGraph::new();
        let generator = SplitGenerator::new(&graph);
        
        let names = vec![
            "tensor_ops".to_string(),
            "tensor_core".to_string(),
            "tensor_utils".to_string(),
        ];
        
        let prefix = generator.find_common_prefix(&names);
        assert_eq!(prefix, "tensor_");
    }
    
    #[test]
    fn test_crate_name_generation() {
        let graph = DependencyGraph::new();
        let generator = SplitGenerator::new(&graph);
        
        let scc = StronglyConnectedComponent {
            modules: vec!["tensor_ops".to_string(), "tensor_core".to_string()],
            total_lines: 5000,
            is_public: true,
        };
        
        let name = generator.generate_crate_name(&scc);
        assert!(name.contains("tensor"));
    }
}
