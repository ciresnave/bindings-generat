//! Strongly Connected Component detection using Tarjan's algorithm

use crate::dependency_graph::DependencyGraph;
use anyhow::Result;
use petgraph::algo::tarjan_scc;

/// A strongly connected component in the dependency graph
#[derive(Debug, Clone)]
pub struct StronglyConnectedComponent {
    pub modules: Vec<String>,
    pub total_lines: usize,
    pub is_public: bool,
}

/// Detector for strongly connected components
pub struct SccDetector<'a> {
    graph: &'a DependencyGraph,
}

impl<'a> SccDetector<'a> {
    pub fn new(graph: &'a DependencyGraph) -> Self {
        Self { graph }
    }
    
    /// Detect all strongly connected components
    pub fn detect(&self) -> Result<Vec<StronglyConnectedComponent>> {
        let sccs = tarjan_scc(self.graph.graph());
        
        let mut components = Vec::new();
        
        for scc in sccs {
            // Skip single-node SCCs (no cycles)
            if scc.len() < 2 {
                continue;
            }
            
            let modules: Vec<String> = scc.iter()
                .filter_map(|&idx| self.graph.graph().node_weight(idx))
                .map(|m| m.name.clone())
                .collect();
            
            let total_lines: usize = scc.iter()
                .filter_map(|&idx| self.graph.graph().node_weight(idx))
                .map(|m| m.lines)
                .sum();
            
            let is_public = scc.iter()
                .filter_map(|&idx| self.graph.graph().node_weight(idx))
                .any(|m| m.is_public);
            
            components.push(StronglyConnectedComponent {
                modules,
                total_lines,
                is_public,
            });
        }
        
        // Sort by size (largest first)
        components.sort_by_key(|b| std::cmp::Reverse(b.total_lines));
        
        Ok(components)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_empty_graph() {
        let graph = DependencyGraph::new();
        let detector = SccDetector::new(&graph);
        let sccs = detector.detect().unwrap();
        assert_eq!(sccs.len(), 0);
    }
}
