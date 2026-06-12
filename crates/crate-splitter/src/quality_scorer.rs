//! Quality scoring for sub-crate splits

use crate::scc_detector::StronglyConnectedComponent;
use crate::dependency_graph::DependencyGraph;

/// Quality metrics for a potential sub-crate split
#[derive(Debug, Clone)]
pub struct SplitQuality {
    /// Cohesion: How tightly related the modules are (0-1)
    pub cohesion: f64,
    /// Coupling: How many external dependencies (lower is better)
    pub external_coupling: usize,
    /// Size: Total lines of code
    pub total_lines: usize,
    /// Public API surface
    pub has_public_api: bool,
}

impl SplitQuality {
    /// Should this SCC be split into a sub-crate?
    pub fn should_split(&self, min_size: usize) -> bool {
        // Require minimum size
        if self.total_lines < min_size {
            return false;
        }
        
        // Require high cohesion (tightly related modules)
        if self.cohesion < 0.7 {
            return false;
        }
        
        // Prefer low coupling (few external dependencies)
        if self.external_coupling > 10 {
            return false;
        }
        
        // Must have a public API
        if !self.has_public_api {
            return false;
        }
        
        true
    }
    
    /// Calculate overall quality score (0-100)
    pub fn score(&self) -> f64 {
        let size_score = (self.total_lines as f64 / 10000.0).min(1.0) * 30.0;
        let cohesion_score = self.cohesion * 40.0;
        let coupling_score = (1.0 - (self.external_coupling as f64 / 20.0).min(1.0)) * 20.0;
        let api_score = if self.has_public_api { 10.0 } else { 0.0 };
        
        size_score + cohesion_score + coupling_score + api_score
    }
}

/// Quality scorer for sub-crate splits
pub struct QualityScorer<'a> {
    graph: &'a DependencyGraph,
}

impl<'a> QualityScorer<'a> {
    pub fn new(graph: &'a DependencyGraph) -> Self {
        Self { graph }
    }
    
    /// Score a strongly connected component
    pub fn score(&self, scc: &StronglyConnectedComponent) -> SplitQuality {
        let cohesion = self.calculate_cohesion(scc);
        let external_coupling = self.calculate_external_coupling(scc);
        
        SplitQuality {
            cohesion,
            external_coupling,
            total_lines: scc.total_lines,
            has_public_api: scc.is_public,
        }
    }
    
    fn calculate_cohesion(&self, scc: &StronglyConnectedComponent) -> f64 {
        // Calculate ratio of internal edges to possible edges
        let n = scc.modules.len();
        if n < 2 {
            return 0.0;
        }
        
        let max_edges = n * (n - 1);
        let internal_edges = self.count_internal_edges(scc);
        
        internal_edges as f64 / max_edges as f64
    }
    
    fn calculate_external_coupling(&self, scc: &StronglyConnectedComponent) -> usize {
        // Count edges pointing outside the SCC
        let mut external_deps = 0;
        let scc_set: std::collections::HashSet<_> = scc.modules.iter().collect();
        
        for module_name in &scc.modules {
            if let Some(module_idx) = self.graph.get_module_index(module_name) {
                // Count outgoing edges to modules not in this SCC
                let mut neighbors = self.graph.graph().neighbors(module_idx);
                while let Some(neighbor_idx) = neighbors.next() {
                    if let Some(neighbor_module) = self.graph.graph().node_weight(neighbor_idx) {
                        if !scc_set.contains(&neighbor_module.name) {
                            external_deps += 1;
                        }
                    }
                }
            }
        }
        
        external_deps
    }
    
    fn count_internal_edges(&self, scc: &StronglyConnectedComponent) -> usize {
        // Count edges between modules in this SCC
        let mut count = 0;
        let scc_set: std::collections::HashSet<_> = scc.modules.iter().collect();
        
        for module_name in &scc.modules {
            if let Some(module_idx) = self.graph.get_module_index(module_name) {
                let mut neighbors = self.graph.graph().neighbors(module_idx);
                while let Some(neighbor_idx) = neighbors.next() {
                    if let Some(neighbor_module) = self.graph.graph().node_weight(neighbor_idx) {
                        if scc_set.contains(&neighbor_module.name) {
                            count += 1;
                        }
                    }
                }
            }
        }
        
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_split_quality_threshold() {
        let quality = SplitQuality {
            cohesion: 0.8,
            external_coupling: 5,
            total_lines: 10000,
            has_public_api: true,
        };
        
        assert!(quality.should_split(5000));
        assert!(!quality.should_split(15000)); // Too small
    }
    
    #[test]
    fn test_quality_score() {
        let quality = SplitQuality {
            cohesion: 0.9,
            external_coupling: 3,
            total_lines: 8000,
            has_public_api: true,
        };
        
        let score = quality.score();
        assert!(score > 70.0); // High quality split
    }
}
