//! Sub-crate candidate scoring based on multiple criteria
//!
//! Evaluates module groupings using cohesion, coupling, size balance,
//! and semantic similarity metrics.

use std::collections::{HashMap, HashSet};
use tracing::debug;

use super::SubcrateProposal;

pub struct SubcrateScorer;

impl SubcrateScorer {
    pub fn new() -> Self {
        Self
    }

    /// Score candidate sub-crate groupings
    pub fn score_candidates(
        &self,
        graph: &HashMap<String, HashSet<String>>,
        sccs: &[HashSet<String>],
    ) -> Result<Vec<SubcrateProposal>, String> {
        let mut candidates = Vec::new();

        // Create candidates from SCCs
        for scc in sccs {
            if !scc.is_empty() {
                let score = self.calculate_cohesion_score(scc, graph);
                let proposal = SubcrateProposal {
                    name: format!("subcrate_{}", candidates.len()),
                    modules: scc.iter().cloned().collect(),
                    dependencies: self.calculate_external_deps(scc, graph),
                    score,
                    description: format!(
                        "Group of {} modules with {:.2} cohesion",
                        scc.len(),
                        score
                    ),
                };
                candidates.push(proposal);
            }
        }

        // Add candidates from greedy clustering
        let clusters = self.greedy_cluster_modules(graph);
        for cluster in clusters {
            if !cluster.is_empty() {
                let cluster_vec: Vec<String> = cluster.iter().cloned().collect();
                let score = self.calculate_coupling_score(&cluster_vec, graph);
                let proposal = SubcrateProposal {
                    name: format!("subcrate_{}", candidates.len()),
                    modules: cluster_vec,
                    dependencies: self.calculate_external_deps(&cluster, graph),
                    score,
                    description: format!(
                        "Clustered modules with {:.2} coupling optimization",
                        score
                    ),
                };
                candidates.push(proposal);
            }
        }

        debug!("Generated {} candidate sub-crates", candidates.len());
        Ok(candidates)
    }

    /// Calculate cohesion score (how tightly coupled modules are)
    fn calculate_cohesion_score(
        &self,
        modules: &HashSet<String>,
        graph: &HashMap<String, HashSet<String>>,
    ) -> f32 {
        if modules.is_empty() {
            return 0.0;
        }

        let mut internal_deps = 0;
        let mut total_deps = 0;

        for module in modules {
            if let Some(deps) = graph.get(module) {
                total_deps += deps.len();
                for dep in deps {
                    if modules.contains(dep) {
                        internal_deps += 1;
                    }
                }
            }
        }

        if total_deps == 0 {
            0.5 // Isolated modules get medium score
        } else {
            (internal_deps as f32) / (total_deps as f32)
        }
    }

    /// Calculate coupling score (how loosely coupled to external modules)
    fn calculate_coupling_score(
        &self,
        modules: &[String],
        graph: &HashMap<String, HashSet<String>>,
    ) -> f32 {
        let module_set: HashSet<_> = modules.iter().cloned().collect();
        let external_deps = self.calculate_external_deps(&module_set, graph);

        // Lower coupling is better, but some coupling is expected
        let coupling_ratio = if external_deps.is_empty() {
            1.0 // No external deps is ideal
        } else {
            1.0 / (1.0 + external_deps.len() as f32)
        };

        // Balance between cohesion and coupling
        let cohesion = self.calculate_cohesion_score(&module_set, graph);
        (cohesion * 0.7 + coupling_ratio * 0.3).min(1.0)
    }

    /// Calculate external dependencies of a group
    fn calculate_external_deps(
        &self,
        modules: &HashSet<String>,
        graph: &HashMap<String, HashSet<String>>,
    ) -> HashSet<String> {
        let mut external = HashSet::new();

        for module in modules {
            if let Some(deps) = graph.get(module) {
                for dep in deps {
                    if !modules.contains(dep) {
                        external.insert(dep.clone());
                    }
                }
            }
        }

        external
    }

    /// Greedy clustering of similar modules
    fn greedy_cluster_modules(
        &self,
        graph: &HashMap<String, HashSet<String>>,
    ) -> Vec<HashSet<String>> {
        let mut clusters = Vec::new();
        let mut assigned = HashSet::new();

        for start_module in graph.keys() {
            if assigned.contains(start_module) {
                continue;
            }

            let mut cluster = HashSet::new();
            cluster.insert(start_module.clone());
            assigned.insert(start_module.clone());

            // Greedily add similar modules
            for other in graph.keys() {
                if assigned.contains(other) {
                    continue;
                }

                let similarity = self.calculate_similarity(start_module, other, graph);
                if similarity > 0.5 {
                    cluster.insert(other.clone());
                    assigned.insert(other.clone());
                }
            }

            if !cluster.is_empty() {
                clusters.push(cluster);
            }
        }

        clusters
    }

    /// Calculate similarity between two modules based on shared dependencies
    fn calculate_similarity(
        &self,
        module_a: &str,
        module_b: &str,
        graph: &HashMap<String, HashSet<String>>,
    ) -> f32 {
        let deps_a = graph.get(module_a).cloned().unwrap_or_default();
        let deps_b = graph.get(module_b).cloned().unwrap_or_default();

        if deps_a.is_empty() && deps_b.is_empty() {
            0.5
        } else {
            let intersection = deps_a.intersection(&deps_b).count();
            let union = deps_a.union(&deps_b).count();
            if union == 0 {
                0.0
            } else {
                (intersection as f32) / (union as f32)
            }
        }
    }
}

impl Default for SubcrateScorer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scorer_creation() {
        let _scorer = SubcrateScorer::new();
    }

    #[test]
    fn test_score_candidates_empty() {
        let scorer = SubcrateScorer::new();
        let graph = HashMap::new();
        let sccs = vec![];
        let result = scorer.score_candidates(&graph, &sccs);
        assert!(result.is_ok());
        assert_eq!(result.unwrap().len(), 0);
    }

    #[test]
    fn test_calculate_cohesion_score() {
        let scorer = SubcrateScorer::new();
        let mut graph = HashMap::new();
        let mut modules = HashSet::new();
        modules.insert("a".to_string());
        modules.insert("b".to_string());
        graph.insert("a".to_string(), vec!["b".to_string()].into_iter().collect());
        graph.insert("b".to_string(), HashSet::new());

        let score = scorer.calculate_cohesion_score(&modules, &graph);
        assert!(score > 0.0 && score <= 1.0);
    }
}
