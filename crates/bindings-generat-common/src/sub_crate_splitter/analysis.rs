//! Module dependency graph analysis using Tarjan's algorithm
//!
//! Builds directed acyclic graphs from module dependencies and computes
//! strongly connected components for circular dependency detection.

use std::collections::{HashMap, HashSet, VecDeque};
use tracing::debug;

pub struct DependencyAnalyzer;

impl DependencyAnalyzer {
    pub fn new() -> Self {
        Self
    }

    /// Build a dependency graph from module definitions
    pub fn build_graph(
        &self,
        modules: Vec<(String, Vec<String>)>,
    ) -> Result<HashMap<String, HashSet<String>>, String> {
        let mut graph = HashMap::new();

        for (module, deps) in modules {
            graph.insert(module.clone(), deps.into_iter().collect());
        }

        debug!("Built graph with {} nodes", graph.len());
        Ok(graph)
    }

    /// Find strongly connected components using Tarjan's algorithm
    pub fn find_sccs(
        &self,
        graph: &HashMap<String, HashSet<String>>,
    ) -> Result<Vec<HashSet<String>>, String> {
        let mut sccs = Vec::new();
        let mut visited = HashSet::new();
        let mut rec_stack = HashSet::new();
        let mut disc = HashMap::new();
        let mut low = HashMap::new();
        let mut counter = [0usize];
        let mut stack = Vec::new();

        for node in graph.keys() {
            if !visited.contains(node) {
                self.tarjan_dfs(
                    node,
                    graph,
                    &mut visited,
                    &mut rec_stack,
                    &mut disc,
                    &mut low,
                    &mut counter,
                    &mut stack,
                    &mut sccs,
                );
            }
        }

        debug!("Found {} SCCs", sccs.len());
        Ok(sccs)
    }

    #[allow(clippy::too_many_arguments)] // recursive DFS threads its whole state
    fn tarjan_dfs(
        &self,
        node: &str,
        graph: &HashMap<String, HashSet<String>>,
        visited: &mut HashSet<String>,
        rec_stack: &mut HashSet<String>,
        disc: &mut HashMap<String, usize>,
        low: &mut HashMap<String, usize>,
        counter: &mut [usize; 1],
        stack: &mut Vec<String>,
        sccs: &mut Vec<HashSet<String>>,
    ) {
        visited.insert(node.to_string());
        rec_stack.insert(node.to_string());
        disc.insert(node.to_string(), counter[0]);
        low.insert(node.to_string(), counter[0]);
        counter[0] += 1;
        stack.push(node.to_string());

        if let Some(neighbors) = graph.get(node) {
            for neighbor in neighbors {
                if !visited.contains(neighbor) {
                    self.tarjan_dfs(
                        neighbor, graph, visited, rec_stack, disc, low, counter, stack, sccs,
                    );
                    let neighbor_low = low.get(neighbor).cloned().unwrap_or(0);
                    let node_low = low.get_mut(node).unwrap();
                    *node_low = (*node_low).min(neighbor_low);
                } else if rec_stack.contains(neighbor) {
                    let neighbor_disc = disc.get(neighbor).cloned().unwrap_or(0);
                    let node_low = low.get_mut(node).unwrap();
                    *node_low = (*node_low).min(neighbor_disc);
                }
            }
        }

        // Check if node is an SCC root
        if low.get(node).cloned().unwrap_or(0) == disc.get(node).cloned().unwrap_or(1) {
            let mut scc = HashSet::new();
            loop {
                let w = stack.pop();
                if let Some(w) = w {
                    rec_stack.remove(&w);
                    scc.insert(w.clone());
                    if w == node {
                        break;
                    }
                } else {
                    break;
                }
            }
            if !scc.is_empty() {
                sccs.push(scc);
            }
        }
    }

    /// Calculate metrics about the dependency graph
    pub fn calculate_metrics(&self, graph: &HashMap<String, HashSet<String>>) -> DependencyMetrics {
        let mut in_degree = HashMap::new();
        let mut out_degree = HashMap::new();
        let mut max_depth = 0usize;

        for (module, deps) in graph {
            *out_degree.entry(module.clone()).or_insert(0) += deps.len();
            for dep in deps {
                *in_degree.entry(dep.clone()).or_insert(0) += 1;
            }
        }

        // Calculate maximum depth using BFS
        for start_node in graph.keys() {
            let depth = self.calculate_depth(start_node, graph);
            max_depth = max_depth.max(depth);
        }

        DependencyMetrics {
            total_modules: graph.len(),
            total_dependencies: graph.values().map(|d| d.len()).sum(),
            max_depth,
            avg_dependencies: if !graph.is_empty() {
                graph.values().map(|d| d.len()).sum::<usize>() as f32 / graph.len() as f32
            } else {
                0.0
            },
        }
    }

    fn calculate_depth(&self, start: &str, graph: &HashMap<String, HashSet<String>>) -> usize {
        let mut queue = VecDeque::new();
        let mut visited = HashSet::new();
        queue.push_back((start.to_string(), 0));
        visited.insert(start.to_string());
        let mut max_depth = 0;

        while let Some((node, depth)) = queue.pop_front() {
            max_depth = max_depth.max(depth);

            if let Some(neighbors) = graph.get(&node) {
                for neighbor in neighbors {
                    if !visited.contains(neighbor) {
                        visited.insert(neighbor.clone());
                        queue.push_back((neighbor.clone(), depth + 1));
                    }
                }
            }
        }

        max_depth
    }
}

impl Default for DependencyAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

/// Metrics about the dependency graph
#[derive(Debug, Clone)]
pub struct DependencyMetrics {
    pub total_modules: usize,
    pub total_dependencies: usize,
    pub max_depth: usize,
    pub avg_dependencies: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_analyzer_creation() {
        let _analyzer = DependencyAnalyzer::new();
    }

    #[test]
    fn test_build_graph() {
        let analyzer = DependencyAnalyzer::new();
        let modules = vec![
            ("a".to_string(), vec!["b".to_string()]),
            ("b".to_string(), vec!["c".to_string()]),
            ("c".to_string(), vec![]),
        ];
        let graph = analyzer.build_graph(modules).unwrap();
        assert_eq!(graph.len(), 3);
    }

    #[test]
    fn test_calculate_metrics() {
        let analyzer = DependencyAnalyzer::new();
        let modules = vec![
            ("a".to_string(), vec!["b".to_string(), "c".to_string()]),
            ("b".to_string(), vec!["c".to_string()]),
            ("c".to_string(), vec![]),
        ];
        let graph = analyzer.build_graph(modules).unwrap();
        let metrics = analyzer.calculate_metrics(&graph);
        assert_eq!(metrics.total_modules, 3);
        assert_eq!(metrics.total_dependencies, 3);
    }
}
