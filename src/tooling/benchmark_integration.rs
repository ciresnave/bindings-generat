//! Performance benchmark integration and regression testing.
//!
//! This module runs generated benchmarks, tracks performance over time,
//! and provides optimization feedback.

use std::path::{Path, PathBuf};
use std::process::Command;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use tracing::info;

/// Benchmark results for a single function
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkResult {
    /// Function name
    pub function_name: String,
    
    /// Mean execution time in nanoseconds
    pub mean_ns: f64,
    
    /// Standard deviation in nanoseconds
    pub std_dev_ns: f64,
    
    /// Throughput (operations per second)
    pub throughput: Option<f64>,
    
    /// Memory usage (bytes)
    pub memory_bytes: Option<u64>,
}

/// Collection of benchmark results
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkSuite {
    /// Crate name
    pub crate_name: String,
    
    /// Version
    pub version: String,
    
    /// Timestamp
    pub timestamp: String,
    
    /// Individual benchmark results
    pub results: Vec<BenchmarkResult>,
}

/// Performance regression detector
#[derive(Debug)]
pub struct RegressionDetector {
    /// Threshold for performance regression (percentage)
    pub regression_threshold: f64,
    
    /// Previous benchmark results
    pub baseline: Option<BenchmarkSuite>,
}

impl RegressionDetector {
    /// Create a new regression detector
    pub fn new(regression_threshold: f64) -> Self {
        Self {
            regression_threshold,
            baseline: None,
        }
    }
    
    /// Load baseline from file
    pub fn load_baseline(&mut self, path: &Path) -> Result<()> {
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read baseline from {}", path.display()))?;
        
        self.baseline = Some(serde_json::from_str(&content)?);
        Ok(())
    }
    
    /// Compare current results against baseline
    pub fn detect_regressions(&self, current: &BenchmarkSuite) -> Vec<PerformanceRegression> {
        let Some(baseline) = &self.baseline else {
            return Vec::new();
        };
        
        let mut regressions = Vec::new();
        let baseline_map: HashMap<_, _> = baseline.results.iter()
            .map(|r| (&r.function_name, r))
            .collect();
        
        for current_result in &current.results {
            if let Some(baseline_result) = baseline_map.get(&current_result.function_name) {
                let change_percent = ((current_result.mean_ns - baseline_result.mean_ns) 
                    / baseline_result.mean_ns) * 100.0;
                
                if change_percent > self.regression_threshold {
                    regressions.push(PerformanceRegression {
                        function_name: current_result.function_name.clone(),
                        baseline_ns: baseline_result.mean_ns,
                        current_ns: current_result.mean_ns,
                        change_percent,
                    });
                }
            }
        }
        
        regressions
    }
}

/// Performance regression information
#[derive(Debug, Clone)]
pub struct PerformanceRegression {
    pub function_name: String,
    pub baseline_ns: f64,
    pub current_ns: f64,
    pub change_percent: f64,
}

/// Benchmark runner
pub struct BenchmarkRunner {
    crate_dir: PathBuf,
}

impl BenchmarkRunner {
    /// Create a new benchmark runner
    pub fn new(crate_dir: PathBuf) -> Self {
        Self { crate_dir }
    }
    
    /// Run benchmarks and collect results
    pub fn run_benchmarks(&self) -> Result<BenchmarkSuite> {
        info!("Running benchmarks in {}", self.crate_dir.display());
        
        // Run cargo bench with JSON output
        let output = Command::new("cargo")
            .args(&["bench", "--message-format=json"])
            .current_dir(&self.crate_dir)
            .output()
            .context("Failed to run cargo bench")?;
        
        if !output.status.success() {
            bail!("Benchmark run failed: {}", 
                  String::from_utf8_lossy(&output.stderr));
        }
        
        // Parse benchmark results
        self.parse_benchmark_output(&output.stdout)
    }
    
    /// Parse benchmark output into structured results
    fn parse_benchmark_output(&self, output: &[u8]) -> Result<BenchmarkSuite> {
        // TODO: Implement proper parsing of Criterion benchmark output
        // For now, return placeholder
        
        let crate_name = self.crate_dir.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown")
            .to_string();
        
        Ok(BenchmarkSuite {
            crate_name,
            version: "0.1.0".to_string(),
            timestamp: chrono::Utc::now().to_rfc3339(),
            results: Vec::new(),
        })
    }
    
    /// Save benchmark results to file
    pub fn save_results(&self, suite: &BenchmarkSuite, output_path: &Path) -> Result<()> {
        let json = serde_json::to_string_pretty(suite)?;
        std::fs::write(output_path, json)
            .with_context(|| format!("Failed to write results to {}", output_path.display()))
    }
}

/// Optimization suggester analyzes benchmark results
pub struct OptimizationSuggester;

impl OptimizationSuggester {
    /// Analyze benchmarks and suggest optimizations
    pub fn suggest_optimizations(suite: &BenchmarkSuite) -> Vec<String> {
        let mut suggestions = Vec::new();
        
        for result in &suite.results {
            // Check for excessive overhead
            if result.mean_ns > 100_000.0 {  // > 100μs
                suggestions.push(format!(
                    "⚠️ {}: {} is slow ({}ms). Consider:\n\
                     - Reducing allocations\n\
                     - Caching FFI calls\n\
                     - Using bulk operations",
                    result.function_name,
                    result.mean_ns,
                    result.mean_ns / 1_000_000.0
                ));
            }
            
            // Check for high variance
            if let Some(mean) = Some(result.mean_ns) {
                if mean > 0.0 && (result.std_dev_ns / mean) > 0.2 {
                    suggestions.push(format!(
                        "⚠️ {}: High variance ({:.1}%). May indicate:\n\
                         - Inconsistent FFI overhead\n\
                         - Memory allocation variance\n\
                         - GC pressure",
                        result.function_name,
                        (result.std_dev_ns / mean) * 100.0
                    ));
                }
            }
        }
        
        suggestions
    }
}

/// Performance report generator
pub struct PerformanceReport {
    suite: BenchmarkSuite,
    regressions: Vec<PerformanceRegression>,
    suggestions: Vec<String>,
}

impl PerformanceReport {
    /// Create a new performance report
    pub fn new(
        suite: BenchmarkSuite,
        regressions: Vec<PerformanceRegression>,
        suggestions: Vec<String>,
    ) -> Self {
        Self {
            suite,
            regressions,
            suggestions,
        }
    }
    
    /// Generate markdown report
    pub fn to_markdown(&self) -> String {
        let mut md = String::new();
        
        md.push_str(&format!("# Performance Report: {}\n\n", self.suite.crate_name));
        md.push_str(&format!("**Version:** {}\n", self.suite.version));
        md.push_str(&format!("**Timestamp:** {}\n\n", self.suite.timestamp));
        
        // Regressions
        if !self.regressions.is_empty() {
            md.push_str("## ⚠️ Performance Regressions\n\n");
            for reg in &self.regressions {
                md.push_str(&format!(
                    "- **{}**: {:.2}ms → {:.2}ms (+{:.1}%)\n",
                    reg.function_name,
                    reg.baseline_ns / 1_000_000.0,
                    reg.current_ns / 1_000_000.0,
                    reg.change_percent
                ));
            }
            md.push_str("\n");
        }
        
        // Suggestions
        if !self.suggestions.is_empty() {
            md.push_str("## 💡 Optimization Suggestions\n\n");
            for suggestion in &self.suggestions {
                md.push_str(&format!("{}\n\n", suggestion));
            }
        }
        
        // Benchmark results
        md.push_str("## Benchmark Results\n\n");
        md.push_str("| Function | Mean | Std Dev | Throughput |\n");
        md.push_str("|----------|------|---------|------------|\n");
        
        for result in &self.suite.results {
            md.push_str(&format!(
                "| {} | {:.2}μs | {:.2}μs | {} |\n",
                result.function_name,
                result.mean_ns / 1_000.0,
                result.std_dev_ns / 1_000.0,
                result.throughput.map(|t| format!("{:.0} ops/s", t))
                    .unwrap_or_else(|| "N/A".to_string())
            ));
        }
        
        md
    }
    
    /// Save report to file
    pub fn save(&self, path: &Path) -> Result<()> {
        std::fs::write(path, self.to_markdown())
            .with_context(|| format!("Failed to write report to {}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_regression_detection() {
        let mut detector = RegressionDetector::new(10.0);
        
        detector.baseline = Some(BenchmarkSuite {
            crate_name: "test".to_string(),
            version: "0.1.0".to_string(),
            timestamp: "2025-01-01T00:00:00Z".to_string(),
            results: vec![
                BenchmarkResult {
                    function_name: "fast_func".to_string(),
                    mean_ns: 100.0,
                    std_dev_ns: 10.0,
                    throughput: None,
                    memory_bytes: None,
                },
            ],
        });
        
        let current = BenchmarkSuite {
            crate_name: "test".to_string(),
            version: "0.2.0".to_string(),
            timestamp: "2025-01-02T00:00:00Z".to_string(),
            results: vec![
                BenchmarkResult {
                    function_name: "fast_func".to_string(),
                    mean_ns: 150.0,  // 50% slower
                    std_dev_ns: 15.0,
                    throughput: None,
                    memory_bytes: None,
                },
            ],
        };
        
        let regressions = detector.detect_regressions(&current);
        assert_eq!(regressions.len(), 1);
        assert_eq!(regressions[0].change_percent, 50.0);
    }
}
