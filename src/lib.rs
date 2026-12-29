//! Automated generation of safe, idiomatic Rust bindings from C/C++ libraries.
//!
//! `bindings-generat` analyzes C/C++ header files and generates complete Rust crates
//! with safe wrappers, RAII resource management, type-safe error handling, and
//! comprehensive documentation.
//!
//! ## Features
//!
//! - **Automatic Pattern Detection** - Identifies RAII pairs, error enums, handle types
//! - **Safe Wrapper Generation** - Creates Rust wrappers with automatic resource cleanup
//! - **Smart Library Discovery** - Finds and links required system libraries automatically
//! - **Iterative Refinement** - Build-test-fix loop ensures generated code compiles
//! - **LLM Enhancement** - Optional AI-powered documentation and naming improvements
//! - **Platform Support** - Windows, Linux, macOS with platform-specific features
//!
//! ## Quick Start
//!
//! ```no_run
//! use bindings_generat::{BindingsGenerator, Config};
//!
//! # fn main() -> anyhow::Result<()> {
//! let config = Config {
//!     source: "/path/to/library.h".into(),
//!     output_path: "generated-crate".into(),
//!     lib_name: Some("mylib".into()),
//!     ..Default::default()
//! };
//!
//! let mut generator = BindingsGenerator::new(config);
//! generator.run()?;
//! # Ok(())
//! # }
//! ```
//!
//! ## Architecture
//!
//! The generation process follows a pipeline:
//!
//! 1. **FFI Generation** ([`ffi`]) - Parse C headers with bindgen
//! 2. **Analysis** ([`analyzer`]) - Detect RAII patterns, errors, ownership
//! 3. **Code Generation** ([`generator`]) - Create safe wrappers and documentation
//! 4. **Validation** ([`output`]) - Build, test, and refine until it compiles
//! 5. **Enhancement** ([`llm`]) - Optional AI improvements (requires Ollama)
//!
//! ## Key Modules
//!
//! - [`ffi`] - FFI binding generation and parsing
//! - [`analyzer`] - Pattern detection (RAII, errors, ownership)
//! - [`generator`] - Safe wrapper code generation
//! - [`output`] - Validation, formatting, and iterative refinement
//! - [`database`] - Library metadata for automated installation
//! - [`discovery`] - Automatic library discovery via Google Custom Search
//! - [`enrichment`] - Context enrichment from documentation, examples, and tests
//! - [`submission`] - Community contribution of discovered libraries
//! - [`llm`] - LLM-powered enhancements (documentation, naming)
//! - [`cli`] - Command-line interface
//! - [`config`] - User configuration and preferences
//!
//! ## Safety
//!
//! Generated bindings encapsulate all `unsafe` code and provide safe APIs:
//! - RAII types with automatic Drop implementations
//! - Error handling via Result types
//! - Type-safe function wrappers
//! - Proper lifetime management

// Re-export the new workspace crates and their modules
pub use bindings_generat_common;
pub use enrichment;
pub use ffi_analysis as analyzer_crate;
pub use ffi_bindings_gen_rust as ffi_crate;
pub use safe_wrappers_gen_rust as generator_crate;
pub use safe_wrappers_gen_rust::assertions;
pub use safe_wrappers_gen_rust::testing;
pub use safe_wrappers_gen_rust::tooling;

// Re-export the internal modules to match old paths
pub use ffi_analysis::analyzer;
pub use ffi_bindings_gen_rust::ffi;
pub use safe_wrappers_gen_rust::generator;
pub use safe_wrappers_gen_rust::generator::generate_safe_wrappers;

// Re-export common systems for backward compatibility
pub use bindings_generat_common::iterative_refinement;
pub use bindings_generat_common::learning;
pub use bindings_generat_common::sub_crate_splitter;

// Local modules that remain in the main crate
pub mod abi_validator;
pub mod audit;
pub mod cli;
pub mod config;
pub mod dashboard;
pub mod dashboard_integration;
pub mod database;
pub mod database_contribution;
pub mod dependency_detection;
pub mod discovery;
pub mod ecosystem;
pub mod feedback_orchestrator;
pub mod interactive;
pub mod llm;
pub mod loader_enhancement;
pub mod orchestration;
pub mod output;
pub mod publishing;
pub mod sources;
pub mod submission;
pub mod tools;
pub mod user_config;
pub mod utils;

// Test helpers available for both unit and integration tests
pub mod test_helpers;

pub use cli::Cli;
pub use config::GeneratorConfig as Config;
pub use user_config::Config as UserConfig;

// Re-export chat system for conversational mode
pub use dashboard::ChatManager;

use anyhow::{Context, Result};
use dashboard::{ExecutionStatus, GenerationPhase, PhaseOutput};
use tracing::{info, info_span, warn};

/// Main orchestrator for the bindings generation process
pub struct BindingsGenerator {
    config: Config,
    // Store intermediate results
    ffi_info: Option<ffi::FfiInfo>,
    ffi_bindings_code: Option<String>,
    analysis: Option<analyzer::AnalysisResult>,
    generated_code: Option<generator::GeneratedCode>,
    // Context enrichment
    library_files: Option<enrichment::LibraryFiles>,
    enriched_context: Option<ffi_analysis::EnhancedContext>,
    // LLM enhancements
    llm_enhancements: Option<llm::CodeEnhancements>,
    // Ollama installation state
    ollama_installer: Option<llm::OllamaInstaller>,
    ollama_process: Option<std::process::Child>,
    // Path to the prepared/extracted source (if any)
    prepared_source: Option<std::path::PathBuf>,
    // Dashboard integration (optional)
    dashboard: Option<dashboard_integration::DashboardIntegration>,
}

impl BindingsGenerator {
    pub fn new(config: Config) -> Self {
        Self {
            config,
            ffi_info: None,
            ffi_bindings_code: None,
            analysis: None,
            generated_code: None,
            library_files: None,
            enriched_context: None,
            llm_enhancements: None,
            ollama_installer: None,
            ollama_process: None,
            prepared_source: None,
            dashboard: None,
        }
    }

    pub fn run(&mut self) -> Result<()> {
        println!(
            "🔧 bindings-generat v{} - Automatic FFI Wrapper Generator\n",
            env!("CARGO_PKG_VERSION")
        );

        // Check if we should use conversational mode (human-in-the-loop)
        if self.config.conversational_mode {
            println!("🗣️ Starting conversational mode...\n");
            return self.run_with_orchestration(); // Conversational mode uses orchestration
        }

        // Check if we should use orchestration mode (experimental)
        if self.config.use_orchestration {
            println!("🤖 Using LLM Orchestration mode (experimental)\n");
            return self.run_with_orchestration();
        }

        // Traditional pipeline mode
        // Phase -1: Database Auto-Update (check once at startup)
        self.phase_database_update()?;

        // Phase 0: Ollama Setup (Required)
        self.phase_ollama_setup()?;

        // Initialize dashboard if enabled AND not in test mode
        // Skip dashboard entirely in test mode (NO_BROWSER env var) to avoid background threads
        let in_test_mode = std::env::var("NO_BROWSER").is_ok();
        if self.config.dashboard_enabled && !in_test_mode {
            match dashboard_integration::DashboardIntegration::new(&self.config, true) {
                Ok(Some(dashboard)) => {
                    info!("📊 Dashboard initialized at {}", dashboard.dashboard_url);
                    self.dashboard = Some(dashboard);
                }
                Ok(None) => {
                    info!("📊 Dashboard disabled");
                }
                Err(e) => {
                    warn!("⚠️  Failed to initialize dashboard: {}", e);
                    // Don't fail the entire generation if dashboard fails
                }
            }
        } else if in_test_mode {
            info!("📊 Dashboard disabled in test mode");
        }

        // Phase 1: Discovery
        let discovery_start = std::time::Instant::now();
        let (headers, lib_name, source_path) = self.phase_discovery()?;

        // Record phase output
        if let Some(ref dashboard) = self.dashboard {
            let mut metrics = std::collections::HashMap::new();
            metrics.insert("header_count".to_string(), serde_json::json!(headers.len()));
            metrics.insert("library_name".to_string(), serde_json::json!(lib_name));
            metrics.insert(
                "source_path".to_string(),
                serde_json::json!(source_path.display().to_string()),
            );

            // Build comprehensive output summary
            let mut output_lines = vec![];
            output_lines.push(format!("📦 Library: {}", lib_name));
            output_lines.push(format!("📂 Source: {}", source_path.display()));
            output_lines.push(format!("📄 Headers: {} file(s) found", headers.len()));

            // Add enrichment info if available
            if let Some(ref files) = self.library_files
                && (!files.documentation.is_empty()
                    || !files.examples.is_empty()
                    || !files.tests.is_empty())
            {
                output_lines.push(format!(
                    "📚 Enrichment: {} docs, {} examples, {} tests",
                    files.documentation.len(),
                    files.examples.len(),
                    files.tests.len()
                ));
            }

            // Add dependency info
            let include_count = self.config.include_dirs.len();
            let lib_path_count = self.config.lib_paths.len();
            let link_lib_count = self.config.link_libs.len();

            if include_count > 0 || lib_path_count > 0 || link_lib_count > 0 {
                output_lines.push(String::new()); // Blank line
                output_lines.push("🔗 Dependencies Configured:".to_string());

                if include_count > 0 {
                    output_lines.push(format!("  • {} include path(s)", include_count));
                    for path in &self.config.include_dirs {
                        output_lines.push(format!("    - {}", path.display()));
                    }
                }

                if lib_path_count > 0 {
                    output_lines.push(format!("  • {} library path(s)", lib_path_count));
                    for path in &self.config.lib_paths {
                        output_lines.push(format!("    - {}", path.display()));
                    }
                }

                if link_lib_count > 0 {
                    output_lines.push(format!("  • {} link librar(ies)", link_lib_count));
                    for lib in &self.config.link_libs {
                        output_lines.push(format!("    - {}", lib));
                    }
                }
            }

            let output = PhaseOutput {
                phase: GenerationPhase::Discovery,
                timestamp: chrono::Utc::now(),
                status: ExecutionStatus::Success,
                output: output_lines.join("\n"),
                errors: vec![],
                warnings: vec![],
                metrics,
                duration_ms: discovery_start.elapsed().as_millis() as u64,
            };
            dashboard.record_phase_output(GenerationPhase::Discovery, output);

            // Send progress update
            dashboard.send_progress_update(
                GenerationPhase::Discovery,
                vec![],
                vec![
                    "Generation".to_string(),
                    "Validation".to_string(),
                    "Analysis".to_string(),
                    "Enrichment".to_string(),
                    "Refinement".to_string(),
                ],
                15,
            );
        }

        // Pause for review if dashboard is active
        if let Some(ref dashboard) = self.dashboard {
            dashboard.pause_for_phase_review(GenerationPhase::Discovery);
        }

        // Phase 2: FFI Generation
        let ffi_start = std::time::Instant::now();
        self.phase_ffi_generation(&headers, &lib_name, &source_path)?;

        // Record phase output
        if let Some(ref dashboard) = self.dashboard {
            let ffi_info = self.ffi_info.as_ref().expect("FFI info not generated");
            let function_count = ffi_info.functions.len();
            let type_count = ffi_info.types.len();

            let mut metrics = std::collections::HashMap::new();
            metrics.insert("library_name".to_string(), serde_json::json!(lib_name));
            metrics.insert(
                "function_count".to_string(),
                serde_json::json!(function_count),
            );
            metrics.insert("type_count".to_string(), serde_json::json!(type_count));

            let mut output_lines = vec![];
            output_lines.push(format!("🔧 Generated FFI bindings for {}", lib_name));
            output_lines.push(String::new());
            output_lines.push("📊 Statistics:".to_string());
            output_lines.push(format!("  • Functions: {}", function_count));
            output_lines.push(format!("  • Types: {}", type_count));
            output_lines.push(String::new());
            output_lines.push("✓ Bindings successfully generated and parsed".to_string());

            let output = PhaseOutput {
                phase: GenerationPhase::GenerationSys,
                timestamp: chrono::Utc::now(),
                status: ExecutionStatus::Success,
                output: output_lines.join("\n"),
                errors: vec![],
                warnings: vec![],
                metrics,
                duration_ms: ffi_start.elapsed().as_millis() as u64,
            };
            dashboard.record_phase_output(GenerationPhase::GenerationSys, output);

            // Send progress update
            dashboard.send_progress_update(
                GenerationPhase::GenerationSys,
                vec!["Discovery".to_string(), "Generation".to_string()],
                vec![
                    "Validation".to_string(),
                    "Analysis".to_string(),
                    "Enrichment".to_string(),
                    "Refinement".to_string(),
                ],
                30,
            );
        }

        // Pause for review if dashboard is active
        if let Some(ref dashboard) = self.dashboard {
            dashboard.pause_for_phase_review(GenerationPhase::GenerationSys);
        }

        // Phase 3: Pattern Analysis
        let pattern_start = std::time::Instant::now();
        self.phase_pattern_analysis()?;

        // Record phase output
        if let Some(ref dashboard) = self.dashboard {
            let analysis = self.analysis.as_ref().expect("Analysis not completed");
            let handle_count = analysis.raii_patterns.handle_types.len();
            let lifecycle_count = analysis.raii_patterns.lifecycle_pairs.len();

            let mut metrics = std::collections::HashMap::new();
            metrics.insert("patterns_analyzed".to_string(), serde_json::json!(true));
            metrics.insert("handle_types".to_string(), serde_json::json!(handle_count));
            metrics.insert(
                "lifecycle_pairs".to_string(),
                serde_json::json!(lifecycle_count),
            );

            let mut output_lines = vec![];
            output_lines.push("🔍 Pattern Analysis Complete".to_string());
            output_lines.push(String::new());
            output_lines.push("📦 RAII Patterns Detected:".to_string());
            output_lines.push(format!("  • Handle types: {}", handle_count));
            output_lines.push(format!("  • Lifecycle pairs: {}", lifecycle_count));

            if handle_count > 0 {
                output_lines.push(String::new());
                output_lines.push("🎯 Identified handle types:".to_string());
                for handle in &analysis.raii_patterns.handle_types {
                    output_lines.push(format!("  • {}", handle.name));
                }
            }

            if lifecycle_count > 0 {
                output_lines.push(String::new());
                output_lines.push("🔄 Lifecycle patterns:".to_string());
                for pair in &analysis.raii_patterns.lifecycle_pairs {
                    output_lines.push(format!("  • {} / {}", pair.create_fn, pair.destroy_fn));
                }
            }

            let output = PhaseOutput {
                phase: GenerationPhase::GenerationSys,
                timestamp: chrono::Utc::now(),
                status: ExecutionStatus::Success,
                output: output_lines.join("\n"),
                errors: vec![],
                warnings: vec![],
                metrics,
                duration_ms: pattern_start.elapsed().as_millis() as u64,
            };
            dashboard.record_phase_output(GenerationPhase::GenerationSys, output);

            // Send progress update
            dashboard.send_progress_update(
                GenerationPhase::GenerationSys,
                vec![
                    "Discovery".to_string(),
                    "Generation".to_string(),
                    "Validation".to_string(),
                ],
                vec![
                    "Analysis".to_string(),
                    "Enrichment".to_string(),
                    "Refinement".to_string(),
                ],
                45,
            );
        }

        // Pause for review if dashboard is active
        if let Some(ref dashboard) = self.dashboard {
            dashboard.pause_for_phase_review(GenerationPhase::GenerationSys);
        }

        // Phase 3.25: Async LLM Analysis (parameter and documentation - Required)
        self.phase_async_llm_analysis()?;

        // Phase 3.5: Context Enrichment
        let enrichment_start = std::time::Instant::now();
        self.phase_context_enrichment()?;

        // Record phase output
        if let Some(ref dashboard) = self.dashboard {
            let metrics = std::collections::HashMap::new();

            let output = PhaseOutput {
                phase: GenerationPhase::GenerationSafe,
                timestamp: chrono::Utc::now(),
                status: ExecutionStatus::Success,
                output: "Enriched code context with documentation and metadata".to_string(),
                errors: vec![],
                warnings: vec![],
                metrics,
                duration_ms: enrichment_start.elapsed().as_millis() as u64,
            };
            dashboard.record_phase_output(GenerationPhase::GenerationSafe, output);
        }

        // Pause for review if dashboard is active
        if let Some(ref dashboard) = self.dashboard {
            dashboard.pause_for_phase_review(GenerationPhase::GenerationSafe);
        }

        // Phase 3.6: Database Contribution (Automatic)
        self.phase_database_contribution(&lib_name)?;

        // Phase 3.75: Enrich FFI Bindings (add Rust-style aliases)
        self.phase_binding_enrichment()?;

        // Phase 4: Code Generation
        self.phase_code_generation(&lib_name)?;

        // Pause for review if dashboard is active
        if let Some(ref dashboard) = self.dashboard {
            dashboard.pause_for_phase_review(GenerationPhase::GenerationSys);
        }

        // Phase 5: LLM Enhancement (Required)
        let llm_start = std::time::Instant::now();
        self.phase_llm_enhancement()?;

        // Record phase output
        if let Some(ref dashboard) = self.dashboard {
            let metrics = std::collections::HashMap::new();

            let output = PhaseOutput {
                phase: GenerationPhase::GenerationSafe,
                timestamp: chrono::Utc::now(),
                status: ExecutionStatus::Success,
                output: "Applied LLM enhancements to generated code".to_string(),
                errors: vec![],
                warnings: vec![],
                metrics,
                duration_ms: llm_start.elapsed().as_millis() as u64,
            };
            dashboard.record_phase_output(GenerationPhase::GenerationSafe, output);
        }

        // Pause for review if dashboard is active
        if let Some(ref dashboard) = self.dashboard {
            dashboard.pause_for_phase_review(GenerationPhase::GenerationSafe);
        }

        // Phase 6: Interactive Clarification (optional)
        if self.config.interactive {
            self.phase_interactive()?;
        }

        // Phase 7: Output Generation
        let output_start = std::time::Instant::now();
        self.phase_output(&lib_name)?;

        // Record phase output
        if let Some(ref dashboard) = self.dashboard {
            let mut metrics = std::collections::HashMap::new();
            metrics.insert("library_name".to_string(), serde_json::json!(lib_name));
            metrics.insert(
                "output_path".to_string(),
                serde_json::json!(self.config.output_path.display().to_string()),
            );

            let output = PhaseOutput {
                phase: GenerationPhase::ValidationSafe,
                timestamp: chrono::Utc::now(),
                status: ExecutionStatus::Success,
                output: format!(
                    "Generated wrapper crate for '{}' at {}",
                    lib_name,
                    self.config.output_path.display()
                ),
                errors: vec![],
                warnings: vec![],
                metrics,
                duration_ms: output_start.elapsed().as_millis() as u64,
            };
            dashboard.record_phase_output(GenerationPhase::ValidationSafe, output);
        }

        // Pause for review if dashboard is active
        if let Some(ref dashboard) = self.dashboard {
            dashboard.pause_for_phase_review(GenerationPhase::ValidationSafe);
        }

        // Phase 8: Validation
        self.phase_validation()?;

        // Phase 9: Cleanup (if we installed Ollama portably)
        self.phase_cleanup()?;

        println!("\n🎉 Done! Your safe Rust wrapper is ready.");
        println!("   Location: {}", self.config.output_path.display());
        println!("\nNext steps:");
        println!("   cd {}", self.config.output_path.display());
        println!("   cargo doc --open");

        Ok(())
    }

    fn phase_discovery(&mut self) -> Result<(Vec<std::path::PathBuf>, String, std::path::PathBuf)> {
        info_span!("Phase 1: Discovering library").in_scope(|| {
            // Prepare source (download/extract if needed)
            let prepared_source = sources::prepare_source(&self.config.source)?;
            info!("✓ Source prepared: {}", prepared_source.path().display());

            // Remember prepared source path for later phases (e.g., bundling)
            self.prepared_source = Some(prepared_source.path().to_path_buf());

            let discovery_result = discovery::discover(&prepared_source.path().to_path_buf())?;
            info!("✓ Found {} header files", discovery_result.headers.len());

            // Enrich context with documentation, examples, and tests
            let library_files = if let Some(first_header) = discovery_result.headers.first() {
                let files = enrichment::discover_library_files(first_header);
                info!(
                    "✓ Enrichment: {} docs, {} examples, {} tests",
                    files.documentation.len(),
                    files.examples.len(),
                    files.tests.len()
                );
                Some(files)
            } else {
                None
            };

            let lib_name = if let Some(name) = &self.config.lib_name {
                name.clone()
            } else {
                discovery_result.library_name.clone()
            };
            info!("✓ Detected library: {}", lib_name);

            // Store enrichment data
            self.library_files = library_files;

            // Auto-detect dependencies
            let dependencies = dependency_detection::detect_dependencies(
                &lib_name,
                &discovery_result.headers,
                &prepared_source.path().to_path_buf(),
            )?;

            if !dependencies.is_empty() {
                info!("✓ Auto-detected {} dependencies", dependencies.len());

                // Add detected include paths to configuration
                for dep in &dependencies {
                    for include_path in &dep.include_paths {
                        if !self.config.include_dirs.contains(include_path) {
                            info!(
                                "Adding auto-detected include path: {}",
                                include_path.display()
                            );
                            self.config.include_dirs.push(include_path.clone());
                        }
                    }

                    // Add detected library paths
                    for lib_path in &dep.lib_paths {
                        if !self.config.lib_paths.contains(lib_path) {
                            info!("Adding auto-detected library path: {}", lib_path.display());
                            self.config.lib_paths.push(lib_path.clone());
                        }
                    }

                    // Add detected link libraries
                    for link_lib in &dep.link_libs {
                        if !self.config.link_libs.contains(link_lib) {
                            info!("Adding auto-detected link library: {}", link_lib);
                            self.config.link_libs.push(link_lib.clone());
                        }
                    }
                }
            }

            Ok((
                discovery_result.headers,
                lib_name,
                prepared_source.path().to_path_buf(),
            ))
        })
    }

    fn phase_ffi_generation(
        &mut self,
        headers: &[std::path::PathBuf],
        lib_name: &str,
        source_path: &std::path::Path,
    ) -> Result<()> {
        info_span!("Phase 2: Running bindgen").in_scope(|| {
            let (ffi_info, bindings_code) = ffi::generate_and_parse_ffi(
                headers,
                lib_name,
                source_path,
                self.config.bindgen_timeout_secs,
                &self.config.include_dirs,
                &self.config.lib_paths,
            )?;

            let function_count = ffi_info.functions.len();
            let type_count = ffi_info.types.len();

            self.ffi_info = Some(ffi_info);
            self.ffi_bindings_code = Some(bindings_code.clone());

            info!(
                "✓ Generated FFI bindings ({} functions, {} types)",
                function_count, type_count
            );

            // Validate ABI if enabled
            self.phase_abi_validation(&bindings_code)?;

            Ok(())
        })
    }

    fn phase_abi_validation(&self, bindings_code: &str) -> Result<()> {
        info_span!("Phase 2.5: Validating ABI compatibility").in_scope(|| {
            // Parse FFI bindings for validation
            match abi_validator::parse_ffi_bindings_from_str(bindings_code) {
                Ok(structs) => {
                    info!(
                        "✓ Found {} FFI struct definitions for validation",
                        structs.len()
                    );

                    // Get validation warnings
                    let warnings = abi_validator::get_abi_warnings(&structs);
                    if !warnings.is_empty() {
                        for warning in warnings {
                            info!("   {}", warning);
                        }
                    }
                }
                Err(e) => {
                    warn!("⚠️  Could not parse FFI bindings for validation: {}", e);
                    // Don't fail generation if validation fails
                }
            }

            Ok(())
        })
    }

    fn phase_pattern_analysis(&mut self) -> Result<()> {
        info_span!("Phase 3: Analyzing patterns").in_scope(|| {
            let ffi_info = self.ffi_info.as_ref().expect("FFI info not generated");
            let analysis = analyzer::analyze_ffi(ffi_info)?;

            let handle_count = analysis.raii_patterns.handle_types.len();
            let lifecycle_count = analysis.raii_patterns.lifecycle_pairs.len();

            self.analysis = Some(analysis);

            info!(
                "✓ Found {} handle types, {} lifecycle pairs",
                handle_count, lifecycle_count
            );
            Ok(())
        })
    }

    fn phase_async_llm_analysis(&mut self) -> Result<()> {
        info_span!("Phase 3.25: Running async LLM analyzers").in_scope(|| {
            let ffi_info = self.ffi_info.as_ref().expect("FFI info not generated");
            let analysis = self.analysis.as_mut().expect("Analysis not completed");

            // Run async analysis in a blocking context
            let runtime = tokio::runtime::Runtime::new()?;
            runtime.block_on(async { analyzer::analyze_ffi_async(ffi_info, analysis).await })?;

            // Log results
            if let Some(param_analysis) = &analysis.parameter_analysis {
                info!(
                    "✓ Parameter analysis: {} functions analyzed",
                    param_analysis.function_analysis.len()
                );
            }
            if let Some(doc_analysis) = &analysis.enhanced_docs {
                info!(
                    "✓ Documentation enhancement: {} function docs, {} type docs",
                    doc_analysis.function_docs.len(),
                    doc_analysis.type_docs.len()
                );
            }

            Ok(())
        })
    }

    fn phase_context_enrichment(&mut self) -> Result<()> {
        info_span!("Phase 3.5: Building enriched context").in_scope(|| {
            let mut context = ffi_analysis::EnhancedContext::new();

            // Get the source directory from config
            let source_path = std::path::PathBuf::from(&self.config.source);
            let library_root = if source_path.is_dir() {
                source_path.clone()
            } else if let Some(parent) = source_path.parent() {
                parent.to_path_buf()
            } else {
                std::path::PathBuf::from(".")
            };

            info!(
                "Discovering documentation and examples in {:?}",
                library_root
            );

            // 1. Discover documentation files, examples, and tests
            let library_files = enrichment::discover_library_files(&library_root);
            info!(
                "Found {} documentation files, {} examples, {} tests",
                library_files.documentation.len(),
                library_files.examples.len(),
                library_files.tests.len()
            );

            // 1.5: Fetch web documentation if enabled
            // The searches are built from the library name, so there is nothing to
            // look for without one
            if self.config.fetch_docs
                && let Some(lib_name) = self.config.lib_name.as_deref()
            {
                use crate::discovery::doc_fetcher::DocumentationFetcher;
                info!("Fetching documentation from library websites...");

                // Build search queries for documentation
                let doc_urls = vec![
                    format!(
                        "https://github.com/search?q={} documentation&type=repositories",
                        lib_name
                    ),
                    format!("https://github.com/search?q={} wiki&type=wikis", lib_name),
                ];

                let fetcher = DocumentationFetcher::new();
                match fetcher.fetch_documentation(&doc_urls) {
                    Ok(docs) if !docs.is_empty() => {
                        info!("✓ Fetched {} documentation pages", docs.len());
                        // TODO: Parse and integrate fetched docs into context
                        // For now, just log that we fetched them
                        for doc in &docs {
                            info!("   - {} ({} chars)", doc.url, doc.content.len());
                        }
                    }
                    Ok(_) => {
                        info!("No documentation fetched from web");
                    }
                    Err(e) => {
                        warn!("Failed to fetch web documentation: {}", e);
                    }
                }
            }

            // 2. Parse header comments from all header files
            info!("Parsing header comments from FFI functions");
            let ffi_info = self.ffi_info.as_ref().expect("FFI info not generated");

            // Create header parser
            let header_parser = match enrichment::HeaderCommentParser::new() {
                Ok(parser) => parser,
                Err(e) => {
                    warn!("Failed to create header parser: {}", e);
                    // Continue without header parsing but with basic contexts
                    for func in &ffi_info.functions {
                        let func_ctx = ffi_analysis::FunctionContext::new(func.name.clone());
                        context.add_function(func_ctx);
                    }
                    self.enriched_context = Some(context);
                    info!(
                        "✓ Enriched context ready: {} functions with basic contexts",
                        ffi_info.functions.len()
                    );
                    return Ok(());
                }
            };

            // Parse comments from discovered header files
            let mut all_comments = Vec::new();
            for header_path in &self.config.headers {
                match header_parser.parse_header_file(header_path) {
                    Ok(comments) => {
                        info!("Parsed {} comments from {:?}", comments.len(), header_path);
                        all_comments.extend(comments);
                    }
                    Err(e) => {
                        warn!("Failed to parse header {:?}: {}", header_path, e);
                    }
                }
            }

            // Create function contexts from parsed comments
            for comment in all_comments {
                let func_ctx = ffi_analysis::FunctionContext::from_header_comment(
                    comment.function_name.clone(),
                    &comment,
                );
                context.add_function(func_ctx);
            }

            // For functions without comments, create basic contexts
            for func in &ffi_info.functions {
                if !context.functions.contains_key(&func.name) {
                    let func_ctx = ffi_analysis::FunctionContext::new(func.name.clone());
                    context.add_function(func_ctx);
                }
            }

            // 3. Run analyzers on each function context
            info!(
                "Running semantic analyzers on {} functions",
                context.functions.len()
            );

            // Thread safety analysis
            context.analyze_all_thread_safety();

            // Analyze each function with all remaining analyzers
            let func_names: Vec<String> = context.functions.keys().cloned().collect();
            for func_name in &func_names {
                if let Some(func_ctx) = context.functions.get_mut(func_name) {
                    // Run each analyzer (these analyze the documentation text)
                    func_ctx.analyze_ownership(&mut context.ownership_analyzer);
                    func_ctx.analyze_preconditions(&mut context.precondition_analyzer);
                    func_ctx.analyze_error_semantics(&mut context.error_semantics_analyzer);
                    func_ctx.analyze_callbacks(&mut context.callback_analyzer);
                    func_ctx.analyze_api_sequences(&mut context.api_sequence_analyzer);
                    func_ctx.analyze_resource_limits(&mut context.resource_limits_analyzer);
                    func_ctx.analyze_semantic_grouping(&mut context.semantic_grouping_analyzer);
                    func_ctx.analyze_global_state(&mut context.global_state_analyzer);
                    func_ctx.analyze_numeric_constraints(&mut context.numeric_constraints_analyzer);
                    func_ctx.analyze_performance(&mut context.performance_analyzer);

                    // Anti-pattern detection needs full doc text
                    if let Some(desc) = &func_ctx.description {
                        let pitfalls = context.anti_pattern_analyzer.analyze(func_name, desc, None);
                        func_ctx.pitfalls = Some(pitfalls);
                    }
                }
            }

            // 4. Parse changelog if available
            for doc_file in &library_files.documentation {
                if doc_file
                    .path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| {
                        let lower = n.to_lowercase();
                        lower.contains("changelog") || lower.contains("changes")
                    })
                    .unwrap_or(false)
                    && let Ok(content) = std::fs::read_to_string(&doc_file.path)
                {
                    info!("Parsing changelog: {:?}", doc_file.path);
                    context
                        .parse_changelog(doc_file.path.to_str().unwrap_or("CHANGELOG"), &content);
                    context.apply_deprecations();
                }
            }

            let enriched_count = context
                .functions
                .values()
                .filter(|ctx| {
                    ctx.description.is_some()
                        || ctx.thread_safety.is_some()
                        || ctx.ownership.is_some()
                        || ctx.preconditions.is_some()
                })
                .count();

            // Preserve a copy of the enriched context for later stages (FFI enricher,
            // external doc generation, etc.). We clone only the function contexts and
            // changelog entries so the heavy analyzer instances remain owned by
            // `context` while allowing both `analysis` and `self.enriched_context` to
            // access the semantic data they need.
            let mut preserved = ffi_analysis::EnhancedContext::new();
            preserved.functions = context.functions.clone();
            // TODO: Re-enable when changelog support is restored
            // #[allow(deprecated)]
            // {
            //     preserved.changelog_entries = context.changelog_entries.clone();
            // }
            self.enriched_context = Some(preserved);

            // MERGE enriched context into analysis result (move ownership)
            if let Some(analysis) = &mut self.analysis {
                analysis.function_contexts = context.functions;

                // TODO: Re-enable when changelog support is restored
                // Use new changelog analysis function
                // ffi_analysis::analyzer::add_changelog_analysis(analysis, context.changelog_entries);
                info!("✓ Merged enriched context into analysis result");
            }

            info!(
                "✓ Enriched context ready: {} functions analyzed, {} with semantic data",
                ffi_info.functions.len(),
                enriched_count
            );
            Ok(())
        })
    }

    fn phase_database_contribution(&mut self, lib_name: &str) -> Result<()> {
        // Skip if user disabled auto-contribution
        if !self.config.auto_contribute_to_db {
            info!("Database auto-contribution disabled by user");
            return Ok(());
        }

        info_span!("Phase 3.6: Contributing to database").in_scope(|| {
            // Load the library database
            let db_path = self.config.cache_dir.join("library_db.json");
            let library_db = match library_db::LibraryDb::load_from_file(&db_path) {
                Ok(db) => db,
                Err(e) => {
                    warn!(
                        "Could not load library database: {}, starting with empty database",
                        e
                    );
                    library_db::LibraryDb::new()
                }
            };

            // Collect discovered information
            let ffi_info = self.ffi_info.as_ref().expect("FFI info not generated");
            let discovered_symbols: Vec<String> =
                ffi_info.functions.iter().map(|f| f.name.clone()).collect();

            // Try to get description from enriched context
            let discovered_description = self
                .enriched_context
                .as_ref()
                .and_then(|ctx| ctx.functions.values().find_map(|f| f.description.clone()));

            // Try to get homepage from enriched context or discovery
            let discovered_homepage = None; // TODO: Extract from documentation

            // Check if we have new information
            match database_contribution::find_new_information(
                lib_name,
                &discovered_symbols,
                discovered_description,
                discovered_homepage,
                &library_db,
            ) {
                Some(new_entry) => {
                    info!("✓ Discovered new information about {}", lib_name);

                    // Attempt to submit contribution
                    match database_contribution::submit_contribution(&new_entry, &library_db) {
                        Ok(Some(pr_url)) => {
                            info!("🎉 Automatically contributed to library database!");
                            info!("   Pull request: {}", pr_url);
                        }
                        Ok(None) => {
                            info!("💡 No GitHub token found - contribution skipped");
                            info!("   Set GITHUB_TOKEN to enable automatic contributions");
                        }
                        Err(e) => {
                            warn!("Failed to submit contribution: {}", e);
                        }
                    }
                }
                None => {
                    info!("No new information to contribute for {}", lib_name);
                }
            }

            Ok(())
        })
    }

    fn phase_binding_enrichment(&mut self) -> Result<()> {
        info_span!("Phase 3.75: Enriching FFI bindings").in_scope(|| {
            let raw_bindings = self
                .ffi_bindings_code
                .as_ref()
                .expect("FFI bindings not generated");
            let ffi_info = self.ffi_info.as_ref().expect("FFI info not generated");

            let enriched_bindings = if let Some(enriched_ctx) = &self.enriched_context {
                match ffi::enricher::enrich_ffi_bindings(raw_bindings, ffi_info, enriched_ctx) {
                    Ok(enriched) => {
                        info!("✓ Added Rust-style name aliases to FFI bindings");
                        eprintln!(
                            "DEBUG (phase_binding_enrichment): Received {} bytes from enricher",
                            enriched.len()
                        );
                        enriched
                    }
                    Err(e) => {
                        warn!("Failed to enrich FFI bindings: {}, using raw bindings", e);
                        raw_bindings.clone()
                    }
                }
            } else {
                info!("No enriched context available, using raw bindings");
                raw_bindings.clone()
            };

            eprintln!(
                "DEBUG (phase_binding_enrichment): Saving {} bytes to self.ffi_bindings_code",
                enriched_bindings.len()
            );
            self.ffi_bindings_code = Some(enriched_bindings);
            Ok(())
        })
    }

    fn phase_code_generation(&mut self, lib_name: &str) -> Result<()> {
        info_span!("Phase 4: Generating safe wrappers").in_scope(|| {
            let ffi_info = self.ffi_info.as_ref().expect("FFI info not generated");
            let analysis = self.analysis.as_ref().expect("Analysis not performed");

            let mut generated = generator::generate_code(
                ffi_info,
                analysis,
                lib_name,
                None, // TODO: pass actual enhancements when CodeEnhancements is migrated
                self.config.ignore_runtime_tests,
            )?;

            // Generate traits if enabled
            if self.config.generate_traits {
                use crate::generator::traits::TraitGenerator;
                info!("Generating traits from FFI patterns...");

                let mut trait_gen = TraitGenerator::new();
                trait_gen.analyze(ffi_info)?;
                let trait_code = trait_gen.generate_traits();

                // Append trait code to the generated lib.rs
                if !trait_code.is_empty() {
                    generated.lib_rs.push_str("\n\n// Auto-generated traits\n");
                    generated.lib_rs.push_str(&trait_code);
                    info!("✓ Generated {} bytes of trait code", trait_code.len());
                }
            }

            // Generate runtime loader if enabled
            if self.config.runtime_loading {
                use crate::discovery::runtime_loading::{RuntimeLoaderGenerator, RuntimeLoadingConfig};
                info!("Generating runtime dynamic loader...");

                // Build list of required symbols (all functions)
                let required_symbols: Vec<String> = ffi_info.functions
                    .iter()
                    .map(|f| f.name.clone())
                    .collect();

                // Try to get version from database
                let db = database::LibraryDatabase::load_embedded()?;
                let expected_version = db.find_by_name(lib_name)
                    .and_then(|entry| entry.version.clone());

                let loader_config = RuntimeLoadingConfig {
                    library_name: lib_name.to_string(),
                    expected_version,
                    required_symbols,
                    require_consent: true,
                    offline_mode: false,
                    search_paths: Vec::new(),
                };

                let loader_gen = RuntimeLoaderGenerator::new(loader_config);
                let loader_code = loader_gen.generate_loader()?;

                // Add loader module to lib.rs
                if !loader_code.is_empty() {
                    generated.lib_rs.push_str("\n\n// Runtime dynamic loader\n");
                    generated.lib_rs.push_str(&loader_code);
                    info!("✓ Generated {} bytes of runtime loader code", loader_code.len());
                }
            }

            // Generate benchmarks if enabled
            if self.config.benchmark {
                use crate::generator::benchmarks::generate_benchmarks;
                info!("Generating criterion benchmarks...");

                let benchmark_code = generate_benchmarks(ffi_info, lib_name);

                // Store benchmarks to be written as benches/performance.rs
                // For now, just log the generation
                if !benchmark_code.is_empty() {
                    // TODO: Add benchmarks field to GeneratedCode struct
                    info!("✓ Generated {} bytes of benchmark code", benchmark_code.len());
                    info!("   (Benchmark output integration pending - needs GeneratedCode.benchmarks field)");
                }
            }

            // Populate GeneratedCode.ffi_bindings with the raw bindgen output
            // produced earlier in Phase 2 so the writer can emit
            // `src/ffi_bindings.rs`.
            if let Some(bindings) = &self.ffi_bindings_code {
                eprintln!("DEBUG (phase_code_generation): Copying {} bytes from self.ffi_bindings_code to generated.ffi_bindings", bindings.len());
                generated.ffi_bindings = bindings.clone();
                eprintln!("DEBUG (phase_code_generation): generated.ffi_bindings is now {} bytes", generated.ffi_bindings.len());
            }

            self.generated_code = Some(generated);

            info!("✓ Created safe Rust wrappers");
            Ok(())
        })
    }

    fn phase_llm_enhancement(&mut self) -> Result<()> {
        let _span = info_span!("Phase 5: Enhancing with LLM").entered();

        if self.config.no_llm {
            info!("--no-llm set, skipping LLM enhancement");
            return Ok(());
        }

        // Check if Ollama is available
        if !llm::is_ollama_available() {
            info!("⚠ Ollama not detected, skipping LLM enhancement");
            info!("   Install Ollama from https://ollama.ai to enable this feature");
            return Ok(());
        }

        // Create enhancement storage
        let mut enhancements = llm::CodeEnhancements::new();

        // Create documentation enhancer (with custom URL if portable install)
        let enhancer = if let Some(ref installer) = self.ollama_installer {
            let base_url = installer.ollama_host();
            match llm::docs::DocsEnhancer::with_base_url(
                self.config.llm_model.clone(),
                &base_url,
                Some(self.config.cache_dir.clone()),
            ) {
                Ok(e) => e,
                Err(e) => {
                    info!("⚠ Failed to create LLM client: {}", e);
                    return Ok(());
                }
            }
        } else {
            match llm::docs::DocsEnhancer::new(
                self.config.llm_model.clone(),
                Some(self.config.cache_dir.clone()),
            ) {
                Ok(e) => e,
                Err(e) => {
                    info!("⚠ Failed to create LLM client: {}", e);
                    return Ok(());
                }
            }
        };

        let mut enhanced_count = 0;

        // Enhance error messages
        if let Some(analysis) = &self.analysis
            && let Some(error_enum) = analysis.error_patterns.error_enums.first()
        {
            // Enhancing error messages
            for variant in &error_enum.error_variants {
                if let Ok(Some(message)) = enhancer.enhance_error_message(variant, &error_enum.name)
                {
                    info!("Enhanced error message for {}: {}", variant, message);
                    enhancements.add_error_message(variant.clone(), message);
                    enhanced_count += 1;
                }
            }
        }

        // Enhance function documentation
        if let Some(ffi_info) = &self.ffi_info {
            // Enhancing function documentation
            let sample_funcs: Vec<_> = ffi_info
                .functions
                .iter()
                .take(5) // Sample first 5 functions to avoid too many LLM calls
                .collect();

            for func in sample_funcs {
                let signature = format!(
                    "{}({}) -> {}",
                    func.name,
                    func.params
                        .iter()
                        .map(|p| format!("{}: {}", p.name, p.ty))
                        .collect::<Vec<_>>()
                        .join(", "),
                    func.return_type
                );

                let context = format!(
                    "C FFI function from {} library",
                    self.config.lib_name.as_deref().unwrap_or("unknown")
                );

                if let Ok(Some(enhanced_docs)) =
                    enhancer.enhance_function_docs(&func.name, &signature, &context)
                {
                    info!("Enhanced docs for {}: {}", func.name, enhanced_docs);
                    enhancements.add_function_docs(func.name.clone(), enhanced_docs);
                    enhanced_count += 1;
                }
            }
        }

        // Suggest better naming for C-style functions
        if let Some(ffi_info) = &self.ffi_info {
            // Suggesting idiomatic names
            let sample_funcs: Vec<_> = ffi_info
                .functions
                .iter()
                .filter(|f| f.name.contains('_')) // C-style names with underscores
                .take(3)
                .collect();

            for func in sample_funcs {
                let context = format!(
                    "C FFI function from {} library: {}",
                    self.config.lib_name.as_deref().unwrap_or("unknown"),
                    func.name
                );

                if let Ok(Some(suggestions)) =
                    enhancer.suggest_names(&func.name, &context, "function")
                {
                    info!("Naming suggestions for {}: {:?}", func.name, suggestions);
                    // Store the first suggestion as the preferred name
                    if let Some(first_suggestion) = suggestions.first() {
                        enhancements.add_function_name(func.name.clone(), first_suggestion.clone());
                    }
                    enhanced_count += 1;
                }
            }
        }

        info!(
            "✓ LLM enhancement complete ({} items enhanced)",
            enhanced_count
        );

        // Store the enhancements for use in code generation
        self.llm_enhancements = Some(enhancements);

        Ok(())
    }

    fn phase_interactive(&mut self) -> Result<()> {
        // Use println instead of tracing to avoid interference with indicatif spinners
        println!("Phase 6: Clarifying ambiguities");
        std::io::Write::flush(&mut std::io::stdout())?;

        // Check if we have analysis results with RAII patterns
        if let Some(analysis) = &self.analysis {
            // Check if there are low-confidence patterns that need clarification
            let has_low_confidence = analysis
                .raii_patterns
                .lifecycle_pairs
                .iter()
                .any(|pair| pair.confidence < 0.7);

            if has_low_confidence {
                println!("⚠ Low-confidence patterns detected, requesting clarification...");
                std::io::Write::flush(&mut std::io::stdout())?;

                // Request user clarification
                let clarifications = interactive::clarify_patterns(&analysis.raii_patterns)?;

                let confirmed_count = clarifications.confirmed_pairs.len();

                // Update analysis with confirmed pairs
                if let Some(mut_analysis) = &mut self.analysis {
                    mut_analysis.raii_patterns.lifecycle_pairs = clarifications.confirmed_pairs;
                }

                println!(
                    "✓ Clarification complete ({} pairs confirmed)",
                    confirmed_count
                );
                std::io::Write::flush(&mut std::io::stdout())?;
            } else {
                println!("ℹ No ambiguities detected");
                std::io::Write::flush(&mut std::io::stdout())?;
            }
        } else {
            println!("ℹ No analysis available for clarification");
            std::io::Write::flush(&mut std::io::stdout())?;
        }

        Ok(())
    }

    fn phase_output(&self, lib_name: &str) -> Result<()> {
        // Use println to avoid indicatif spinner interference
        println!(
            "Phase 7: Writing output (path: {})",
            self.config.output_path.display()
        );
        std::io::Write::flush(&mut std::io::stdout())?;

        let generated = self.generated_code.as_ref().expect("Code not generated");
        let enriched_bindings = self
            .ffi_bindings_code
            .as_ref()
            .expect("FFI bindings not generated");
        eprintln!(
            "DEBUG (phase_output): Retrieved {} bytes from self.ffi_bindings_code",
            enriched_bindings.len()
        );
        eprintln!(
            "DEBUG (phase_output): Last 200 chars: {:?}",
            enriched_bindings
                .chars()
                .rev()
                .take(200)
                .collect::<String>()
                .chars()
                .rev()
                .collect::<String>()
        );
        let ffi_info = self.ffi_info.as_ref().expect("FFI info not generated");

        // If the user requested bundling, ensure the database allows redistribution
        if self.config.bundle_library {
            // Load embedded library DB and check redistributable flag
            let db = crate::database::LibraryDatabase::load_embedded()?;
            if let Some(entry) = db.find_by_name(lib_name) {
                if !entry.redistributable {
                    return Err(anyhow::anyhow!(
                        "Cannot bundle '{}' - license prohibits redistribution",
                        lib_name
                    ));
                }
            } else {
                return Err(anyhow::anyhow!(
                    "Cannot bundle '{}' - no license metadata found",
                    lib_name
                ));
            }

            // Attempt to locate local library files to include in the generated crate.
            // Search order: prepared source, configured lib paths, system paths, then DB direct-download sources.
            let mut found_files: Vec<std::path::PathBuf> = Vec::new();

            // Helper: platform-specific filename matcher
            fn matches_lib_name(filename: &str, lib_name: &str) -> bool {
                let low = filename.to_ascii_lowercase();
                let lname = lib_name.to_ascii_lowercase();
                if cfg!(target_os = "windows") {
                    return low.ends_with(".dll")
                        && (low.contains(&lname) || low.contains(&lname.to_string()));
                } else if cfg!(target_os = "linux") {
                    return (low.starts_with(&format!("lib{}", lname))
                        && (low.ends_with(".so") || low.ends_with(".a")))
                        || low.contains(&lname);
                } else if cfg!(target_os = "macos") {
                    return (low.starts_with(&format!("lib{}", lname))
                        && (low.ends_with(".dylib") || low.ends_with(".a")))
                        || low.contains(&lname);
                }
                false
            }

            // Candidate directories
            let mut candidate_dirs: Vec<std::path::PathBuf> = Vec::new();
            // prepared source
            if let Some(prep) = &self.prepared_source {
                candidate_dirs.push(prep.clone());
                candidate_dirs.push(prep.join("lib"));
                candidate_dirs.push(prep.join("bin"));
                candidate_dirs.push(prep.join("build").join("lib"));
            }
            // configured lib paths
            for p in &self.config.lib_paths {
                candidate_dirs.push(p.clone());
            }
            // system PATH (Windows) or typical lib dirs (Unix)
            if cfg!(target_os = "windows") {
                if let Ok(path_var) = std::env::var("PATH") {
                    for entry in path_var.split(';') {
                        if !entry.is_empty() {
                            candidate_dirs.push(std::path::PathBuf::from(entry));
                        }
                    }
                }
            } else {
                candidate_dirs.push(std::path::PathBuf::from("/usr/lib"));
                candidate_dirs.push(std::path::PathBuf::from("/usr/local/lib"));
                candidate_dirs.push(std::path::PathBuf::from("/lib"));
            }

            // Search candidate dirs
            for dir in candidate_dirs.iter() {
                if !dir.exists() || !dir.is_dir() {
                    continue;
                }
                if let Ok(entries) = std::fs::read_dir(dir) {
                    for ent in entries.flatten() {
                        let path = ent.path();
                        if path.is_file()
                            && let Some(fname) = path.file_name().and_then(|n| n.to_str())
                            && matches_lib_name(fname, lib_name)
                        {
                            found_files.push(path.clone());
                        }
                    }
                }
                if !found_files.is_empty() {
                    break;
                }
            }

            // If none found locally, try DB direct-download sources
            if found_files.is_empty()
                && let Some(entry) = db.find_by_name(lib_name)
            {
                let platform = crate::database::get_current_platform();
                if let Some(pinfo) = entry.platforms.get(&platform)
                    && let Some(sources) = &pinfo.sources
                {
                    for src in sources.iter() {
                        if src.source_type == crate::database::SourceType::DirectDownload {
                            if src.requires_account || src.requires_login {
                                continue;
                            }
                            if let Some(url) = &src.url {
                                // attempt download
                                match reqwest::blocking::get(url) {
                                    Ok(resp) => {
                                        if resp.status().is_success()
                                            && let Ok(bytes) = resp.bytes()
                                        {
                                            // verify checksum if provided
                                            use sha2::Digest;
                                            let mut hasher = sha2::Sha256::new();
                                            hasher.update(&bytes);
                                            let sum = hex::encode(hasher.finalize());
                                            if let Some(chk) = &src.checksum
                                                && chk.algorithm.eq_ignore_ascii_case("sha256")
                                                && sum != chk.value
                                            {
                                                warn!(
                                                    "Checksum mismatch for {}: {} != {}",
                                                    url, sum, chk.value
                                                );
                                                continue;
                                            }
                                            // save to bundled dir later
                                            // create a tempfile path in the output dir
                                            let fname = std::path::Path::new(&url)
                                                .file_name()
                                                .and_then(|n| n.to_str())
                                                .unwrap_or("downloaded_lib.bin");
                                            let tmp_path = std::env::temp_dir().join(fname);
                                            if std::fs::write(&tmp_path, &bytes).is_ok() {
                                                found_files.push(tmp_path);
                                                break;
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        warn!("Failed to download {}: {}", url, e);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // If still empty, fail the bundling request with guidance
            if found_files.is_empty() {
                return Err(anyhow::anyhow!(
                    "Bundling requested but no library files found for '{}'. Provide library files via --lib-path or ensure source contains binaries, or add a direct-download source in the library database.",
                    lib_name
                ));
            }

            // Copy discovered files into output_dir/bundled_libs
            let bundle_dir = self.config.output_path.join("bundled_libs");
            std::fs::create_dir_all(&bundle_dir)?;
            for f in &found_files {
                if let Some(fname) = f.file_name() {
                    let dest = bundle_dir.join(fname);
                    if &dest != f {
                        std::fs::copy(f, &dest)
                            .context(format!("Failed to copy {}", f.display()))?;
                    }
                }
            }
            println!(
                "✓ Bundled {} files into {}",
                found_files.len(),
                bundle_dir.display()
            );
        }

        eprintln!(
            "DEBUG (phase_output): About to call output_generated_code with {} bytes of ffi_bindings",
            enriched_bindings.len()
        );
        eprintln!(
            "DEBUG (phase_output): Last 200 chars before output_generated_code: {:?}",
            enriched_bindings
                .chars()
                .rev()
                .take(200)
                .collect::<String>()
                .chars()
                .rev()
                .collect::<String>()
        );

        let content = output::OutputContent {
            lib_rs: &generated.lib_rs,
            ffi_bindings: enriched_bindings,
            ffi_dynamic: &generated.ffi_dynamic_rs,
            tests: &generated.tests,
            runtime_tests: &generated.runtime_tests,
            functional_tests: &generated.functional_tests,
            loader: &generated.loader_rs,
            discovery_shared: &generated.discovery_shared_rs,
            discovery_install: &generated.discovery_install_rs,
            lib_name,
            dependencies: &ffi_info.dependencies,
        };

        output::output_generated_code(&self.config.output_path, &content, &self.config)?;

        println!("✓ Created Rust crate files");
        std::io::Write::flush(&mut std::io::stdout())?;
        Ok(())
    }

    fn phase_validation(&self) -> Result<()> {
        // Use println to avoid indicatif spinner interference
        println!("Phase 8: Validating");
        std::io::Write::flush(&mut std::io::stdout())?;

        // Skip validation in dry-run mode
        if self.config.dry_run {
            info!("DRY RUN: Skipping validation");
            return Ok(());
        }

        // Skip validation entirely in test mode (NO_BROWSER env var)
        // to avoid timeout issues and subprocess coordination problems
        if std::env::var("NO_BROWSER").is_ok() {
            info!("⏩ Skipping validation in test mode");
            return Ok(());
        }

        if !output::validator::is_cargo_available() {
            info!("⚠ cargo not available, skipping validation");
            return Ok(());
        }

        // Get the library name from the output directory
        let lib_name = self
            .config
            .output_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("generated");

        // Get initial dependencies from FFI info
        let ffi_info = self.ffi_info.as_ref().expect("FFI info not generated");
        let initial_deps = &ffi_info.dependencies;

        // Use iterative refinement system
        println!("→ Running iterative build validation...");
        std::io::Write::flush(&mut std::io::stdout())?;
        match output::validate_and_refine(
            &self.config.output_path,
            lib_name,
            initial_deps,
            true,  // enable_refinement
            false, // interactive (allow user prompts)
        ) {
            Ok(output::BuildResult::Success) => {
                println!("✓ Build validation... SUCCESS!");
                std::io::Write::flush(&mut std::io::stdout())?;

                // Optionally run tests on the generated crate
                // Skip test validation in CI/test environments (when NO_BROWSER is set)
                let skip_tests = std::env::var("NO_BROWSER").is_ok();
                if self.config.validate_tests && !skip_tests {
                    println!("→ Running tests on generated crate (cargo test --all-features)...");
                    std::io::Write::flush(&mut std::io::stdout())?;

                    match output::validator::run_tests(&self.config.output_path, true) {
                        Ok(true) => {
                            println!("✓ Tests passed");
                            std::io::Write::flush(&mut std::io::stdout())?;
                            Ok(())
                        }
                        Ok(false) => {
                            eprintln!("⚠ Tests failed for generated crate. See output above.");
                            Err(anyhow::anyhow!(
                                "Generated crate failed tests. Fix issues or disable test validation"
                            ))
                        }
                        Err(e) => {
                            warn!("Failed to run tests: {}", e);
                            Err(anyhow::anyhow!("Failed to run cargo test"))
                        }
                    }
                } else {
                    Ok(())
                }
            }
            Ok(output::BuildResult::FailedAfterRetries { final_errors }) => {
                eprintln!(
                    "⚠ Build validation... FAILED after retries ({} errors)",
                    final_errors.len()
                );
                for (i, err) in final_errors.iter().take(5).enumerate() {
                    eprintln!("   Error {}: {:?}", i + 1, err);
                }
                if final_errors.len() > 5 {
                    eprintln!("   ... and {} more", final_errors.len() - 5);
                }
                std::io::Write::flush(&mut std::io::stderr())?;

                // Try LLM diagnosis of build errors
                if let Err(diagnosis_err) = self.phase_llm_error_diagnosis(&final_errors) {
                    warn!("LLM error diagnosis failed: {}", diagnosis_err);
                }

                Err(anyhow::anyhow!(
                    "Generated code failed to compile. See errors and diagnosis above."
                ))
            }
            Ok(output::BuildResult::UserCancelled) => {
                Err(anyhow::anyhow!("Build validation was cancelled by user"))
            }
            Err(e) => Err(anyhow::anyhow!("Validation error: {}", e)),
        }
    }

    fn phase_ollama_setup(&mut self) -> Result<()> {
        if self.config.no_llm {
            info!("--no-llm set, skipping Ollama setup");
            return Ok(());
        }
        info!("Checking Ollama availability");

        // Check if Ollama is already installed
        if llm::OllamaInstaller::is_available() {
            info!("Ollama already installed");
            let installer = llm::OllamaInstaller::new();
            self.ollama_installer = Some(installer);
            return Ok(());
        }

        // Ollama not found, prompt user for installation
        let mut installer = llm::OllamaInstaller::new();

        match installer.prompt_installation() {
            Ok(llm::OllamaInstallType::SystemWide) => {
                installer.install_system_wide()?;
                self.ollama_installer = Some(installer);
                Ok(())
            }
            Ok(llm::OllamaInstallType::Portable { path, .. }) => {
                // Prompt for model selection
                let model = llm::select_model()?;
                let process = installer.install_portable(path, &model)?;
                self.ollama_process = Some(process);
                self.ollama_installer = Some(installer);
                Ok(())
            }
            Ok(llm::OllamaInstallType::AlreadyInstalled) => {
                self.ollama_installer = Some(installer);
                Ok(())
            }
            Err(e) => {
                // User chose to skip LLM features - this is now an error since LLM is required
                Err(anyhow::anyhow!(
                    "Ollama is required for bindings-generat. Please install Ollama from https://ollama.ai or run with --help for installation options. Error: {}",
                    e
                ))
            }
        }
    }

    fn phase_llm_error_diagnosis(&self, errors: &[output::error_parser::BuildError]) -> Result<()> {
        info!("🔍 Diagnosing build errors with LLM...");

        // Check if Ollama is available
        if self.config.no_llm || !llm::OllamaInstaller::is_available() {
            info!("LLM disabled or Ollama not available, skipping error diagnosis");
            return Ok(());
        }

        // Format errors for LLM analysis
        let error_summary = errors
            .iter()
            .map(|err| format!("- {:?}", err))
            .collect::<Vec<_>>()
            .join("\n");

        let diagnosis_prompt = format!(
            r#"I generated Rust FFI bindings that failed to compile with these errors:

{}

The generated code includes:
- FFI function declarations from C headers
- Safe Rust wrapper structs and functions
- A build.rs file for linking

Please analyze these compilation errors and:
1. Identify the most likely root cause
2. Suggest specific fixes if possible
3. If unfixable, explain why the errors are irrecoverable

Be concise and focus on actionable solutions."#,
            error_summary
        );

        // Try to get diagnosis from LLM
        // Note: We deliberately use without_cache() here because error diagnosis should be fresh
        // each time, not cached based on prompt similarity. Different errors need different analysis.
        let client = match llm::OllamaClient::without_cache() {
            Ok(client) => client,
            Err(e) => {
                warn!("Failed to create Ollama client: {}", e);
                return Ok(());
            }
        };

        match client.generate(&self.config.llm_model, &diagnosis_prompt) {
            Ok(diagnosis) => {
                println!("\n🤖 LLM Error Diagnosis:");
                println!("────────────────────────");
                println!("{}", diagnosis.trim());
                println!("────────────────────────\n");
            }
            Err(e) => {
                warn!("LLM diagnosis failed: {}", e);
            }
        }

        Ok(())
    }

    fn phase_database_update(&self) -> Result<()> {
        use database::auto_update::{DatabaseUpdateManager, UpdateConfig};

        if self.config.dry_run {
            info!("DRY RUN: Skipping database update");
            return Ok(());
        }

        // Only update if enough time has passed
        let update_config = UpdateConfig::default();

        let cache_dir = self.config.cache_dir.join("database");
        std::fs::create_dir_all(&cache_dir).context("Failed to create database cache directory")?;

        let update_manager = DatabaseUpdateManager::new(update_config.clone(), cache_dir);

        if update_config.auto_update {
            match update_manager.needs_update() {
                Ok(true) => {
                    info!("Checking for database updates...");
                    if let Err(e) = update_manager.update() {
                        warn!("Failed to update database: {}", e);
                        info!("Continuing with embedded database");
                    }
                }
                Ok(false) => {
                    info!("Database is up to date");
                }
                Err(e) => {
                    warn!("Failed to check update status: {}", e);
                }
            }
        }

        Ok(())
    }

    /// Run with LLM orchestration (experimental)
    fn run_with_orchestration(&mut self) -> Result<()> {
        use crate::orchestration::McpOrchestrator;

        // Phase 0: Ollama Setup (Required)
        self.phase_ollama_setup()?;

        // Initialize dashboard if enabled AND not in test mode
        // For conversational mode, force enable dashboard with chat UI
        let in_test_mode = std::env::var("NO_BROWSER").is_ok();
        let should_enable_dashboard =
            (self.config.dashboard_enabled || self.config.conversational_mode) && !in_test_mode;

        if should_enable_dashboard {
            match dashboard_integration::DashboardIntegration::new(&self.config, true) {
                Ok(Some(dashboard)) => {
                    info!("📊 Dashboard initialized at {}", dashboard.dashboard_url);
                    println!("📊 Dashboard available at: {}\n", dashboard.dashboard_url);
                    self.dashboard = Some(dashboard);
                }
                Ok(None) => {
                    info!("📊 Dashboard disabled");
                }
                Err(e) => {
                    warn!("⚠️  Failed to initialize dashboard: {}", e);
                    // Don't fail the entire generation if dashboard fails
                }
            }
        } else if in_test_mode {
            info!("📊 Dashboard disabled in test mode");
        }

        println!("🚀 Starting LLM orchestration...\n");

        // Create orchestrator with source path
        let orchestrator = McpOrchestrator::with_source_path(
            self.config.llm_model.clone(),
            Some(self.config.cache_dir.clone()),
            20, // Allow more iterations for complex libraries
            self.config.source.clone(),
        )?;

        // Build initial prompt with source information
        let library_name = self.config.lib_name.as_deref().unwrap_or("unknown");
        let prompt = format!(
            r#"Hi! I need your help creating Rust FFI bindings for a C library.

Here's what we're working with:
- Source headers are in: {}
- We'll generate bindings in: {}
- Library name: {}

Let's start by finding all the header files in the source directory.
What's your first thought on how to approach this?

Remember, you have tools like:
- find_headers: to locate header files
- parse_headers: to extract function signatures
- generate_cargo_toml: to create the Cargo manifest
- generate_safe_wrapper: to wrap C functions in safe Rust
- validate_bindings: to check everything compiles

Just tell me what you want to do first, and I'll run the tools for you."#,
            self.config.source,
            self.config.output_path.display(),
            library_name
        );

        // Run orchestration - use conversational mode if requested
        let runtime = tokio::runtime::Runtime::new()?;
        let start_time = std::time::Instant::now();

        // For conversational mode, use the new integration layer
        if self.config.conversational_mode {
            println!("🌐 Opening chat interface in browser...\n");

            // TODO: Create ChatManager and wire to conversation_loop
            // let session_id = uuid::Uuid::new_v4().to_string();
            // let chat_manager = ChatManager::new(session_id, GenerationPhase::Discovery);

            // Run conversational orchestration
            // TODO: This needs full implementation with phases and ChatManager integration
            // For now, fall back to automated mode
            println!("⚠️  Note: Full conversational UI integration pending\n");
            println!("    Continuing with automated orchestration...\n");
        }

        // Record the initial orchestration prompt
        if let Some(ref dashboard) = self.dashboard {
            use crate::dashboard::{ExecutionStatus, PhaseOutput};

            let output = PhaseOutput {
                phase: GenerationPhase::Discovery,
                timestamp: chrono::Utc::now(),
                status: ExecutionStatus::Running,
                output: format!("Starting LLM orchestration with prompt:\n\n{}", prompt),
                errors: vec![],
                warnings: vec![],
                metrics: std::collections::HashMap::new(),
                duration_ms: 0,
            };
            dashboard.record_phase_output(GenerationPhase::Discovery, output);

            dashboard.send_progress_update(
                GenerationPhase::Discovery,
                vec![],
                vec![
                    "Discovery".to_string(),
                    "Generation".to_string(),
                    "Validation".to_string(),
                ],
                5,
            );
        }

        let dashboard_ref = self.dashboard.as_ref();
        let result =
            runtime.block_on(async { orchestrator.orchestrate(&prompt, dashboard_ref).await })?;

        // Record orchestration results as phases
        if let Some(ref dashboard) = self.dashboard {
            use crate::dashboard::{ExecutionStatus, PhaseOutput};

            // Group tool executions by type to create phase-like records
            let mut discovery_tools = vec![];
            let mut generation_tools = vec![];
            let mut validation_tools = vec![];

            for exec in &result.tool_executions {
                match exec.tool_name.as_str() {
                    "find_headers"
                    | "parse_headers"
                    | "discover_documentation"
                    | "search_symbols"
                    | "query_library_db" => {
                        discovery_tools.push(exec);
                    }
                    "generate_safe_wrapper"
                    | "generate_cargo_toml"
                    | "generate_build_script"
                    | "generate_module_structure" => {
                        generation_tools.push(exec);
                    }
                    "validate_bindings"
                    | "check_safety"
                    | "suggest_improvements"
                    | "run_tests"
                    | "format_code" => {
                        validation_tools.push(exec);
                    }
                    _ => {
                        // Other tools go into generation phase
                        generation_tools.push(exec);
                    }
                }
            }

            // Store tool results for verification
            // Convert tool references to (name, result) tuples
            let discovery_tool_results: Vec<(String, serde_json::Value)> = discovery_tools
                .iter()
                .map(|t| (t.tool_name.clone(), t.result.clone()))
                .collect();
            let generation_tool_results: Vec<(String, serde_json::Value)> = generation_tools
                .iter()
                .map(|t| (t.tool_name.clone(), t.result.clone()))
                .collect();
            let validation_tool_results: Vec<(String, serde_json::Value)> = validation_tools
                .iter()
                .map(|t| (t.tool_name.clone(), t.result.clone()))
                .collect();

            // Store for later verification
            if !discovery_tool_results.is_empty() {
                dashboard.store_phase_tools(GenerationPhase::Discovery, discovery_tool_results);
            }
            if !generation_tool_results.is_empty() {
                dashboard
                    .store_phase_tools(GenerationPhase::GenerationSys, generation_tool_results);
            }
            if !validation_tool_results.is_empty() {
                dashboard
                    .store_phase_tools(GenerationPhase::GenerationSafe, validation_tool_results);
            }

            // Record Discovery phase output
            if !discovery_tools.is_empty() {
                let mut output_lines = vec!["=== Discovery Phase ===".to_string(), String::new()];

                // Add LLM conversation for this phase
                output_lines.push("LLM Conversation:".to_string());
                for entry in &result.conversation_history {
                    if entry.iteration <= discovery_tools.len() {
                        output_lines.push(format!(
                            "\n[Iteration {}] {}:",
                            entry.iteration,
                            entry.role.to_uppercase()
                        ));
                        output_lines.push(entry.content.clone());
                    }
                }

                output_lines.push(String::new());
                output_lines.push("Tool Executions:".to_string());
                for tool in &discovery_tools {
                    let status = if tool.success { "✅" } else { "❌" };
                    output_lines.push(format!(
                        "  {} {} - {}",
                        status,
                        tool.tool_name,
                        serde_json::to_string_pretty(&tool.result)
                            .unwrap_or_else(|_| "{}".to_string())
                    ));
                }

                let output = PhaseOutput {
                    phase: GenerationPhase::Discovery,
                    timestamp: chrono::Utc::now(),
                    status: if discovery_tools.iter().all(|t| t.success) {
                        ExecutionStatus::Success
                    } else {
                        ExecutionStatus::Warning
                    },
                    output: output_lines.join("\n"),
                    errors: discovery_tools
                        .iter()
                        .filter(|t| !t.success)
                        .map(|t| format!("{} failed", t.tool_name))
                        .collect(),
                    warnings: vec![],
                    metrics: std::collections::HashMap::new(),
                    duration_ms: 0,
                };
                dashboard.record_phase_output(GenerationPhase::Discovery, output);

                // Pause for review
                println!("\n⏸️  Pausing after Discovery phase for review...");
                dashboard.pause_for_phase_review(GenerationPhase::Discovery);
            }

            // Record Generation phase output
            if !generation_tools.is_empty() {
                let mut output_lines = vec!["Code Generation Phase - Tool Executions:".to_string()];
                for tool in &generation_tools {
                    let status = if tool.success { "✅" } else { "❌" };
                    output_lines.push(format!(
                        "  {} {} - {}",
                        status,
                        tool.tool_name,
                        serde_json::to_string_pretty(&tool.result)
                            .unwrap_or_else(|_| "{}".to_string())
                    ));
                }

                let output = PhaseOutput {
                    phase: GenerationPhase::GenerationSys,
                    timestamp: chrono::Utc::now(),
                    status: if generation_tools.iter().all(|t| t.success) {
                        ExecutionStatus::Success
                    } else {
                        ExecutionStatus::Warning
                    },
                    output: output_lines.join("\n"),
                    errors: generation_tools
                        .iter()
                        .filter(|t| !t.success)
                        .map(|t| format!("{} failed", t.tool_name))
                        .collect(),
                    warnings: vec![],
                    metrics: std::collections::HashMap::new(),
                    duration_ms: 0,
                };
                dashboard.record_phase_output(GenerationPhase::GenerationSys, output);

                // Pause for review
                println!("\n⏸️  Pausing after Code Generation phase for review...");
                dashboard.pause_for_phase_review(GenerationPhase::GenerationSys);
            }

            // Record Validation phase output
            if !validation_tools.is_empty() {
                let mut output_lines = vec!["Validation Phase - Tool Executions:".to_string()];
                for tool in &validation_tools {
                    let status = if tool.success { "✅" } else { "❌" };
                    output_lines.push(format!(
                        "  {} {} - {}",
                        status,
                        tool.tool_name,
                        serde_json::to_string_pretty(&tool.result)
                            .unwrap_or_else(|_| "{}".to_string())
                    ));
                }

                let output = PhaseOutput {
                    phase: GenerationPhase::GenerationSafe,
                    timestamp: chrono::Utc::now(),
                    status: if validation_tools.iter().all(|t| t.success) {
                        ExecutionStatus::Success
                    } else {
                        ExecutionStatus::Failed
                    },
                    output: output_lines.join("\n"),
                    errors: validation_tools
                        .iter()
                        .filter(|t| !t.success)
                        .map(|t| format!("{} failed", t.tool_name))
                        .collect(),
                    warnings: vec![],
                    metrics: std::collections::HashMap::new(),
                    duration_ms: start_time.elapsed().as_millis() as u64,
                };
                dashboard.record_phase_output(GenerationPhase::GenerationSafe, output);

                // Pause for final review
                println!("\n⏸️  Pausing after Validation phase for review...");
                dashboard.pause_for_phase_review(GenerationPhase::GenerationSafe);
            }

            // Progress update - verification will happen when user pauses/reviews phases
            let progress = if result.success { 100 } else { 95 };

            dashboard.send_progress_update(
                GenerationPhase::GenerationSys,
                vec![],
                vec![],
                progress,
            );
        }

        // Save full LLM conversation to file
        let conversation_file = self.config.output_path.join("llm_conversation.log");
        if let Ok(mut file) = std::fs::File::create(&conversation_file) {
            use std::io::Write;
            writeln!(file, "=== LLM Orchestration Conversation Log ===").ok();
            writeln!(
                file,
                "Library: {}",
                self.config.lib_name.as_deref().unwrap_or("(auto-detect)")
            )
            .ok();
            writeln!(file, "Iterations: {}", result.iterations).ok();
            writeln!(file, "Tools executed: {}\n", result.tool_executions.len()).ok();

            for entry in &result.conversation_history {
                writeln!(file, "\n{}", "=".repeat(80)).ok();
                writeln!(
                    file,
                    "[Iteration {}] {}",
                    entry.iteration,
                    entry.role.to_uppercase()
                )
                .ok();
                writeln!(file, "{}", "=".repeat(80)).ok();
                writeln!(file, "{}\n", entry.content).ok();
            }

            println!(
                "📝 Full LLM conversation saved to: {}",
                conversation_file.display()
            );
        }

        println!("\n✅ Orchestration complete!");
        println!("   Iterations: {}", result.iterations);
        println!("   Tools executed: {}", result.tool_executions.len());
        println!("   Summary: {}\n", result.final_summary);

        println!("🔧 Tool execution history:");
        for (i, exec) in result.tool_executions.iter().enumerate() {
            let status = if exec.success { "✅" } else { "❌" };
            println!("   {}. {} {}", i + 1, exec.tool_name, status);
        }

        if !result.success {
            warn!("Orchestration completed with some failures");
        }

        println!("\n🎉 Done! LLM orchestration completed.");
        println!("   See tool execution history above for details.");

        Ok(())
    }

    fn phase_cleanup(&mut self) -> Result<()> {
        if let Some(ref mut installer) = self.ollama_installer {
            // Only prompt for cleanup if we installed portably
            if matches!(
                installer.install_type(),
                Some(llm::OllamaInstallType::Portable { .. })
            ) {
                installer.prompt_cleanup()?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::database;
    use crate::ffi::FfiInfo;
    use crate::generator::GeneratedCode;

    #[test]
    fn bundling_rejected_when_non_redistributable() {
        // Find an entry in the embedded DB that is marked non-redistributable
        let db = database::LibraryDatabase::load_embedded().expect("Failed to load DB");
        let entry = db.libraries.iter().find(|e| !e.redistributable).expect(
            "Embedded DB must contain at least one non-redistributable entry for this test",
        );

        // Create a generator configured to bundle
        let cfg = Config {
            bundle_library: true,
            lib_name: Some(entry.name.clone()),
            dry_run: true,
            ..Default::default()
        };

        let mut generator = BindingsGenerator::new(cfg);

        // Provide minimal FFI info and bindgen output so phase_output will run
        generator.ffi_info = Some(FfiInfo::default());
        generator.ffi_bindings_code = Some(String::new());
        generator.generated_code = Some(GeneratedCode {
            lib_rs: String::new(),
            ffi_bindings: String::new(),
            tests: String::new(),
            runtime_tests: String::new(),
            functional_tests: String::new(),
            loader_rs: String::new(),
            discovery_shared_rs: String::new(),
            discovery_install_rs: String::new(),
            ffi_dynamic_rs: String::new(),
            wrapper_info: safe_wrappers_gen_rust::wrapper_info::WrapperInfo::default(),
        });

        // phase_output should reject bundling for non-redistributable libraries
        let res = generator.phase_output(&entry.name);
        assert!(
            res.is_err(),
            "Expected bundling to be rejected when redistributable == false"
        );
    }
}
