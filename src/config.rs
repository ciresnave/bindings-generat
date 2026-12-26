use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Configuration for the bindings generator
///
/// This is the configuration for a specific binding generation run,
/// as opposed to the user's persistent preferences (which are in config/mod.rs).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratorConfig {
    /// Source identifier (path, URL, or archive)
    pub source: String,

    /// Output directory for the generated crate
    pub output_path: PathBuf,

    /// Library name (auto-detected if None)
    pub lib_name: Option<String>,

    /// Specific header files to process
    pub headers: Vec<PathBuf>,

    /// Additional include directories for dependencies
    pub include_dirs: Vec<PathBuf>,

    /// Link libraries for dependencies
    pub link_libs: Vec<String>,

    /// Link library search paths
    pub lib_paths: Vec<PathBuf>,

    /// LLM model name (for Ollama) - Required for all generation
    pub llm_model: String,

    /// Skip every LLM phase (no Ollama setup, no enhancement); output is deterministic
    #[serde(default)]
    pub no_llm: bool,

    /// Whether to ask questions interactively
    pub interactive: bool,

    /// Code style profile
    pub style: CodeStyle,

    /// Cache directory for LLM responses
    pub cache_dir: PathBuf,

    /// Dry run mode (don't write files)
    pub dry_run: bool,

    /// Verbose logging
    pub verbose: bool,

    /// Whether to bundle the library into the generated crate (opt-in; obeys license)
    #[serde(default)]
    pub bundle_library: bool,

    /// Whether to enable runtime dynamic loading (Mode 3: dlopen/LoadLibrary)
    #[serde(default)]
    pub runtime_loading: bool,

    /// Whether to generate performance benchmarks
    #[serde(default)]
    pub benchmark: bool,

    /// Whether to fetch documentation from library websites
    #[serde(default)]
    pub fetch_docs: bool,

    /// Whether to generate traits from FFI patterns
    #[serde(default)]
    pub generate_traits: bool,

    /// Whether to enable build-time discovery/download (deprecated; opt-in)
    #[serde(default)]
    pub enable_build_discovery: bool,

    /// Whether to run `cargo test --all-features` on the generated crate after successful build
    #[serde(default = "default_validate_tests")]
    pub validate_tests: bool,

    /// Whether to mark runtime tests with #[ignore] (disabled by default)
    #[serde(default)]
    pub ignore_runtime_tests: bool,

    /// Bindgen timeout in seconds (default: 300 = 5 minutes)
    ///
    /// If bindgen takes longer than this, it will be terminated.
    /// Increase for extremely large header files (10k+ functions).
    #[serde(default = "default_bindgen_timeout")]
    pub bindgen_timeout_secs: u64,

    /// Whether to automatically contribute discovered library info to database (enabled by default)
    #[serde(default = "default_auto_contribute")]
    pub auto_contribute_to_db: bool,

    /// Whether to use LLM orchestrator for intelligent tool calling (experimental)
    #[serde(default)]
    pub use_orchestration: bool,

    /// Whether to enable real-time dashboard during generation
    #[serde(default)]
    pub dashboard_enabled: bool,

    /// Whether to use conversational mode with human-in-the-loop (requires dashboard)
    #[serde(default)]
    pub conversational_mode: bool,
}

fn default_bindgen_timeout() -> u64 {
    300 // 5 minutes
}

fn default_validate_tests() -> bool {
    true
}

fn default_auto_contribute() -> bool {
    true // Enabled by default - automatic database improvement
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum CodeStyle {
    #[default]
    /// Minimal wrappers, close to raw FFI
    Minimal,
    /// Ergonomic Rust API with builders and conveniences
    Ergonomic,
    /// Zero-cost abstractions, no overhead
    ZeroCost,
}

impl std::str::FromStr for CodeStyle {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "minimal" => Ok(CodeStyle::Minimal),
            "ergonomic" => Ok(CodeStyle::Ergonomic),
            "zero-cost" => Ok(CodeStyle::ZeroCost),
            _ => Err(anyhow::anyhow!(
                "Invalid style: {}. Use minimal, ergonomic, or zero-cost",
                s
            )),
        }
    }
}

impl GeneratorConfig {
    /// Create a new configuration from CLI arguments
    pub fn from_cli(cli: &crate::cli::Cli) -> Result<Self> {
        let cache_dir = cli.cache_dir.clone().unwrap_or_else(|| {
            dirs::cache_dir()
                .unwrap_or_else(|| PathBuf::from(".cache"))
                .join("bindings-generat")
        });

        let style = cli.style.parse()?;

        Ok(Self {
            source: cli.source.clone(),
            output_path: cli.get_output_dir(),
            lib_name: cli.lib_name.clone(),
            headers: Vec::new(), // Will be populated during discovery
            include_dirs: cli.include_dirs.clone(),
            link_libs: cli.link_libs.clone(),
            lib_paths: cli.lib_paths.clone(),
            llm_model: cli.model.clone(),
            no_llm: cli.no_llm,
            interactive: cli.interactive || (!cli.non_interactive),
            style,
            cache_dir,
            dry_run: cli.dry_run,
            verbose: cli.verbose,
            bundle_library: cli.bundle_library,
            runtime_loading: !cli.no_runtime_loading,
            benchmark: !cli.no_benchmark,
            fetch_docs: !cli.no_fetch_docs,
            generate_traits: !cli.no_generate_traits,
            enable_build_discovery: cli.enable_build_discovery,
            validate_tests: !cli.no_test_validation && !cli.ignore_runtime_tests,
            ignore_runtime_tests: cli.ignore_runtime_tests,
            bindgen_timeout_secs: default_bindgen_timeout(),
            auto_contribute_to_db: !cli.no_auto_contribute,
            use_orchestration: !cli.no_orchestrate,
            dashboard_enabled: !cli.no_dashboard && !cli.non_interactive,
            conversational_mode: cli.conversational,
        })
    }

    /// Load configuration from a TOML file
    pub fn from_file(path: &PathBuf) -> Result<Self> {
        let content = std::fs::read_to_string(path).context("Failed to read config file")?;
        let config: Self = toml::from_str(&content).context("Failed to parse config file")?;
        Ok(config)
    }

    /// Save configuration to a TOML file
    pub fn save(&self, path: &PathBuf) -> Result<()> {
        let content = toml::to_string_pretty(self).context("Failed to serialize config")?;
        std::fs::write(path, content).context("Failed to write config file")?;
        Ok(())
    }
}

impl Default for GeneratorConfig {
    fn default() -> Self {
        Self {
            source: String::new(),
            output_path: PathBuf::from("bindings-output"),
            lib_name: None,
            headers: Vec::new(),
            include_dirs: Vec::new(),
            link_libs: Vec::new(),
            lib_paths: Vec::new(),
            llm_model: "llama3.2:1b".to_string(),
            no_llm: false,
            interactive: false,
            style: CodeStyle::default(),
            cache_dir: PathBuf::from(".cache"),
            dry_run: false,
            verbose: false,
            bundle_library: false,
            runtime_loading: true,
            benchmark: true,
            fetch_docs: true,
            generate_traits: true,
            enable_build_discovery: false,
            bindgen_timeout_secs: default_bindgen_timeout(),
            validate_tests: true,
            ignore_runtime_tests: false,
            auto_contribute_to_db: true,
            use_orchestration: true,
            dashboard_enabled: true,
            conversational_mode: false,
        }
    }
}

// Add dirs crate to Cargo.toml dependencies
