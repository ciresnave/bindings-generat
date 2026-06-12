//! Tool registry for LLM function calling
//!
//! This crate provides a unified interface for LLM orchestration to call
//! different parts of the bindings-generat system as tools. Each tool exposes:
//! - A JSON schema describing its parameters
//! - An async execute method
//! - Clear input/output contracts
//!
//! ## Architecture
//!
//! The tool system follows the Model Context Protocol (MCP) pattern:
//! 1. Each tool implements the `Tool` trait
//! 2. Tools are registered in a `ToolRegistry`
//! 3. LLM can discover tools via registry
//! 4. LLM calls tools with JSON parameters
//! 5. Tools return structured results
//!
//! ## Example
//!
//! ```rust
//! use tools::{ToolRegistry, Tool};
//!
//! #[tokio::main]
//! async fn main() -> anyhow::Result<()> {
//!     let registry = ToolRegistry::new();
//!     
//!     // LLM discovers available tools
//!     for tool in registry.list_tools() {
//!         println!("Tool: {}", tool.name());
//!         println!("Schema: {}", tool.parameters_schema());
//!     }
//!     
//!     // LLM calls a tool
//!     let result = registry.execute_tool(
//!         "search_symbols",
//!         r#"{"query": "cudnnCreate"}"#
//!     ).await?;
//!     
//!     Ok(())
//! }
//! ```

mod registry;
mod trait_def;

// Core tool implementations
pub mod detect_raii_patterns;
pub mod discover_documentation;
pub mod extract_patterns;
pub mod generate_alternatives;
pub mod generate_safe_wrapper;
pub mod parse_headers;
pub mod search_symbols;
pub mod split_crates;

// Extended tool set
pub mod analyze_dependencies;
pub mod analyze_errors;
pub mod extract_constants;
pub mod suggest_tests;
pub mod validate_bindings;

// Generation and validation tools
pub mod find_headers;
pub mod format_code;
pub mod generate_cargo_toml;
pub mod run_tests;

// Discovery, enrichment, and analysis tools
pub mod check_safety;
pub mod detect_version;
pub mod parse_documentation;
pub mod search_examples;
pub mod suggest_improvements;

// Final tool set (6 additional tools)
pub mod analyze_tests;
pub mod explain_decision;
pub mod extract_examples;
pub mod find_binaries;
pub mod generate_build_script;
pub mod generate_module_structure;

// Database/enrichment tools (4 additional tools)
pub mod query_library_db;
pub mod scan_repository;
pub mod search_similar;
pub mod update_library_info;

// New 5-phase specific tools
pub mod analyze_sys_api;
pub mod check_symbol_linking;
pub mod generate_bindings;
pub mod generate_integration_tests;
pub mod generate_safe_cargo_toml;
pub mod generate_safe_wrapper_skeleton;
pub mod generate_sys_lib_rs;
pub mod generate_usage_examples;

pub use registry::ToolRegistry;
pub use trait_def::{Tool, ToolError, ToolResult};
