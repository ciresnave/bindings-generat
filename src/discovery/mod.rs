pub mod bundling;
pub mod changelog_parser;
pub mod crates_io;
pub mod doc_fetcher;
pub mod google_search;
pub mod headers;
pub mod libraries;
pub mod runtime_loading;

use anyhow::Result;
use std::path::{Path, PathBuf};

pub use bundling::{Bundler, BundlingConfig, BundlingResult, Platform};
pub use changelog_parser::{
    BreakingChange, ChangelogEntry, ChangelogParser, DeprecationInfo, MigrationGuide,
};
pub use crates_io::{RustCrateInfo, format_downloads, is_likely_ffi_crate, search_crates_io};
pub use doc_fetcher::{DocumentationContent, DocumentationFetcher, LlmDocumentationEnhancer};
pub use google_search::{
    LibraryInfo, SearchResult, analyze_results, search_library, search_library_enhanced,
};
pub use runtime_loading::{RuntimeLoaderGenerator, RuntimeLoadingConfig};

/// Information about discovered C/C++ library
#[derive(Debug, Clone)]
pub struct DiscoveryResult {
    /// Main header file
    pub main_header: PathBuf,

    /// All header files found
    pub headers: Vec<PathBuf>,

    /// Library file (e.g., libcudnn.so)
    pub library_file: Option<PathBuf>,

    /// Detected library name (e.g., "cudnn")
    pub library_name: String,

    /// Version string if detected
    pub version: Option<String>,
}

/// Discover library structure from source directory
pub fn discover(source_path: &Path) -> Result<DiscoveryResult> {
    let headers = headers::find_headers(source_path)?;
    let main_header = headers::identify_main_header(&headers)?;
    let library_file = libraries::find_library_file(source_path)?;
    let library_name = libraries::extract_library_name(&library_file, &main_header)?;
    let version = libraries::detect_version(source_path)?;

    Ok(DiscoveryResult {
        main_header,
        headers,
        library_file,
        library_name,
        version,
    })
}
