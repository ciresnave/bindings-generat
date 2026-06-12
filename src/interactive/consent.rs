//! User consent prompts for downloads and system modifications

use anyhow::Result;
use std::io::{self, Write};

/// Prompt for yes/no answer with default
pub fn prompt_yes_no(question: &str, default: bool) -> Result<bool> {
    let default_str = if default { "Y/n" } else { "y/N" };
    print!("{} [{}]: ", question, default_str);
    io::stdout().flush()?;

    let mut input = String::new();
    io::stdin().read_line(&mut input)?;
    let input = input.trim().to_lowercase();

    Ok(match input.as_str() {
        "" => default,
        "y" | "yes" => true,
        "n" | "no" => false,
        _ => default,
    })
}

/// Prompt for consent to download a library
pub fn prompt_download_consent(
    library_name: &str,
    source: &str,
    size_mb: Option<f64>,
) -> Result<bool> {
    println!("\n📦 Library Download Required");
    println!("============================");
    println!("Library: {}", library_name);
    println!("Source:  {}", source);
    if let Some(size) = size_mb {
        println!("Size:    {:.2} MB", size);
    }
    println!();

    prompt_yes_no(&format!("Download {} from {}?", library_name, source), true)
}

/// Prompt for consent to install system dependencies
pub fn prompt_install_consent(package_manager: &str, packages: &[String]) -> Result<bool> {
    println!("\n📦 System Dependencies Required");
    println!("==============================");
    println!("Package Manager: {}", package_manager);
    println!("Packages to install:");
    for pkg in packages {
        println!("  - {}", pkg);
    }
    println!();
    println!("⚠️  This will modify your system.");
    println!();

    prompt_yes_no(&format!("Install via {}?", package_manager), true)
}

/// Prompt for consent to execute build from source
pub fn prompt_build_consent(library_name: &str, build_system: &str) -> Result<bool> {
    println!("\n🔨 Build from Source");
    println!("===================");
    println!("Library: {}", library_name);
    println!("Build System: {}", build_system);
    println!();
    println!("⚠️  This will:");
    println!("  - Download source code");
    println!("  - Compile the library");
    println!("  - May take several minutes");
    println!();

    prompt_yes_no("Proceed with build?", true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_consent_functions_exist() {
        // Just verify the functions compile and can be called
        // (actual testing would require mocking stdin)
        let _f1 = prompt_download_consent;
        let _f2 = prompt_install_consent;
        let _f3 = prompt_build_consent;
    }
}
