//! Minimal generator templates used by the code generator.
//!
//! These implementations are intentionally small and return simple
//! placeholder strings. They satisfy compile-time requirements for
//! the generator pipeline and are sufficient for unit tests that don't
//! depend on the full template output.

use std::fmt::Write;

/// Runtime loader template (full implementation supporting multiple libraries)
pub fn runtime_loader(lib_names: &[&str]) -> String {
    let mut s = String::new();
    if lib_names.is_empty() {
        return s;
    }

    let primary_lib = lib_names[0];
    if lib_names.len() > 1 {
        writeln!(
            s,
            "// Runtime loader for {} (and {} dependencies)",
            primary_lib,
            lib_names.len() - 1
        )
        .unwrap();
    } else {
        writeln!(s, "// Runtime loader for {}", primary_lib).unwrap();
    }
    writeln!(s, "use once_cell::sync::OnceCell;").unwrap();
    writeln!(s, "use libloading::Library;").unwrap();
    writeln!(s, "use std::env;").unwrap();
    writeln!(s, "use std::path::{{Path, PathBuf}};").unwrap();
    writeln!(s).unwrap();

    // Generate a OnceCell for each library
    for (idx, _lib_name) in lib_names.iter().enumerate() {
        writeln!(
            s,
            "static LIB_{}: OnceCell<Library> = OnceCell::new();",
            idx
        )
        .unwrap();
    }
    writeln!(s).unwrap();
    writeln!(s, "fn get_library_filename() -> String {{").unwrap();
    writeln!(
        s,
        "    #[cfg(target_os = \"windows\")]\n    return format!(\"{{}}.dll\", \"{name}\");",
        name = primary_lib
    )
    .unwrap();
    writeln!(
        s,
        "    #[cfg(target_os = \"macos\")]\n    return format!(\"lib{{}}.dylib\", \"{name}\");",
        name = primary_lib
    )
    .unwrap();
    writeln!(s, "    #[cfg(all(not(target_os = \"macos\"), not(target_os = \"windows\")))]\n    return format!(\"lib{{}}.so\", \"{name}\");", name = primary_lib).unwrap();
    writeln!(s, "}}").unwrap();
    writeln!(s).unwrap();
    writeln!(s, "fn find_library_path() -> Result<PathBuf, String> {{").unwrap();
    writeln!(s, "    let filename = get_library_filename();").unwrap();
    writeln!(s).unwrap();
    writeln!(s, "    // 1. Check environment variable").unwrap();
    writeln!(
        s,
        "    if let Ok(p) = env::var(\"BINDINGS_GENERAT_LIBRARY\") {{"
    )
    .unwrap();
    writeln!(s, "        return Ok(PathBuf::from(p));").unwrap();
    writeln!(s, "    }}").unwrap();
    writeln!(s).unwrap();
    writeln!(
        s,
        "    // 2. Try loading from system paths (let OS find it)"
    )
    .unwrap();
    writeln!(s, "    if unsafe {{ Library::new(&filename).is_ok() }} {{").unwrap();
    writeln!(s, "        return Ok(PathBuf::from(filename));").unwrap();
    writeln!(s, "    }}").unwrap();
    writeln!(s).unwrap();
    writeln!(
        s,
        "    // 3. Search common installation directories recursively"
    )
    .unwrap();
    writeln!(s, "    #[cfg(target_os = \"windows\")]").unwrap();
    writeln!(s, "    {{").unwrap();
    writeln!(
        s,
        "        fn search_for_lib(dir: &Path, filename: &str, max_depth: u32) -> Option<PathBuf> {{"
    )
    .unwrap();
    writeln!(s, "            if max_depth == 0 {{ return None; }}").unwrap();
    writeln!(
        s,
        "            if let Ok(entries) = std::fs::read_dir(dir) {{"
    )
    .unwrap();
    writeln!(s, "                for entry in entries.flatten() {{").unwrap();
    writeln!(s, "                    let path = entry.path();").unwrap();
    writeln!(s, "                    if path.is_dir() {{").unwrap();
    writeln!(
        s,
        "                        let lib_path = path.join(filename);"
    )
    .unwrap();
    writeln!(s, "                        if lib_path.exists() {{").unwrap();
    writeln!(s, "                            return Some(lib_path);").unwrap();
    writeln!(s, "                        }}").unwrap();
    writeln!(
        s,
        "                        if let Some(found) = search_for_lib(&path, filename, max_depth - 1) {{"
    )
    .unwrap();
    writeln!(s, "                            return Some(found);").unwrap();
    writeln!(s, "                        }}").unwrap();
    writeln!(s, "                    }}").unwrap();
    writeln!(s, "                }}").unwrap();
    writeln!(s, "            }}").unwrap();
    writeln!(s, "            None").unwrap();
    writeln!(s, "        }}").unwrap();
    writeln!(s).unwrap();
    writeln!(
        s,
        "        // 3a. Check database-recommended paths (fastest - specific locations)"
    )
    .unwrap();
    writeln!(s, "        let db_paths = vec![").unwrap();
    writeln!(s, "            r#\"C:\\Program Files\\NVIDIA\\CUDNN\"#,").unwrap();
    writeln!(s, "            r#\"C:\\cudnn\"#,").unwrap();
    writeln!(s, "        ];").unwrap();
    writeln!(s, "        for db_path in db_paths {{").unwrap();
    writeln!(s, "            let path = Path::new(db_path);").unwrap();
    writeln!(s, "            if path.exists() {{").unwrap();
    writeln!(s, "                let lib_path = path.join(&filename);").unwrap();
    writeln!(
        s,
        "                if lib_path.exists() {{ return Ok(lib_path); }}"
    )
    .unwrap();
    writeln!(s, "                if let Some(found) = search_for_lib(path, &filename, 2) {{ return Ok(found); }}").unwrap();
    writeln!(s, "            }}").unwrap();
    writeln!(s, "        }}").unwrap();
    writeln!(s).unwrap();
    writeln!(
        s,
        "        // 3b. Try common NVIDIA paths with limited depth"
    )
    .unwrap();
    writeln!(s, "        let search_paths = vec![").unwrap();
    writeln!(s, "            r#\"C:\\Program Files\\NVIDIA\"#,").unwrap();
    writeln!(s, "            r#\"C:\\Program Files (x86)\\NVIDIA\"#,").unwrap();
    writeln!(s, "        ];").unwrap();
    writeln!(s, "        for base in search_paths {{").unwrap();
    writeln!(
        s,
        "            if let Some(path) = search_for_lib(Path::new(base), &filename, 3) {{"
    )
    .unwrap();
    writeln!(s, "                return Ok(path);").unwrap();
    writeln!(s, "            }}").unwrap();
    writeln!(s, "        }}").unwrap();
    writeln!(s).unwrap();
    writeln!(s, "        // 3c. Try user home directory (limited depth)").unwrap();
    writeln!(
        s,
        "        if let Ok(home) = std::env::var(\"USERPROFILE\") {{"
    )
    .unwrap();
    writeln!(
        s,
        "            if let Some(path) = search_for_lib(Path::new(&home), &filename, 3) {{"
    )
    .unwrap();
    writeln!(s, "                return Ok(path);").unwrap();
    writeln!(s, "            }}").unwrap();
    writeln!(s, "        }}").unwrap();
    writeln!(s).unwrap();
    writeln!(
        s,
        "        // Last resort: search entire C: drive with very limited depth (SLOW!)"
    )
    .unwrap();
    writeln!(s, "        eprintln!(\"⚠️  Searching C: drive for library - this may take a minute or more...\");").unwrap();
    writeln!(
        s,
        "        if let Some(path) = search_for_lib(Path::new(r#\"C:\\\"#), &filename, 2) {{"
    )
    .unwrap();
    writeln!(s, "            return Ok(path);").unwrap();
    writeln!(s, "        }}").unwrap();
    writeln!(s, "    }}").unwrap();
    writeln!(s).unwrap();
    writeln!(
        s,
        "    Err(format!(\"Could not find {{}} in system paths\", filename))"
    )
    .unwrap();
    writeln!(s, "}}").unwrap();
    writeln!(s).unwrap();
    writeln!(s, "pub fn get_lib() -> &'static Library {{").unwrap();
    writeln!(s, "    LIB.get_or_init(|| {{").unwrap();
    writeln!(s, "        let path = find_library_path()").unwrap();
    writeln!(s, "            .expect(\"Failed to find library. Set BINDINGS_GENERAT_LIBRARY environment variable to the full path.\");").unwrap();
    writeln!(
        s,
        "        unsafe {{ Library::new(&path).expect(\"Failed to load shared library\") }}"
    )
    .unwrap();
    writeln!(s, "    }})").unwrap();
    writeln!(s, "}}").unwrap();
    writeln!(s).unwrap();

    // Generate additional loaders for dependency libraries (if any)
    if lib_names.len() > 1 {
        writeln!(s, "// Additional library loaders for dependencies").unwrap();
        writeln!(s).unwrap();
        for (idx, dep_lib) in lib_names.iter().skip(1).enumerate() {
            let lib_idx = idx + 1; // Start from 1 since 0 is primary
            writeln!(
                s,
                "fn get_library_filename_{}() -> String {{",
                dep_lib.replace('-', "_")
            )
            .unwrap();
            writeln!(s, "    #[cfg(target_os = \"windows\")]").unwrap();
            writeln!(s, "    return format!(\"{{}}.dll\", \"{}\");", dep_lib).unwrap();
            writeln!(s, "    #[cfg(target_os = \"macos\")]").unwrap();
            writeln!(s, "    return format!(\"lib{{}}.dylib\", \"{}\");", dep_lib).unwrap();
            writeln!(
                s,
                "    #[cfg(all(not(target_os = \"macos\"), not(target_os = \"windows\"))))]"
            )
            .unwrap();
            writeln!(s, "    return format!(\"lib{{}}.so\", \"{}\");", dep_lib).unwrap();
            writeln!(s, "}}").unwrap();
            writeln!(s).unwrap();

            // Find and get_lib functions for this dependency
            writeln!(
                s,
                "fn find_library_path_{}() -> Result<PathBuf, String> {{",
                dep_lib.replace('-', "_")
            )
            .unwrap();
            writeln!(
                s,
                "    let filename = get_library_filename_{}();",
                dep_lib.replace('-', "_")
            )
            .unwrap();
            writeln!(
                s,
                "    if let Ok(p) = env::var(\"BINDINGS_GENERAT_LIBRARY_{}\") {{",
                dep_lib.to_uppercase().replace('-', "_")
            )
            .unwrap();
            writeln!(s, "        return Ok(PathBuf::from(p));").unwrap();
            writeln!(s, "    }}").unwrap();
            writeln!(s, "    if unsafe {{ Library::new(&filename).is_ok() }} {{").unwrap();
            writeln!(s, "        return Ok(PathBuf::from(filename));").unwrap();
            writeln!(s, "    }}").unwrap();
            writeln!(s, "    // Use same search logic as primary library").unwrap();
            writeln!(s, "    #[cfg(target_os = \"windows\")]").unwrap();
            writeln!(s, "    {{").unwrap();
            writeln!(
                s,
                "        fn search_for_lib(dir: &Path, filename: &str) -> Option<PathBuf> {{"
            )
            .unwrap();
            writeln!(
                s,
                "            if let Ok(entries) = std::fs::read_dir(dir) {{"
            )
            .unwrap();
            writeln!(s, "                for entry in entries.flatten() {{").unwrap();
            writeln!(s, "                    let path = entry.path();").unwrap();
            writeln!(s, "                    if path.is_dir() {{").unwrap();
            writeln!(
                s,
                "                        let lib_path = path.join(filename);"
            )
            .unwrap();
            writeln!(
                s,
                "                        if lib_path.exists() {{ return Some(lib_path); }}"
            )
            .unwrap();
            writeln!(s, "                        if let Some(found) = search_for_lib(&path, filename) {{ return Some(found); }}").unwrap();
            writeln!(s, "                    }}").unwrap();
            writeln!(s, "                }}").unwrap();
            writeln!(s, "            }}").unwrap();
            writeln!(s, "            None").unwrap();
            writeln!(s, "        }}").unwrap();
            writeln!(s, "        let paths = vec![r\"C:\\Program Files\\NVIDIA\", r\"C:\\Program Files (x86)\\NVIDIA\"];").unwrap();
            writeln!(s, "        for base in paths {{ if let Some(p) = search_for_lib(Path::new(base), &filename) {{ return Ok(p); }} }}").unwrap();
            writeln!(
                s,
                "        if let Ok(home) = std::env::var(\"USERPROFILE\") {{"
            )
            .unwrap();
            writeln!(s, "            if let Some(p) = search_for_lib(Path::new(&home), &filename) {{ return Ok(p); }}").unwrap();
            writeln!(s, "        }}").unwrap();
            writeln!(s, "        if let Some(p) = search_for_lib(Path::new(r\"C:\\\"), &filename) {{ return Ok(p); }}").unwrap();
            writeln!(s, "    }}").unwrap();
            writeln!(
                s,
                "    Err(format!(\"Could not find {{}} in system paths\", filename))"
            )
            .unwrap();
            writeln!(s, "}}").unwrap();
            writeln!(s).unwrap();

            writeln!(
                s,
                "pub fn get_lib_{}() -> &'static Library {{",
                dep_lib.replace('-', "_")
            )
            .unwrap();
            writeln!(s, "    LIB_{}.get_or_init(|| {{", lib_idx).unwrap();
            writeln!(
                s,
                "        let path = find_library_path_{}()",
                dep_lib.replace('-', "_")
            )
            .unwrap();
            writeln!(s, "            .expect(\"Failed to find library {}. Set BINDINGS_GENERAT_LIBRARY_{} environment variable.\");", dep_lib, dep_lib.to_uppercase().replace('-', "_")).unwrap();
            writeln!(
                s,
                "        unsafe {{ Library::new(&path).expect(\"Failed to load {}\") }}",
                dep_lib
            )
            .unwrap();
            writeln!(s, "    }})").unwrap();
            writeln!(s, "}}").unwrap();
            writeln!(s).unwrap();
        }

        // Generate init_all function that loads dependencies first
        writeln!(
            s,
            "/// Initialize all libraries (loads dependencies in correct order)"
        )
        .unwrap();
        writeln!(
            s,
            "/// Call this before using any library functions to ensure dependencies are available"
        )
        .unwrap();
        writeln!(s, "pub fn init_all_libraries() -> Result<(), String> {{").unwrap();
        writeln!(s, "    // Load dependencies first").unwrap();
        for dep_lib in lib_names.iter().skip(1) {
            writeln!(
                s,
                "    let _ = get_lib_{}(); // Load {}",
                dep_lib.replace('-', "_"),
                dep_lib
            )
            .unwrap();
        }
        writeln!(s, "    // Load primary library last").unwrap();
        writeln!(s, "    let _ = get_lib();").unwrap();
        writeln!(s, "    Ok(())").unwrap();
        writeln!(s, "}}").unwrap();
        writeln!(s).unwrap();
    }

    s
}

/// Shared discovery helper template (kept simple)
pub fn discovery_shared(_lib_name: &str) -> String {
    String::from("// discovery_shared placeholder (platform helpers go here)")
}

/// Discovery installer stub template (placeholder)
pub fn discovery_install_stub(_lib_name: &str) -> String {
    String::from("// discovery_install stub — installer not generated")
}

/// Discovery installer template — falls back to the stub currently
pub fn discovery_install(lib_name: &str, _sources: &Vec<()> /* TODO: Source */) -> String {
    discovery_install_stub(lib_name)
}

/// Utility to make a safe Rust identifier for type aliases
fn sanitize_ident(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_alphanumeric() { c } else { '_' })
        .collect()
}

/// Reconstruct the full type string from FfiParam using its TypeSpec
fn reconstruct_param_type(param: &c_header_analyzer::FfiParam) -> String {
    // Use the TypeSpec's built-in renderer with full paths
    param.ty_spec.to_rust_string(true)
}

/// Reconstruct return type from function, using TypeSpec if available
fn reconstruct_return_type(func: &c_header_analyzer::FfiFunction) -> String {
    // If we have structured type info, use TypeSpec's built-in renderer
    if let Some(ref spec) = func.return_spec {
        // Use prefer_full_path=true to get fully qualified types like ::std::os::raw::c_char
        return spec.to_rust_string(true);
    }

    // Fallback: qualify C types in the base return type
    if func.return_type.starts_with("c_") && !func.return_type.contains("::") {
        format!("::core::ffi::{}", func.return_type)
    } else {
        func.return_type.clone()
    }
}

/// Detect library mapping from function prefixes
fn detect_library_mapping(
    prefix_counts: &std::collections::HashMap<String, usize>,
    primary_lib: &str,
) -> std::collections::HashMap<String, String> {
    use std::collections::HashMap;

    let mut mapping = HashMap::new();

    // Check for CUDA + cuDNN combination
    let has_cuda = prefix_counts.get("cuda").map(|&c| c > 50).unwrap_or(false);
    let has_cudnn = prefix_counts.get("cudnn").map(|&c| c > 50).unwrap_or(false);

    if has_cuda && has_cudnn {
        // Both CUDA runtime and cuDNN detected
        mapping.insert("cuda".to_string(), "cudart64_12".to_string()); // CUDA runtime library
        mapping.insert("cudnn".to_string(), primary_lib.to_string()); // cuDNN library (primary)
        return mapping;
    }

    // Single library - use primary for all
    if let Some((prefix, _)) = prefix_counts.iter().max_by_key(|(_, count)| *count) {
        mapping.insert(prefix.clone(), primary_lib.to_string());
    }

    mapping
}

/// Generate multi-library FFI with separate loaders for each detected library
fn ffi_dynamic_multi_library(
    _primary_lib_name: &str,
    ffi_info: &c_header_analyzer::FfiInfo,
    library_mapping: &std::collections::HashMap<String, String>,
) -> String {
    let mut s = String::new();
    writeln!(
        s,
        "// Auto-generated dynamic FFI shim with multi-library support"
    )
    .unwrap();
    writeln!(
        s,
        "#![allow(dead_code, non_camel_case_types, non_snake_case, non_upper_case_globals)]"
    )
    .unwrap();
    writeln!(s).unwrap();
    writeln!(
        s,
        "#[derive(Debug)]
    pub enum Error {{
        NullPointer,
        InvalidParameter,
        Specific(String),
    }}"
    )
    .unwrap();
    writeln!(s, "#[path = \"ffi_bindings.rs\"]").unwrap();
    writeln!(s, "mod ffi_bindings;").unwrap();
    writeln!(s, "pub use ffi_bindings::*;").unwrap();
    writeln!(s).unwrap();
    writeln!(
        s,
        "// Re-export Rust primitives and C FFI types for consistency"
    )
    .unwrap();
    writeln!(s, "pub use ::core::primitive::{{usize, isize, u8, u16, u32, u64, u128, i8, i16, i32, i64, i128, f32, f64}};").unwrap();
    writeln!(s, "pub use ::core::ffi::{{c_char, c_uchar, c_short, c_ushort, c_int, c_uint, c_long, c_ulong, c_longlong, c_ulonglong, c_float, c_double, c_void}};").unwrap();
    writeln!(s).unwrap();
    writeln!(s, "use once_cell::sync::OnceCell;").unwrap();
    writeln!(s, "use libloading::Library;").unwrap();
    writeln!(s, "use libloading::Symbol;").unwrap();
    writeln!(s, "use std::env;").unwrap();
    writeln!(s, "use std::path::{{Path, PathBuf}};").unwrap();
    writeln!(s).unwrap();

    // Create a loader for each library
    for (prefix, _lib_name) in library_mapping {
        let lib_var = format!("LIB_{}", prefix.to_uppercase());
        writeln!(
            s,
            "static {}: OnceCell<Library> = OnceCell::new();",
            lib_var
        )
        .unwrap();
    }
    writeln!(s).unwrap();

    // Generate library filename function
    writeln!(s, "fn get_library_filename(lib_name: &str) -> String {{").unwrap();
    writeln!(s, "    #[cfg(target_os = \"windows\")]").unwrap();
    writeln!(s, "    return format!(\"{{}}.dll\", lib_name);").unwrap();
    writeln!(s, "    #[cfg(target_os = \"macos\")]").unwrap();
    writeln!(s, "    return format!(\"lib{{}}.dylib\", lib_name);").unwrap();
    writeln!(
        s,
        "    #[cfg(all(not(target_os = \"macos\"), not(target_os = \"windows\")))]"
    )
    .unwrap();
    writeln!(s, "    return format!(\"lib{{}}.so\", lib_name);").unwrap();
    writeln!(s, "}}").unwrap();
    writeln!(s).unwrap();

    // Generate shared search function
    generate_library_search_function(&mut s);

    // Generate getter for each library
    // Separate dependencies from primary library
    let primary_prefix = library_mapping
        .iter()
        .find(|(prefix, _)| prefix.as_str() == "cudnn")
        .map(|(p, _)| p.as_str())
        .unwrap_or_else(|| {
            library_mapping
                .keys()
                .next()
                .map(|s| s.as_str())
                .unwrap_or("unknown")
        });

    for (prefix, lib_name) in library_mapping {
        let lib_var = format!("LIB_{}", prefix.to_uppercase());
        let getter_name = format!("get_lib_{}", prefix);
        let is_primary = prefix == primary_prefix;

        writeln!(s, "pub fn {}() -> &'static Library {{", getter_name).unwrap();
        writeln!(s, "    {}.get_or_init(|| {{", lib_var).unwrap();

        // If this is the primary library and there are dependencies, load them first
        if is_primary && library_mapping.len() > 1 {
            writeln!(
                s,
                "        // Load dependencies first so Windows can resolve DLL imports"
            )
            .unwrap();
            for (dep_prefix, _) in library_mapping {
                if dep_prefix != prefix {
                    writeln!(s, "        let _ = get_lib_{}();", dep_prefix).unwrap();
                }
            }
            writeln!(s).unwrap();
        }

        writeln!(s, "        let path = find_library_path(\"{}\")", &lib_name).unwrap();
        writeln!(s, "            .expect(\"Failed to find {}\");", lib_name).unwrap();
        writeln!(
            s,
            "        unsafe {{ Library::new(&path).expect(\"Failed to load {}\") }}",
            lib_name
        )
        .unwrap();
        writeln!(s, "    }})").unwrap();
        writeln!(s, "}}").unwrap();
        writeln!(s).unwrap();
    }

    // Generate wrapper functions
    for func in &ffi_info.functions {
        if func.name.starts_with("__") {
            continue; // Skip internal functions
        }

        // Determine which library this function belongs to
        let lib_getter = if func.name.starts_with("cudnn") {
            "get_lib_cudnn"
        } else if func.name.starts_with("cuda") {
            "get_lib_cuda"
        } else {
            continue; // Skip unknown prefixes
        };

        let params_sig = func
            .params
            .iter()
            .map(|p| format!("{}: {}", p.name, reconstruct_param_type(p)))
            .collect::<Vec<_>>()
            .join(", ");

        let args_list = func
            .params
            .iter()
            .map(|p| p.name.clone())
            .collect::<Vec<_>>()
            .join(", ");

        let alias = sanitize_ident(&format!("{}_fn", func.name));
        let ret = reconstruct_return_type(func);

        if params_sig.is_empty() {
            writeln!(
                s,
                "type {alias} = unsafe extern \"C\" fn() -> {ret};",
                alias = alias,
                ret = ret
            )
            .unwrap();
            writeln!(
                s,
                "pub unsafe fn {name}() -> {ret} {{",
                name = func.name,
                ret = ret
            )
            .unwrap();
            writeln!(s, "    let sym: Symbol<{alias}> = unsafe {{ {}().get(b\"{name}\\0\").expect(\"Missing symbol\") }};", lib_getter, alias = alias, name = func.name).unwrap();
            writeln!(s, "    unsafe {{ (*sym)() }}").unwrap();
            writeln!(s, "}}\n").unwrap();
        } else {
            writeln!(
                s,
                "type {alias} = unsafe extern \"C\" fn({params}) -> {ret};",
                alias = alias,
                params = params_sig,
                ret = ret
            )
            .unwrap();
            writeln!(
                s,
                "pub unsafe fn {name}({params}) -> {ret} {{",
                name = func.name,
                params = params_sig,
                ret = ret
            )
            .unwrap();
            writeln!(s, "    let sym: Symbol<{alias}> = unsafe {{ {}().get(b\"{name}\\0\").expect(\"Missing symbol\") }};", lib_getter, alias = alias, name = func.name).unwrap();
            if args_list.is_empty() {
                writeln!(s, "    unsafe {{ (*sym)() }}").unwrap();
            } else {
                writeln!(s, "    unsafe {{ (*sym)({args}) }}", args = args_list).unwrap();
            }
            writeln!(s, "}}\n").unwrap();
        }
    }
    s
}

fn generate_library_search_function(s: &mut String) {
    writeln!(
        s,
        "fn find_library_path(lib_name: &str) -> Result<PathBuf, String> {{"
    )
    .unwrap();
    writeln!(s, "    let filename = get_library_filename(lib_name);").unwrap();
    writeln!(s).unwrap();
    writeln!(s, "    // 1. Check environment variable").unwrap();
    writeln!(s, "    let env_var = format!(\"BINDINGS_GENERAT_{{}}\" ,lib_name.to_uppercase().replace(\"-\", \"_\"));").unwrap();
    writeln!(s, "    if let Ok(p) = env::var(&env_var) {{").unwrap();
    writeln!(s, "        return Ok(PathBuf::from(p));").unwrap();
    writeln!(s, "    }}").unwrap();
    writeln!(s).unwrap();
    writeln!(
        s,
        "    // 2. Try loading from system paths (let OS find it)"
    )
    .unwrap();
    writeln!(s, "    if unsafe {{ Library::new(&filename).is_ok() }} {{").unwrap();
    writeln!(s, "        return Ok(PathBuf::from(filename));").unwrap();
    writeln!(s, "    }}").unwrap();
    writeln!(s).unwrap();
    writeln!(
        s,
        "    // 3. Check known installation paths (from database hints)"
    )
    .unwrap();
    writeln!(s, "    #[cfg(target_os = \"windows\")]").unwrap();
    writeln!(s, "    {{").unwrap();
    writeln!(s, "        let hint_paths = vec![").unwrap();
    writeln!(s, "            r\"C:\\Program Files\\NVIDIA\\CUDNN\",").unwrap();
    writeln!(
        s,
        "            r\"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.6\\bin\","
    )
    .unwrap();
    writeln!(
        s,
        "            r\"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.5\\bin\","
    )
    .unwrap();
    writeln!(
        s,
        "            r\"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.4\\bin\","
    )
    .unwrap();
    writeln!(
        s,
        "            r\"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.3\\bin\","
    )
    .unwrap();
    writeln!(
        s,
        "            r\"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.2\\bin\","
    )
    .unwrap();
    writeln!(
        s,
        "            r\"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.1\\bin\","
    )
    .unwrap();
    writeln!(
        s,
        "            r\"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.0\\bin\","
    )
    .unwrap();
    writeln!(
        s,
        "            r\"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v11.8\\bin\","
    )
    .unwrap();
    writeln!(s, "        ];").unwrap();
    writeln!(s).unwrap();
    writeln!(s, "        for hint_path in hint_paths {{").unwrap();
    writeln!(
        s,
        "            let lib_path = Path::new(hint_path).join(&filename);"
    )
    .unwrap();
    writeln!(s, "            if lib_path.exists() {{").unwrap();
    writeln!(s, "                return Ok(lib_path);").unwrap();
    writeln!(s, "            }}").unwrap();
    writeln!(s, "        }}").unwrap();
    writeln!(s, "    }}").unwrap();
    writeln!(s).unwrap();
    writeln!(
        s,
        "    // 4. Search common installation directories recursively"
    )
    .unwrap();
    writeln!(s, "    #[cfg(target_os = \"windows\")]").unwrap();
    writeln!(s, "    {{").unwrap();
    writeln!(
        s,
        "        fn search_for_lib(dir: &Path, filename: &str) -> Option<PathBuf> {{"
    )
    .unwrap();
    writeln!(
        s,
        "            if let Ok(entries) = std::fs::read_dir(dir) {{"
    )
    .unwrap();
    writeln!(s, "                for entry in entries.flatten() {{").unwrap();
    writeln!(s, "                    let path = entry.path();").unwrap();
    writeln!(s, "                    if path.is_dir() {{").unwrap();
    writeln!(
        s,
        "                        let lib_path = path.join(filename);"
    )
    .unwrap();
    writeln!(s, "                        if lib_path.exists() {{").unwrap();
    writeln!(s, "                            return Some(lib_path);").unwrap();
    writeln!(s, "                        }}").unwrap();
    writeln!(
        s,
        "                        if let Some(found) = search_for_lib(&path, filename) {{"
    )
    .unwrap();
    writeln!(s, "                            return Some(found);").unwrap();
    writeln!(s, "                        }}").unwrap();
    writeln!(s, "                    }}").unwrap();
    writeln!(s, "                }}").unwrap();
    writeln!(s, "            }}").unwrap();
    writeln!(s, "            None").unwrap();
    writeln!(s, "        }}").unwrap();
    writeln!(s).unwrap();
    writeln!(s, "        let search_paths = vec![r\"C:\\Program Files\\NVIDIA\", r\"C:\\Program Files (x86)\\NVIDIA\"];").unwrap();
    writeln!(s, "        for base in search_paths {{").unwrap();
    writeln!(
        s,
        "            if let Some(path) = search_for_lib(Path::new(base), &filename) {{"
    )
    .unwrap();
    writeln!(s, "                return Ok(path);").unwrap();
    writeln!(s, "            }}").unwrap();
    writeln!(s, "        }}").unwrap();
    writeln!(s).unwrap();
    writeln!(s, "        // 5. Search user home directory").unwrap();
    writeln!(
        s,
        "        if let Ok(home_dir) = std::env::var(\"USERPROFILE\") {{"
    )
    .unwrap();
    writeln!(
        s,
        "            if let Some(path) = search_for_lib(Path::new(&home_dir), &filename) {{"
    )
    .unwrap();
    writeln!(s, "                return Ok(path);").unwrap();
    writeln!(s, "            }}").unwrap();
    writeln!(s, "        }}").unwrap();
    writeln!(s).unwrap();
    writeln!(
        s,
        "        // 6. Last resort: search entire C: drive (may be slow)"
    )
    .unwrap();
    writeln!(
        s,
        "        if let Some(path) = search_for_lib(Path::new(r\"C:\\\"), &filename) {{"
    )
    .unwrap();
    writeln!(s, "            return Ok(path);").unwrap();
    writeln!(s, "        }}").unwrap();
    writeln!(s, "    }}").unwrap();
    writeln!(s).unwrap();
    writeln!(
        s,
        "    Err(format!(\"Could not find {{}} in any search path: environment vars, system, hints, recursively, or entire C drive\", filename))"
    )
    .unwrap();
    writeln!(s, "}}").unwrap();
    writeln!(s).unwrap();
}

/// Dynamic FFI shim template — emits `src/ffi.rs` content that:
/// - Re-exports `ffi_bindings.rs` types
/// - Provides a runtime loader
/// - Emits typed wrappers that call `lib.get::<libloading::Symbol<...>>()`
pub fn ffi_dynamic(lib_name: &str, ffi_info: &c_header_analyzer::FfiInfo) -> String {
    // Detect if we have functions from multiple libraries by analyzing prefixes
    use std::collections::HashMap;

    let mut prefix_counts: HashMap<String, usize> = HashMap::new();
    for func in &ffi_info.functions {
        // Extract prefix (up to first capital letter after lowercase letters or underscore)
        let prefix = if func.name.starts_with("cudnn") {
            "cudnn".to_string()
        } else if func.name.starts_with("cuda") {
            "cuda".to_string()
        } else if func.name.starts_with("cu") {
            "cu".to_string()
        } else if func.name.starts_with("__") {
            continue; // Skip internal functions
        } else {
            // Use first word before camel case or underscore
            func.name
                .split(|c: char| c == '_' || c.is_uppercase())
                .next()
                .unwrap_or("")
                .to_lowercase()
        };

        if !prefix.is_empty() {
            *prefix_counts.entry(prefix).or_insert(0) += 1;
        }
    }

    // Determine library mapping based on prefixes
    let library_mapping = detect_library_mapping(&prefix_counts, lib_name);

    if library_mapping.len() > 1 {
        eprintln!("=== MULTI-LIBRARY DETECTION ===");
        eprintln!("Detected {} libraries:", library_mapping.len());
        for (prefix, lib) in &library_mapping {
            let count = prefix_counts.get(prefix).unwrap_or(&0);
            eprintln!(
                "  {} functions with prefix '{}' → library '{}'",
                count, prefix, lib
            );
        }
        return ffi_dynamic_multi_library(lib_name, ffi_info, &library_mapping);
    }

    let mut s = String::new();
    writeln!(
        s,
        "// Auto-generated dynamic FFI shim for {name}",
        name = lib_name
    )
    .unwrap();
    writeln!(
        s,
        "#![allow(dead_code, non_camel_case_types, non_snake_case, non_upper_case_globals)]"
    )
    .unwrap();
    writeln!(s).unwrap();
    writeln!(
        s,
        "#[derive(Debug)]
    pub enum Error {{
        NullPointer,
        InvalidParameter,
        Specific(String),
    }}"
    )
    .unwrap();
    // Re-export bindgen output so types are available as `ffi_bindings_gen_rust::ffi::Type`
    writeln!(s, "#[path = \"ffi_bindings.rs\"]").unwrap();
    writeln!(s, "mod ffi_bindings;").unwrap();
    writeln!(s, "pub use ffi_bindings::*;").unwrap();
    writeln!(s).unwrap();

    // Re-export Rust primitive types and C FFI types so they can be used as ffi::usize etc.
    writeln!(
        s,
        "// Re-export Rust primitives and C FFI types for consistency"
    )
    .unwrap();
    writeln!(s, "pub use ::core::primitive::{{usize, isize, u8, u16, u32, u64, u128, i8, i16, i32, i64, i128, f32, f64}};").unwrap();
    writeln!(s, "pub use ::core::ffi::{{c_char, c_uchar, c_short, c_ushort, c_int, c_uint, c_long, c_ulong, c_longlong, c_ulonglong, c_float, c_double, c_void}};").unwrap();
    writeln!(s).unwrap();

    // Imports for runtime loader
    writeln!(s, "use once_cell::sync::OnceCell;").unwrap();
    writeln!(s, "use libloading::Library;").unwrap();
    writeln!(s, "use libloading::Symbol;").unwrap();
    writeln!(s, "use std::env;").unwrap();
    writeln!(s, "use std::path::{{Path, PathBuf}};").unwrap();
    writeln!(s).unwrap();

    // find_library and singleton
    writeln!(s, "static LIB: OnceCell<Library> = OnceCell::new();").unwrap();
    writeln!(s).unwrap();

    writeln!(s, "fn get_library_filename() -> String {{").unwrap();
    writeln!(
        s,
        "    #[cfg(target_os = \"windows\")]\n    return format!(\"{{}}.dll\", \"{name}\");",
        name = lib_name
    )
    .unwrap();
    writeln!(
        s,
        "    #[cfg(target_os = \"macos\")]\n    return format!(\"lib{{}}.dylib\", \"{name}\");",
        name = lib_name
    )
    .unwrap();
    writeln!(s, "    #[cfg(all(not(target_os = \"macos\"), not(target_os = \"windows\")))]\n    return format!(\"lib{{}}.so\", \"{name}\");", name = lib_name).unwrap();
    writeln!(s, "}}").unwrap();
    writeln!(s).unwrap();
    writeln!(s, "fn find_library_path() -> Result<PathBuf, String> {{").unwrap();
    writeln!(s, "    let filename = get_library_filename();").unwrap();
    writeln!(s).unwrap();
    writeln!(s, "    // 1. Check environment variable").unwrap();
    writeln!(
        s,
        "    if let Ok(p) = env::var(\"BINDINGS_GENERAT_LIBRARY\") {{"
    )
    .unwrap();
    writeln!(s, "        return Ok(PathBuf::from(p));").unwrap();
    writeln!(s, "    }}").unwrap();
    writeln!(s).unwrap();
    writeln!(
        s,
        "    // 2. Try loading from system paths (let OS find it)"
    )
    .unwrap();
    writeln!(s, "    if unsafe {{ Library::new(&filename).is_ok() }} {{").unwrap();
    writeln!(s, "        return Ok(PathBuf::from(filename));").unwrap();
    writeln!(s, "    }}").unwrap();
    writeln!(s).unwrap();
    writeln!(
        s,
        "    // 3. Search common installation directories recursively"
    )
    .unwrap();
    writeln!(s, "    #[cfg(target_os = \"windows\")]").unwrap();
    writeln!(s, "    {{").unwrap();
    writeln!(
        s,
        "        fn search_for_lib(dir: &Path, filename: &str) -> Option<PathBuf> {{"
    )
    .unwrap();
    writeln!(
        s,
        "            if let Ok(entries) = std::fs::read_dir(dir) {{"
    )
    .unwrap();
    writeln!(s, "                for entry in entries.flatten() {{").unwrap();
    writeln!(s, "                    let path = entry.path();").unwrap();
    writeln!(s, "                    if path.is_dir() {{").unwrap();
    writeln!(
        s,
        "                        // Check if this directory contains the library"
    )
    .unwrap();
    writeln!(
        s,
        "                        let lib_path = path.join(filename);"
    )
    .unwrap();
    writeln!(s, "                        if lib_path.exists() {{").unwrap();
    writeln!(s, "                            return Some(lib_path);").unwrap();
    writeln!(s, "                        }}").unwrap();
    writeln!(
        s,
        "                        // Recursively search subdirectories"
    )
    .unwrap();
    writeln!(
        s,
        "                        if let Some(found) = search_for_lib(&path, filename) {{"
    )
    .unwrap();
    writeln!(s, "                            return Some(found);").unwrap();
    writeln!(s, "                        }}").unwrap();
    writeln!(s, "                    }}").unwrap();
    writeln!(s, "                }}").unwrap();
    writeln!(s, "            }}").unwrap();
    writeln!(s, "            None").unwrap();
    writeln!(s, "        }}").unwrap();
    writeln!(s).unwrap();
    writeln!(s, "        let search_paths = vec![").unwrap();
    writeln!(s, "            r\"C:\\Program Files\\NVIDIA\",").unwrap();
    writeln!(s, "            r\"C:\\Program Files (x86)\\NVIDIA\",").unwrap();
    writeln!(s, "        ];").unwrap();
    writeln!(s, "        for base in search_paths {{").unwrap();
    writeln!(
        s,
        "            if let Some(path) = search_for_lib(Path::new(base), &filename) {{"
    )
    .unwrap();
    writeln!(s, "                return Ok(path);").unwrap();
    writeln!(s, "            }}").unwrap();
    writeln!(s, "        }}").unwrap();
    writeln!(s, "    }}").unwrap();
    writeln!(s).unwrap();
    writeln!(s, "    Err(format!(\"Could not find {{}} in system paths or NVIDIA directories. Set BINDINGS_GENERAT_LIBRARY to the full path.\", filename))").unwrap();
    writeln!(s, "}}").unwrap();
    writeln!(s).unwrap();

    writeln!(s, "pub fn get_lib() -> &'static Library {{").unwrap();
    writeln!(s, "    LIB.get_or_init(|| {{").unwrap();
    writeln!(s, "        let path = find_library_path()").unwrap();
    writeln!(s, "            .expect(\"Failed to find library\");").unwrap();
    writeln!(
        s,
        "        unsafe {{ Library::new(&path).expect(\"Failed to load shared library\") }}"
    )
    .unwrap();
    writeln!(s, "    }})").unwrap();
    writeln!(s, "}}").unwrap();
    writeln!(s).unwrap();

    // For each FFI function, emit a typed wrapper that looks up the symbol at call time
    for func in &ffi_info.functions {
        // Debug output for cudaGetErrorName
        if func.name == "cudaGetErrorName" {
            eprintln!("DEBUG cudaGetErrorName:");
            eprintln!("  return_type: {}", func.return_type);
            if let Some(ref spec) = func.return_spec {
                eprintln!(
                    "  return_spec.to_rust_string(true): {}",
                    spec.to_rust_string(true)
                );
            }
        }

        // Build parameter signature and argument list
        // Note: Must reconstruct full type including pointer decorators
        let params_sig = func
            .params
            .iter()
            .map(|p| {
                let full_ty = reconstruct_param_type(p);
                format!("{}: {}", p.name, full_ty)
            })
            .collect::<Vec<_>>()
            .join(", ");
        let args_list = func
            .params
            .iter()
            .map(|p| p.name.clone())
            .collect::<Vec<_>>()
            .join(", ");

        // Sanitize a type name for the symbol alias
        let alias = sanitize_ident(&format!("{}_fn", func.name));

        // Reconstruct the return type with proper qualification and pointer decorators
        let ret = reconstruct_return_type(func);

        // Emit the type alias for the symbol
        if params_sig.is_empty() {
            writeln!(
                s,
                "type {alias} = unsafe extern \"C\" fn() -> {ret};",
                alias = alias,
                ret = ret
            )
            .unwrap();
            writeln!(
                s,
                "pub unsafe fn {name}() -> {ret} {{",
                name = func.name,
                ret = ret
            )
            .unwrap();
            writeln!(s, "    let sym: Symbol<{alias}> = unsafe {{ get_lib().get(b\"{name}\\0\").expect(\"Missing symbol\") }};", alias = alias, name = func.name).unwrap();
            writeln!(s, "    unsafe {{ (*sym)() }}").unwrap();
            writeln!(s, "}}\n").unwrap();
        } else {
            writeln!(
                s,
                "type {alias} = unsafe extern \"C\" fn({params}) -> {ret};",
                alias = alias,
                params = params_sig,
                ret = ret
            )
            .unwrap();
            writeln!(
                s,
                "pub unsafe fn {name}({params}) -> {ret} {{",
                name = func.name,
                params = params_sig,
                ret = ret
            )
            .unwrap();
            writeln!(s, "    let sym: Symbol<{alias}> = unsafe {{ get_lib().get(b\"{name}\\0\").expect(\"Missing symbol\") }};", alias = alias, name = func.name).unwrap();
            if args_list.is_empty() {
                writeln!(s, "    unsafe {{ (*sym)() }}").unwrap();
            } else {
                writeln!(s, "    unsafe {{ (*sym)({args}) }}", args = args_list).unwrap();
            }
            writeln!(s, "}}\n").unwrap();
        }
    }
    s
}
