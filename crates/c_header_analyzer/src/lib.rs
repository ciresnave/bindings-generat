//! C header analysis crate
//!
//! This crate provides a small library and CLI to analyze C header files
//! (via `bindgen`) and emit a JSON representation of the discovered FFI
//! surface. The output schema is intentionally simple and matches the
//! `FfiInfo` structure used by the generator, so it can be consumed by
//! downstream tools (unsafe bindings generation and safe wrapper
//! generation).

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// A small, structured representation of a parsed type expression.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArraySpec {
    /// The exact source string parsed for the array type.
    pub parsed_from: String,
    /// Optional length for fixed-size C arrays (None for slices).
    pub len: Option<usize>,
    /// Element type spec.
    pub elem: Box<TypeSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionPointerSpec {
    /// The exact source string parsed for the function pointer.
    pub parsed_from: String,
    /// Parameter types.
    pub params: Vec<TypeSpec>,
    /// Return type.
    pub ret: Box<TypeSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TypeSpec {
    /// The exact source string this TypeSpec was parsed from.
    pub parsed_from: String,
    /// The base identifier (e.g. `cudnnContext` for `*mut cudnnContext`).
    /// `None` for non-path-first types (e.g. bare fn pointers).
    pub base: Option<String>,
    /// Full path for path types (e.g. `std::os::raw::c_char`).
    /// `None` when not applicable.
    pub full_path: Option<String>,
    /// Number of pointer indirections.
    pub pointer_depth: usize,
    /// Mutability flags for each pointer level (len == pointer_depth).
    pub pointer_mut: Vec<bool>,
    /// Qualifiers observed on the type (e.g. `const`).
    pub qualifiers: Vec<String>,
    /// Optional array information.
    pub array: Option<ArraySpec>,
    /// Optional function-pointer information.
    pub fn_ptr: Option<FunctionPointerSpec>,
}

impl TypeSpec {
    /// Render a canonical Rust-like string for this TypeSpec.
    ///
    /// If `prefer_full_path` is true and `full_path` is available, the
    /// renderer will use the full path (e.g. `std::os::raw::c_char`) instead
    /// of the short `base` identifier. Pointer mutability is rendered from
    /// outermost -> innermost (e.g. `*mut *const T`).
    pub fn to_rust_string(&self, prefer_full_path: bool) -> String {
        // helper that renders the core (non-pointer) representation
        fn core_repr(ts: &TypeSpec, prefer_full: bool) -> String {
            if let Some(arr) = &ts.array {
                let elem = arr.elem.to_rust_string(prefer_full);
                if let Some(len) = arr.len {
                    return format!("[{}; {}]", elem, len);
                } else {
                    return format!("[{}]", elem);
                }
            }

            if let Some(fp) = &ts.fn_ptr {
                let params = fp
                    .params
                    .iter()
                    .map(|p| p.to_rust_string(prefer_full))
                    .collect::<Vec<_>>()
                    .join(", ");
                let ret = fp.ret.to_rust_string(prefer_full);
                return format!("fn({}) -> {}", params, ret);
            }

            if prefer_full {
                if let Some(full) = &ts.full_path {
                    return full.clone();
                }
                if let Some(base) = &ts.base {
                    return base.clone();
                }
            } else {
                if let Some(base) = &ts.base {
                    return base.clone();
                }
                if let Some(full) = &ts.full_path {
                    return full.clone();
                }
            }

            ts.parsed_from.clone()
        }

        let mut out = String::new();
        // pointer_mut is ordered outermost -> innermost
        for &is_mut in &self.pointer_mut {
            if is_mut {
                out.push_str("*mut ");
            } else {
                out.push_str("*const ");
            }
        }

        out.push_str(&core_repr(self, prefer_full_path));
        out
    }
}

impl fmt::Display for TypeSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_rust_string(true))
    }
}

/// Parsed FFI information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FfiInfo {
    pub functions: Vec<FfiFunction>,
    pub types: Vec<FfiType>,
    pub enums: Vec<FfiEnum>,
    pub constants: Vec<FfiConstant>,
    pub opaque_types: Vec<String>,
    pub dependencies: Vec<String>,
    /// Type aliases (e.g., "cudnnHandle_t" -> TypeSpec for `*mut cudnnContext`)
    pub type_aliases: HashMap<String, TypeSpec>,
    /// Detected libraries with their associated declarations and enrichment
    pub libraries: Vec<LibraryInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FfiFunction {
    /// The exact source string parsed for this function (for debugging).
    pub parsed_from: String,
    pub name: String,
    pub params: Vec<FfiParam>,
    /// Base return type (e.g. `cudnnStatus_t`), without pointer decorators.
    pub return_type: String,
    /// Structured return type information (pointers, qualifiers, arrays, fn ptrs).
    pub return_spec: Option<TypeSpec>,
    pub docs: Option<String>,
    /// Which library declared this function (detected from header path or prefix)
    pub source_library: Option<String>,
    /// Which header file declared this function
    pub source_file: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FfiParam {
    /// Exact source string parsed for this parameter.
    pub parsed_from: String,
    pub name: String,
    /// Base type (e.g. `::std::os::raw::c_char`) with normalized path if available.
    pub ty: String,
    /// Number of pointer indirections (0 for non-pointer types).
    pub pointer_depth: usize,
    /// Mutability flags per pointer level (len == pointer_depth).
    pub pointer_mut: Vec<bool>,
    /// Full parsed TypeSpec for this parameter.
    pub ty_spec: TypeSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FfiType {
    /// Exact source string parsed for this type (struct decl or alias).
    pub parsed_from: String,
    pub name: String,
    pub is_opaque: bool,
    pub docs: Option<String>,
    pub fields: Vec<FfiField>,
    /// Which library declared this type
    pub source_library: Option<String>,
    /// Which header file declared this type
    pub source_file: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FfiField {
    /// Exact source string parsed for this field.
    pub parsed_from: String,
    pub name: String,
    pub ty: String,
    /// Structured type information for this field.
    pub ty_spec: TypeSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FfiEnum {
    /// Exact source string parsed for this enum.
    pub parsed_from: String,
    pub name: String,
    pub variants: Vec<FfiEnumVariant>,
    pub docs: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FfiEnumVariant {
    /// Exact source string parsed for this variant.
    pub parsed_from: String,
    pub name: String,
    pub value: Option<i64>,
    pub docs: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FfiConstant {
    /// Exact source string parsed for this constant.
    pub parsed_from: String,
    pub name: String,
    /// The literal/text value of the constant (expression as string).
    pub value: String,
    /// Base type of the constant (e.g. `u32`).
    pub ty: String,
    /// Structured type information for the constant's type.
    pub ty_spec: TypeSpec,
}

impl Default for FfiInfo {
    fn default() -> Self {
        Self::new()
    }
}

impl FfiInfo {
    pub fn new() -> Self {
        Self {
            functions: Vec::new(),
            types: Vec::new(),
            enums: Vec::new(),
            constants: Vec::new(),
            opaque_types: Vec::new(),
            dependencies: Vec::new(),
            type_aliases: HashMap::new(),
            libraries: Vec::new(),
        }
    }
}

// ============================================================================
// Library Discovery & Tracking
// ============================================================================

/// Early-stage library information, populated before and during FFI analysis.
/// This is the authoritative source for library metadata that gets enriched
/// throughout the discovery and analysis process.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LibraryInfo {
    /// Library name (e.g., "cuda", "cudnn")
    pub name: String,
    
    /// Header files associated with this library
    pub headers: Vec<PathBuf>,
    
    /// Library version if detected
    pub version: Option<String>,
    
    /// Homepage/repository URL (populated during discovery)
    pub homepage: Option<String>,
    
    /// Documentation URL or summary (populated during discovery)
    pub documentation: Option<String>,
    
    /// License information (populated during discovery)
    pub license: Option<String>,
    
    /// Crates.io information if this is a known crate (populated during discovery)
    pub crate_info: Option<CrateInfo>,
    
    /// Functions belonging to this library (populated during parsing)
    pub functions: Vec<String>,
    
    /// Types belonging to this library (populated during parsing)
    pub types: Vec<String>,
}

/// Information from crates.io or similar registry
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrateInfo {
    pub crate_name: String,
    pub latest_version: Option<String>,
    pub downloads: Option<u64>,
    pub repository: Option<String>,
}

impl LibraryInfo {
    /// Create a new LibraryInfo with minimal information
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            headers: Vec::new(),
            version: None,
            homepage: None,
            documentation: None,
            license: None,
            crate_info: None,
            functions: Vec::new(),
            types: Vec::new(),
        }
    }
    
    /// Add a header file to this library
    pub fn add_header(&mut self, header: PathBuf) {
        if !self.headers.contains(&header) {
            self.headers.push(header);
        }
    }
    
    /// Record that a function belongs to this library
    pub fn add_function(&mut self, function_name: String) {
        if !self.functions.contains(&function_name) {
            self.functions.push(function_name);
        }
    }
    
    /// Record that a type belongs to this library
    pub fn add_type(&mut self, type_name: String) {
        if !self.types.contains(&type_name) {
            self.types.push(type_name);
        }
    }
}

/// Discover libraries from header files before parsing.
/// This creates initial LibraryInfo entries that will be enriched during analysis.
pub fn discover_libraries_from_headers(headers: &[PathBuf]) -> Vec<LibraryInfo> {
    let mut libraries: HashMap<String, LibraryInfo> = HashMap::new();
    
    for header in headers {
        if let Some(lib_name) = extract_library_from_path(header) {
            libraries
                .entry(lib_name.clone())
                .or_insert_with(|| LibraryInfo::new(lib_name))
                .add_header(header.clone());
        }
    }
    
    let mut result: Vec<LibraryInfo> = libraries.into_values().collect();
    result.sort_by(|a, b| a.name.cmp(&b.name));
    result
}

// --- Parsing of bindgen-generated Rust bindings ---

use quote::quote;
use syn::{File, ForeignItem, ForeignItemFn, Item, ItemEnum, ItemStruct, ItemType};

/// Parse the generated FFI bindings to extract information
pub fn parse_ffi_bindings(bindings_code: &str) -> Result<FfiInfo> {
    parse_ffi_bindings_with_libraries(bindings_code, &HashMap::new(), &mut Vec::new())
}

/// Parse FFI bindings with source map and library tracking
fn parse_ffi_bindings_with_libraries(
    bindings_code: &str,
    source_map: &HashMap<String, PathBuf>,
    libraries: &mut Vec<LibraryInfo>,
) -> Result<FfiInfo> {
    // Parse the generated Rust code using `syn`.
    let syntax_tree: File =
        syn::parse_str(bindings_code).context("Failed to parse generated bindings as Rust code")?;

    let mut ffi_info = FfiInfo::new();

    for item in syntax_tree.items {
        match item {
            Item::ForeignMod(foreign_mod) => {
                for foreign_item in foreign_mod.items {
                    if let ForeignItem::Fn(func) = foreign_item
                        && let Some(ffi_func) = parse_foreign_function(func)
                    {
                        ffi_info.functions.push(ffi_func);
                    }
                }
            }
            Item::Struct(item_struct) => {
                if let Some(ffi_type) = parse_struct(item_struct) {
                    ffi_info.types.push(ffi_type);
                }
            }
            Item::Enum(item_enum) => {
                if let Some(ffi_enum) = parse_enum(item_enum) {
                    ffi_info.enums.push(ffi_enum);
                }
            }
            Item::Type(item_type) => {
                // Store the type alias mapping
                let alias_name = item_type.ident.to_string();
                let ty = &*item_type.ty;
                let spec = parse_type_spec(ty);
                ffi_info.type_aliases.insert(alias_name.clone(), spec);

                // Also check if this is an opaque type
                if is_opaque_type(&item_type) {
                    ffi_info.opaque_types.push(alias_name);
                }
            }
            Item::Const(item_const) => {
                let parsed = quote!(#item_const).to_string();
                // Try to extract a clean literal value (e.g. 13000) when possible
                let expr = &*item_const.expr;
                let value_str = match expr {
                    syn::Expr::Lit(expr_lit) => match &expr_lit.lit {
                        syn::Lit::Int(lit_int) => lit_int.base10_digits().to_string(),
                        syn::Lit::Float(lit_float) => lit_float.base10_digits().to_string(),
                        syn::Lit::Str(lit_str) => lit_str.value(),
                        other => quote!(#other).to_string(),
                    },
                    syn::Expr::Unary(unary) => {
                        // handle negative integer literals like `-1`
                        if let syn::UnOp::Neg(_) = unary.op {
                            if let syn::Expr::Lit(inner_lit) = &*unary.expr {
                                if let syn::Lit::Int(lit_int) = &inner_lit.lit {
                                    format!("-{}", lit_int.base10_digits())
                                } else {
                                    quote!(#expr).to_string()
                                }
                            } else {
                                quote!(#expr).to_string()
                            }
                        } else {
                            quote!(#expr).to_string()
                        }
                    }
                    _ => quote!(#expr).to_string(),
                };

                let ty_spec = parse_type_spec(&item_const.ty);
                let ty_base = ty_spec
                    .base
                    .clone()
                    .unwrap_or_else(|| ty_spec.parsed_from.clone());

                ffi_info.constants.push(FfiConstant {
                    parsed_from: parsed.clone(),
                    name: item_const.ident.to_string(),
                    value: value_str,
                    ty: ty_base,
                    ty_spec,
                });
            }
            _ => {}
        }
    }

    // Detect external library dependencies by analyzing function name prefixes
    ffi_info.dependencies = detect_dependencies(&ffi_info.functions);

    // Populate library tracking - enriches LibraryInfo and stores directly in FfiInfo
    // Single source of truth: LibraryInfo is the authoritative library metadata
    populate_library_tracking(&mut ffi_info, source_map, libraries);

    Ok(ffi_info)
}

/// Detect external library dependencies by analyzing function name prefixes
fn detect_dependencies(functions: &[FfiFunction]) -> Vec<String> {
    use std::collections::HashMap;

    let known_prefixes: HashMap<&str, &str> = [
        ("cuda", "cuda"),
        ("cublas", "cublas"),
        ("cufft", "cufft"),
        ("curand", "curand"),
        ("cusparse", "cusparse"),
        ("cusolver", "cusolver"),
        ("nvjpeg", "nvjpeg"),
        ("npp", "npp"),
    ]
    .iter()
    .copied()
    .collect();

    let mut prefix_counts: HashMap<String, usize> = HashMap::new();

    for func in functions {
        let func_name = func.name.to_lowercase();
        for prefix in known_prefixes.keys() {
            if func_name.starts_with(prefix) {
                *prefix_counts.entry(prefix.to_string()).or_insert(0) += 1;
                break;
            }
        }
    }

    let mut dependencies: Vec<String> = prefix_counts
        .iter()
        .filter(|(_, count)| **count >= 5)
        .map(|(prefix, _)| known_prefixes.get(prefix.as_str()).unwrap().to_string())
        .collect();

    dependencies.sort();
    dependencies.dedup();
    dependencies
}

/// ParseCallbacks implementation that tracks source file locations during bindgen
/// Note: Currently unused because bindgen's ParseCallbacks API doesn't expose source locations
/// Keeping this structure for future enhancement when/if bindgen adds source tracking
#[derive(Debug, Clone)]
#[allow(dead_code)]
struct SourceTrackingCallbacks {
    /// Map from item name (function/type) to source file path
    source_map: Arc<Mutex<HashMap<String, PathBuf>>>,
}

impl SourceTrackingCallbacks {
    fn new() -> Self {
        Self {
            source_map: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    #[allow(dead_code)]
    fn get_source_map(&self) -> HashMap<String, PathBuf> {
        self.source_map.lock().unwrap().clone()
    }
}

impl bindgen::callbacks::ParseCallbacks for SourceTrackingCallbacks {
    // Note: bindgen's ParseCallbacks API doesn't directly expose source locations
    // We'll use a different strategy: analyze header file patterns
}

/// Populate library tracking by associating functions/types with LibraryInfo.
/// Updates the LibraryInfo entries and populates FfiInfo.libraries summary.
/// This runs DURING parsing to incrementally build library associations.
fn populate_library_tracking(
    ffi_info: &mut FfiInfo,
    source_map: &HashMap<String, PathBuf>,
    libraries: &mut Vec<LibraryInfo>,
) {
    use std::collections::HashMap;

    // Build a lookup map from library name to LibraryInfo
    let mut lib_map: HashMap<String, &mut LibraryInfo> = libraries
        .iter_mut()
        .map(|lib| (lib.name.clone(), lib))
        .collect();

    // If no libraries were discovered, create them on the fly (backwards compatibility)
    let mut discovered_libs: HashMap<String, LibraryInfo> = HashMap::new();

    // Process functions - use source_map if available, otherwise fall back to prefix detection
    for func in &mut ffi_info.functions {
        // Try to get source file from source_map
        let source_file = source_map.get(&func.name).cloned();
        
        let library_name = if let Some(ref file_path) = source_file {
            func.source_file = Some(file_path.clone());
            extract_library_from_path(file_path)
        } else {
            // Fallback: try prefix-based detection for backwards compatibility
            extract_library_from_function_name(&func.name)
        };
        
        if let Some(ref lib_name) = library_name {
            func.source_library = Some(lib_name.clone());
            
            // Update LibraryInfo or create new one
            if let Some(lib_info) = lib_map.get_mut(lib_name) {
                lib_info.add_function(func.name.clone());
            } else if let Some(lib_info) = discovered_libs.get_mut(lib_name) {
                lib_info.add_function(func.name.clone());
            } else {
                let mut new_lib = LibraryInfo::new(lib_name.clone());
                new_lib.add_function(func.name.clone());
                discovered_libs.insert(lib_name.clone(), new_lib);
            }
        }
    }

    // Process types similarly
    for ty in &mut ffi_info.types {
        let source_file = source_map.get(&ty.name).cloned();
        
        let library_name = if let Some(ref file_path) = source_file {
            ty.source_file = Some(file_path.clone());
            extract_library_from_path(file_path)
        } else {
            // Fallback: try prefix-based detection
            extract_library_from_type_name(&ty.name)
        };
        
        if let Some(ref lib_name) = library_name {
            ty.source_library = Some(lib_name.clone());
            
            // Update LibraryInfo or create new one
            if let Some(lib_info) = lib_map.get_mut(lib_name) {
                lib_info.add_type(ty.name.clone());
            } else if let Some(lib_info) = discovered_libs.get_mut(lib_name) {
                lib_info.add_type(ty.name.clone());
            } else {
                let mut new_lib = LibraryInfo::new(lib_name.clone());
                new_lib.add_type(ty.name.clone());
                discovered_libs.insert(lib_name.clone(), new_lib);
            }
        }
    }
    
    // Add any newly discovered libraries to the main list
    for (_, lib) in discovered_libs {
        libraries.push(lib);
    }
    
    // Store LibraryInfo directly in FfiInfo - single source of truth
    ffi_info.libraries = libraries.clone();
}

/// Extract library name from a header file path
/// e.g., "cudnn.h" -> Some("cudnn"), "/path/to/cuda_runtime.h" -> Some("cuda")
fn extract_library_from_path(path: &PathBuf) -> Option<String> {
    let file_name = path.file_name()?.to_str()?;
    
    // Remove extension
    let name_without_ext = file_name.strip_suffix(".h")
        .or_else(|| file_name.strip_suffix(".hpp"))
        .unwrap_or(file_name);
    
    // Common patterns:
    // cudnn.h -> cudnn
    // cuda_runtime.h -> cuda
    // cublas_v2.h -> cublas
    // nccl.h -> nccl
    
    // Extract base library name (first component before underscore or version)
    let base_name = name_without_ext
        .split('_')
        .next()
        .unwrap_or(name_without_ext)
        .split('.')
        .next()
        .unwrap_or(name_without_ext);
    
    // Handle version suffixes (e.g., "v2")
    let clean_name = base_name.trim_end_matches(|c: char| c.is_ascii_digit());
    let clean_name = clean_name.trim_end_matches('v');
    
    if clean_name.is_empty() {
        None
    } else {
        Some(clean_name.to_lowercase())
    }
}

/// Fallback: Extract library name from function name using known prefixes
fn extract_library_from_function_name(func_name: &str) -> Option<String> {
    let lower_name = func_name.to_lowercase();
    let known_prefixes = [
        "cudnn", "cuda", "cublas", "cufft", "curand",
        "cusparse", "cusolver", "nccl", "nvrtc", "npp"
    ];
    
    for prefix in &known_prefixes {
        if lower_name.starts_with(prefix) {
            return Some(prefix.to_string());
        }
    }
    None
}

/// Fallback: Extract library name from type name using known prefixes
fn extract_library_from_type_name(type_name: &str) -> Option<String> {
    extract_library_from_function_name(type_name)
}

fn parse_foreign_function(func: ForeignItemFn) -> Option<FfiFunction> {
    let parsed = quote!(#func).to_string();
    let name = func.sig.ident.to_string();

    let params: Vec<FfiParam> = func
        .sig
        .inputs
        .iter()
        .filter_map(|arg| {
            if let syn::FnArg::Typed(pat_type) = arg
                && let syn::Pat::Ident(pat_ident) = &*pat_type.pat
            {
                let param_name = pat_ident.ident.to_string();
                let ty = &pat_type.ty;
                let param_parsed = quote!(#pat_type).to_string();

                let ty_spec = parse_type_spec(ty);
                let ty_base = ty_spec
                    .base
                    .clone()
                    .unwrap_or_else(|| ty_spec.parsed_from.clone());

                return Some(FfiParam {
                    parsed_from: param_parsed,
                    name: param_name,
                    ty: ty_base,
                    pointer_depth: ty_spec.pointer_depth,
                    pointer_mut: ty_spec.pointer_mut.clone(),
                    ty_spec,
                });
            }
            None
        })
        .collect();

    let (return_type, return_spec) = match &func.sig.output {
        syn::ReturnType::Default => ("()".to_string(), None),
        syn::ReturnType::Type(_, ty) => {
            let spec = parse_type_spec(ty);
            let base = spec
                .base
                .clone()
                .unwrap_or_else(|| spec.parsed_from.clone());
            (base, Some(spec))
        }
    };

    let docs = extract_docs(&func.attrs);

    Some(FfiFunction {
        parsed_from: parsed,
        name,
        params,
        return_type,
        return_spec,
        docs,
        source_library: None,
        source_file: None,
    })
}

fn parse_struct(item_struct: ItemStruct) -> Option<FfiType> {
    let name = item_struct.ident.to_string();
    let docs = extract_docs(&item_struct.attrs);
    let parsed = quote!(#item_struct).to_string();

    let fields: Vec<FfiField> = match item_struct.fields {
        syn::Fields::Named(fields_named) => fields_named
            .named
            .iter()
            .map(|field| {
                let parsed_from = quote!(#field).to_string();
                let name = field.ident.as_ref().unwrap().to_string();
                let ty_spec = parse_type_spec(&field.ty);
                let ty = ty_spec
                    .base
                    .clone()
                    .unwrap_or_else(|| ty_spec.parsed_from.clone());

                FfiField {
                    parsed_from,
                    name,
                    ty,
                    ty_spec,
                }
            })
            .collect(),
        syn::Fields::Unnamed(_) => Vec::new(),
        syn::Fields::Unit => Vec::new(),
    };

    let is_opaque = fields.is_empty();

    Some(FfiType {
        parsed_from: parsed,
        name,
        is_opaque,
        docs,
        fields,
        source_library: None,
        source_file: None,
    })
}

fn parse_enum(item_enum: ItemEnum) -> Option<FfiEnum> {
    let name = item_enum.ident.to_string();
    let docs = extract_docs(&item_enum.attrs);
    let parsed = quote!(#item_enum).to_string();

    let variants: Vec<FfiEnumVariant> = item_enum
        .variants
        .iter()
        .map(|variant| {
            let variant_name = variant.ident.to_string();
            let variant_docs = extract_docs(&variant.attrs);
            let value = match &variant.discriminant {
                Some((_, expr)) => {
                    if let syn::Expr::Lit(expr_lit) = expr {
                        if let syn::Lit::Int(lit_int) = &expr_lit.lit {
                            lit_int.base10_parse::<i64>().ok()
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                None => None,
            };

            FfiEnumVariant {
                parsed_from: quote!(#variant).to_string(),
                name: variant_name,
                value,
                docs: variant_docs,
            }
        })
        .collect();

    Some(FfiEnum {
        parsed_from: parsed,
        name,
        variants,
        docs,
    })
}

fn is_opaque_type(item_type: &ItemType) -> bool {
    if let syn::Type::Path(type_path) = &*item_type.ty
        && let Some(segment) = type_path.path.segments.first()
    {
        let ident = segment.ident.to_string();
        return ident == "c_void" || ident.ends_with("_impl") || ident.ends_with("_internal");
    }
    false
}

/// Parse a syn::Type into a small, serializable TypeSpec.
fn parse_type_spec(ty: &syn::Type) -> TypeSpec {
    // Recursively parse into a TypeSpec.
    fn rec(ty: &syn::Type) -> TypeSpec {
        let parsed = quote!(#ty).to_string();

        match ty {
            syn::Type::Array(type_array) => {
                let elem_spec = rec(&type_array.elem);
                // try to extract length if literal integer
                let len = match &type_array.len {
                    syn::Expr::Lit(expr_lit) => {
                        if let syn::Lit::Int(lit_int) = &expr_lit.lit {
                            lit_int.base10_parse::<usize>().ok()
                        } else {
                            None
                        }
                    }
                    _ => None,
                };

                TypeSpec {
                    parsed_from: parsed.clone(),
                    base: elem_spec.base.clone(),
                    full_path: elem_spec.full_path.clone(),
                    pointer_depth: elem_spec.pointer_depth,
                    pointer_mut: elem_spec.pointer_mut.clone(),
                    qualifiers: elem_spec.qualifiers.clone(),
                    array: Some(ArraySpec {
                        parsed_from: parsed.clone(),
                        len,
                        elem: Box::new(elem_spec),
                    }),
                    fn_ptr: None,
                }
            }
            syn::Type::Slice(type_slice) => {
                let elem_spec = rec(&type_slice.elem);
                TypeSpec {
                    parsed_from: parsed.clone(),
                    base: elem_spec.base.clone(),
                    full_path: elem_spec.full_path.clone(),
                    pointer_depth: elem_spec.pointer_depth,
                    pointer_mut: elem_spec.pointer_mut.clone(),
                    qualifiers: elem_spec.qualifiers.clone(),
                    array: Some(ArraySpec {
                        parsed_from: parsed.clone(),
                        len: None,
                        elem: Box::new(elem_spec),
                    }),
                    fn_ptr: None,
                }
            }
            syn::Type::BareFn(barefn) => {
                // function pointer
                let params = barefn
                    .inputs
                    .iter()
                    .map(|arg| {
                        let ty = &arg.ty;
                        rec(ty)
                    })
                    .collect::<Vec<_>>();

                let ret_spec = match &barefn.output {
                    syn::ReturnType::Default => TypeSpec {
                        parsed_from: "()".to_string(),
                        base: Some("()".to_string()),
                        full_path: Some("()".to_string()),
                        pointer_depth: 0,
                        pointer_mut: Vec::new(),
                        qualifiers: Vec::new(),
                        array: None,
                        fn_ptr: None,
                    },
                    syn::ReturnType::Type(_, ty) => rec(ty),
                };

                TypeSpec {
                    parsed_from: parsed.clone(),
                    base: None,
                    full_path: None,
                    pointer_depth: 0,
                    pointer_mut: Vec::new(),
                    qualifiers: Vec::new(),
                    array: None,
                    fn_ptr: Some(FunctionPointerSpec {
                        parsed_from: parsed.clone(),
                        params,
                        ret: Box::new(ret_spec),
                    }),
                }
            }
            syn::Type::Ptr(type_ptr) => {
                let mut inner = rec(&type_ptr.elem);
                // this pointer adds one level at the front
                inner.pointer_depth += 1;
                inner.pointer_mut.insert(0, type_ptr.mutability.is_some());
                inner.parsed_from = parsed.clone();
                inner
            }
            syn::Type::Reference(type_ref) => {
                let mut inner = rec(&type_ref.elem);
                inner.pointer_depth += 1;
                inner.pointer_mut.insert(0, type_ref.mutability.is_some());
                inner.parsed_from = parsed.clone();
                inner
            }
            syn::Type::Path(type_path) => {
                let base = type_path
                    .path
                    .segments
                    .last()
                    .map(|seg| seg.ident.to_string());

                // Build a normalized full path like "std::os::raw::c_char"
                let mut parts: Vec<String> = Vec::new();
                for seg in type_path.path.segments.iter() {
                    parts.push(seg.ident.to_string());
                }
                let full = if parts.is_empty() {
                    None
                } else {
                    Some(parts.join("::"))
                };

                // crude qualifier detection (e.g. "const") using textual search
                let mut qualifiers = Vec::new();
                if parsed.contains("const ") {
                    qualifiers.push("const".to_string());
                }
                if parsed.contains("volatile") {
                    qualifiers.push("volatile".to_string());
                }

                TypeSpec {
                    parsed_from: parsed.clone(),
                    base,
                    full_path: full,
                    pointer_depth: 0,
                    pointer_mut: Vec::new(),
                    qualifiers,
                    array: None,
                    fn_ptr: None,
                }
            }
            syn::Type::Paren(tp) => rec(&tp.elem),
            syn::Type::Group(tp) => rec(&tp.elem),
            other => TypeSpec {
                parsed_from: parsed.clone(),
                base: Some(quote!(#other).to_string()),
                full_path: Some(quote!(#other).to_string()),
                pointer_depth: 0,
                pointer_mut: Vec::new(),
                qualifiers: Vec::new(),
                array: None,
                fn_ptr: None,
            },
        }
    }

    rec(ty)
}

fn extract_docs(attrs: &[syn::Attribute]) -> Option<String> {
    let mut docs = Vec::new();

    for attr in attrs {
        if attr.path().is_ident("doc")
            && let syn::Meta::NameValue(meta_name_value) = &attr.meta
            && let syn::Expr::Lit(expr_lit) = &meta_name_value.value
            && let syn::Lit::Str(lit_str) = &expr_lit.lit
        {
            docs.push(lit_str.value().trim().to_string());
        }
    }

    if docs.is_empty() {
        None
    } else {
        Some(docs.join("\n"))
    }
}

// --- High level API: generate bindings via bindgen then parse to FfiInfo ---

/// Run `bindgen` on the provided header files and return the parsed `FfiInfo`.
pub fn analyze_headers<P: AsRef<std::path::Path>>(
    headers: &[P],
    clang_args: &[String],
) -> Result<FfiInfo> {
    let (_bindings_str, ffi_info) = analyze_headers_with_raw(headers, clang_args)?;
    Ok(ffi_info)
}

/// Run `bindgen` on the provided header files and return both raw bindings and parsed `FfiInfo`.
/// This is useful when you need both the raw string output and the structured data.
pub fn analyze_headers_with_raw<P: AsRef<std::path::Path>>(
    headers: &[P],
    clang_args: &[String],
) -> Result<(String, FfiInfo)> {
    if headers.is_empty() {
        return Ok((String::new(), FfiInfo::new()));
    }

    // Step 1: Discover libraries from headers BEFORE parsing
    let header_paths: Vec<PathBuf> = headers.iter().map(|h| h.as_ref().to_path_buf()).collect();
    let mut libraries = discover_libraries_from_headers(&header_paths);

    // Create source tracking callbacks
    // Note: bindgen's ParseCallbacks don't provide source location info directly
    // We'll build a source map by analyzing which header files are being processed
    let callbacks = SourceTrackingCallbacks::new();
    
    let mut builder = bindgen::Builder::default()
        .generate_comments(true)
        .derive_default(true)
        .parse_callbacks(Box::new(callbacks.clone()));

    // Build a map of header files we're processing
    let mut header_map: HashMap<String, PathBuf> = HashMap::new();
    for header in headers {
        let path: &std::path::Path = header.as_ref();
        if let Some(file_name) = path.file_name() {
            if let Some(name_str) = file_name.to_str() {
                header_map.insert(name_str.to_string(), path.to_path_buf());
            }
        }
        builder = builder.header(path.to_string_lossy().to_string());
    }

    for arg in clang_args {
        builder = builder.clang_arg(arg.clone());
    }

    let bindings = builder
        .generate()
        .context("bindgen failed to generate bindings (is libclang available?)")?;

    let code = bindings.to_string();
    
    // For now, use header_map as our source map since bindgen doesn't expose locations
    // This will match functions to headers based on naming patterns
    let source_map = build_source_map_from_headers(&code, headers);
    
    // Step 2: Parse with library tracking - this will populate libraries with functions/types
    let info = parse_ffi_bindings_with_libraries(&code, &source_map, &mut libraries)?;
    Ok((code, info))
}

/// Build a source map by analyzing the generated code and matching with input headers
/// This is a workaround since bindgen doesn't expose source locations via ParseCallbacks
#[allow(unused_variables)]
fn build_source_map_from_headers<P: AsRef<std::path::Path>>(
    _generated_code: &str,
    headers: &[P],
) -> HashMap<String, PathBuf> {
    // For now, return empty map - source tracking will use path-based detection
    // A future enhancement could parse generated comments for source hints
    HashMap::new()
}

// note: the single `analyze_headers` API now accepts explicit clang args.

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_simple_function() {
        let code = r#"
            extern "C" {
                pub fn foo(x: i32) -> i32;
            }
        "#;

        let result = parse_ffi_bindings(code);
        assert!(result.is_ok());
        let ffi_info = result.unwrap();
        assert_eq!(ffi_info.functions.len(), 1);
        assert_eq!(ffi_info.functions[0].name, "foo");
    }
}
