// Re-export types and parsing from c_header_analyzer
pub use c_header_analyzer::{
    FfiConstant, FfiEnum, FfiEnumVariant, FfiField, FfiFunction, FfiInfo, FfiParam, FfiType,
    TypeSpec, parse_ffi_bindings,
};
