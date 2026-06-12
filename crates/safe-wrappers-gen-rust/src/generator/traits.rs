//! Trait generation from detected FFI patterns.
//!
//! This module generates trait definitions and implementations from patterns
//! detected by the analyzer, enabling generic programming over FFI types.

use anyhow::Result;
use c_header_analyzer::{FfiFunction, FfiInfo};
use std::collections::HashMap;

/// Detected trait pattern
#[derive(Debug, Clone)]
pub struct TraitPattern {
    /// Trait name
    pub name: String,

    /// Methods in this trait
    pub methods: Vec<TraitMethod>,

    /// Types that implement this trait
    pub implementors: Vec<String>,

    /// Optional supertrait
    pub supertrait: Option<String>,
}

/// Method in a trait
#[derive(Debug, Clone)]
pub struct TraitMethod {
    /// Method name
    pub name: String,

    /// Parameters (name, type)
    pub parameters: Vec<(String, String)>,

    /// Return type
    pub return_type: Option<String>,

    /// Whether this has a default implementation
    pub has_default: bool,
}

/// Trait generator
pub struct TraitGenerator {
    patterns: Vec<TraitPattern>,
}

impl TraitGenerator {
    /// Create a new trait generator
    pub fn new() -> Self {
        Self {
            patterns: Vec::new(),
        }
    }

    /// Analyze FFI info and detect trait patterns
    pub fn analyze(&mut self, ffi_info: &FfiInfo) -> Result<()> {
        // Detect common interface patterns
        self.detect_interface_patterns(ffi_info)?;

        // Detect iterator-like patterns
        self.detect_iterator_patterns(ffi_info)?;

        // Detect resource patterns (Drop-like)
        self.detect_resource_patterns(ffi_info)?;

        // Detect conversion patterns (From/Into-like)
        self.detect_conversion_patterns(ffi_info)?;

        Ok(())
    }

    /// Detect interface-like patterns (types with similar method sets)
    fn detect_interface_patterns(&mut self, ffi_info: &FfiInfo) -> Result<()> {
        // Group types by their method patterns
        let mut method_groups: HashMap<Vec<String>, Vec<String>> = HashMap::new();

        for (type_name, methods) in self.get_type_methods(ffi_info) {
            let method_signatures: Vec<String> = methods
                .iter()
                .map(|m| format!("{}({})", m.name, m.params.len()))
                .collect();

            method_groups
                .entry(method_signatures.clone())
                .or_default()
                .push(type_name);
        }

        // If multiple types share the same method signatures, create a trait
        for (method_sigs, types) in method_groups {
            if types.len() >= 2 {
                // Create trait from common methods
                let trait_name = self.infer_trait_name(&types);
                let methods = self.extract_trait_methods(&method_sigs, ffi_info)?;

                self.patterns.push(TraitPattern {
                    name: trait_name,
                    methods,
                    implementors: types,
                    supertrait: None,
                });
            }
        }

        Ok(())
    }

    /// Detect iterator-like patterns
    fn detect_iterator_patterns(&mut self, ffi_info: &FfiInfo) -> Result<()> {
        for func in &ffi_info.functions {
            let name_lower = func.name.to_lowercase();

            // Check for next/hasNext pattern
            if name_lower.contains("next") || name_lower.contains("has_next") {
                // TODO: Implement iterator trait detection
            }
        }

        Ok(())
    }

    /// Detect resource management patterns
    fn detect_resource_patterns(&mut self, _ffi_info: &FfiInfo) -> Result<()> {
        // Look for create/destroy pairs that could benefit from Drop trait
        // This is already handled by RAII analysis, but could generate
        // additional traits for complex resource hierarchies
        Ok(())
    }

    /// Detect conversion patterns
    fn detect_conversion_patterns(&mut self, ffi_info: &FfiInfo) -> Result<()> {
        // Look for functions like foo_to_bar, foo_from_bar
        let mut conversions: HashMap<(String, String), String> = HashMap::new();

        for func in &ffi_info.functions {
            if let Some((from_type, to_type)) = self.parse_conversion_function(&func.name) {
                conversions.insert((from_type.clone(), to_type.clone()), func.name.clone());
            }
        }

        // Create From/Into-like traits for conversions
        for ((from_type, to_type), _func_name) in conversions {
            self.patterns.push(TraitPattern {
                name: format!("ConvertTo{}", to_type),
                methods: vec![TraitMethod {
                    name: "convert".to_string(),
                    parameters: vec![("self".to_string(), from_type.clone())],
                    return_type: Some(to_type.clone()),
                    has_default: false,
                }],
                implementors: vec![from_type],
                supertrait: None,
            });
        }

        Ok(())
    }

    /// Get methods grouped by type
    fn get_type_methods<'a>(&self, ffi_info: &'a FfiInfo) -> HashMap<String, Vec<&'a FfiFunction>> {
        let mut type_methods: HashMap<String, Vec<&'a FfiFunction>> = HashMap::new();

        for func in &ffi_info.functions {
            if let Some(first_param) = func.params.first() {
                // If first parameter is a pointer type, associate with that type
                if first_param.ty.contains('*') {
                    let type_name = first_param
                        .ty
                        .trim_start_matches("const ")
                        .trim_end_matches('*')
                        .trim()
                        .to_string();

                    type_methods.entry(type_name).or_default().push(func);
                }
            }
        }

        type_methods
    }

    /// Infer trait name from implementing types
    fn infer_trait_name(&self, types: &[String]) -> String {
        // Find common prefix
        if let Some(first) = types.first() {
            let common_prefix = types.iter().skip(1).fold(first.clone(), |acc, t| {
                acc.chars()
                    .zip(t.chars())
                    .take_while(|(a, b)| a == b)
                    .map(|(c, _)| c)
                    .collect()
            });

            if !common_prefix.is_empty() {
                return format!("{}Trait", common_prefix.trim_end_matches('_'));
            }
        }

        "CommonTrait".to_string()
    }

    /// Extract trait methods from signatures
    fn extract_trait_methods(
        &self,
        _method_sigs: &[String],
        _ffi_info: &FfiInfo,
    ) -> Result<Vec<TraitMethod>> {
        // TODO: Implement method extraction
        Ok(Vec::new())
    }

    /// Parse conversion function name
    fn parse_conversion_function(&self, name: &str) -> Option<(String, String)> {
        let name_lower = name.to_lowercase();

        // foo_to_bar pattern
        if let Some(to_pos) = name_lower.find("_to_") {
            let from = name[..to_pos].to_string();
            let to = name[to_pos + 4..].to_string();
            return Some((from, to));
        }

        // foo_from_bar pattern
        if let Some(from_pos) = name_lower.find("_from_") {
            let to = name[..from_pos].to_string();
            let from = name[from_pos + 6..].to_string();
            return Some((from, to));
        }

        None
    }

    /// Generate trait definitions
    pub fn generate_traits(&self) -> String {
        let mut output = String::new();

        output.push_str("// Generated traits from FFI patterns\n\n");

        for pattern in &self.patterns {
            output.push_str(&self.generate_trait_definition(pattern));
            output.push_str("\n\n");

            // Generate implementations for each implementor
            for implementor in &pattern.implementors {
                output.push_str(&self.generate_trait_impl(pattern, implementor));
                output.push_str("\n\n");
            }
        }

        output
    }

    /// Generate a single trait definition
    fn generate_trait_definition(&self, pattern: &TraitPattern) -> String {
        let mut trait_def = String::new();

        trait_def.push_str(&format!("/// Auto-generated trait for common patterns\n"));
        trait_def.push_str(&format!("pub trait {}", pattern.name));

        if let Some(supertrait) = &pattern.supertrait {
            trait_def.push_str(&format!(": {}", supertrait));
        }

        trait_def.push_str(" {\n");

        for method in &pattern.methods {
            trait_def.push_str(&self.generate_trait_method(method));
        }

        trait_def.push_str("}");

        trait_def
    }

    /// Generate a trait method
    fn generate_trait_method(&self, method: &TraitMethod) -> String {
        let mut method_def = String::new();

        method_def.push_str(&format!("    fn {}(", method.name));

        for (i, (param_name, param_type)) in method.parameters.iter().enumerate() {
            if i > 0 {
                method_def.push_str(", ");
            }
            method_def.push_str(&format!("{}: {}", param_name, param_type));
        }

        method_def.push(')');

        if let Some(return_type) = &method.return_type {
            method_def.push_str(&format!(" -> {}", return_type));
        }

        if method.has_default {
            method_def.push_str(" { /* default implementation */ }");
        } else {
            method_def.push(';');
        }

        method_def.push('\n');
        method_def
    }

    /// Generate trait implementation
    fn generate_trait_impl(&self, pattern: &TraitPattern, implementor: &str) -> String {
        let mut impl_def = String::new();

        impl_def.push_str(&format!("impl {} for {} {{\n", pattern.name, implementor));

        for method in &pattern.methods {
            if !method.has_default {
                impl_def.push_str(&format!("    fn {}(", method.name));

                for (i, (param_name, param_type)) in method.parameters.iter().enumerate() {
                    if i > 0 {
                        impl_def.push_str(", ");
                    }
                    impl_def.push_str(&format!("{}: {}", param_name, param_type));
                }

                impl_def.push(')');

                if let Some(return_type) = &method.return_type {
                    impl_def.push_str(&format!(" -> {}", return_type));
                }

                impl_def.push_str(" {\n");
                impl_def.push_str("        // TODO: Implement\n");
                impl_def.push_str("        unimplemented!()\n");
                impl_def.push_str("    }\n");
            }
        }

        impl_def.push('}');
        impl_def
    }
}

impl Default for TraitGenerator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_conversion_function() {
        let generator = TraitGenerator::new();

        assert_eq!(
            generator.parse_conversion_function("foo_to_bar"),
            Some(("foo".to_string(), "bar".to_string()))
        );

        assert_eq!(
            generator.parse_conversion_function("baz_from_qux"),
            Some(("qux".to_string(), "baz".to_string()))
        );

        assert_eq!(
            generator.parse_conversion_function("regular_function"),
            None
        );
    }

    #[test]
    fn test_infer_trait_name() {
        let generator = TraitGenerator::new();

        let types = vec![
            "TensorHandle".to_string(),
            "TensorDescriptor".to_string(),
            "TensorProperties".to_string(),
        ];

        let name = generator.infer_trait_name(&types);
        assert_eq!(name, "TensorTrait");
    }
}
