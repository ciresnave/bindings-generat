/// Utility functions for type name conversion
/// Convert C type name to idiomatic Rust type name
pub fn to_rust_type_name(c_name: &str) -> String {
    // Preserve Rust built-in primitive types unchanged (check before any transformations)
    const RUST_PRIMITIVES: &[&str] = &[
        "bool", "char", "str",
        "i8", "i16", "i32", "i64", "i128", "isize",
        "u8", "u16", "u32", "u64", "u128", "usize",
        "f32", "f64",
        "()", // unit type
    ];
    
    // Check exact match first
    if RUST_PRIMITIVES.contains(&c_name) {
        return c_name.to_string();
    }
    
    // Also check if it's a pointer/reference to a primitive
    let trimmed = c_name.trim_start_matches('*').trim_start_matches('&').trim();
    if RUST_PRIMITIVES.contains(&trimmed) {
        return c_name.to_string();
    }
    
    let mut name = c_name.replace("_t", "").replace("_", " ");

    // Convert to PascalCase
    name = name
        .split_whitespace()
        .map(|word| {
            let mut chars = word.chars();
            match chars.next() {
                None => String::new(),
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
            }
        })
        .collect::<Vec<_>>()
        .join("");

    // Ensure it starts with uppercase
    if !name.is_empty() {
        name = name[0..1].to_uppercase() + &name[1..];
    }

    name
}
