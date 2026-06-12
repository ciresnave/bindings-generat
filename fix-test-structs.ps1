# Script to fix test struct initializations after c_header_analyzer field changes

Write-Host "Fixing test struct initializations..."

# Process all Rust files in ffi-analysis
Get-ChildItem -Path "crates\ffi-analysis\src" -Recurse -Filter "*.rs" | ForEach-Object {
    $file = $_.FullName
    $content = Get-Content $file -Raw
    $original = $content
    
    # Fix FfiFunction - add missing fields before closing brace
    $content = $content -replace '(FfiFunction\s*\{[^}]*?docs:\s*(?:Some\([^)]+\)|None))(,?\s*\})', '$1, parsed_from: String::new(), return_spec: None$2'
    
    # Fix FfiParam - remove is_pointer and is_mut, add new fields
    $content = $content -replace 'is_pointer:\s*true,\s*is_mut:\s*true,', 'pointer_depth: 1, pointer_mut: vec![true],'
    $content = $content -replace 'is_pointer:\s*true,\s*is_mut:\s*false,', 'pointer_depth: 1, pointer_mut: vec![false],'
    $content = $content -replace 'is_pointer:\s*false,\s*is_mut:\s*true,', 'pointer_depth: 0, pointer_mut: vec![],'
    $content = $content -replace 'is_pointer:\s*false,\s*is_mut:\s*false,', 'pointer_depth: 0, pointer_mut: vec![],'
    
    # Add parsed_from and ty_spec to FfiParam
    $content = $content -replace '(FfiParam\s*\{\s*name:', 'FfiParam { parsed_from: String::new(), name:'
    $content = $content -replace '(ty:\s*"([^"]+)",)\s*(pointer_depth)', '$1 ty_spec: c_header_analyzer::TypeSpec::Simple { base_type: "$2".to_string(), const_: false }, $3'
    
    # Fix FfiEnum
    $content = $content -replace '(FfiEnum\s*\{)(\s*name:)', '$1 parsed_from: String::new(),$2'
    
    # Fix FfiEnumVariant
    $content = $content -replace '(FfiEnumVariant\s*\{)(\s*name:)', '$1 parsed_from: String::new(),$2'
    
    # Fix FfiType
    $content = $content -replace '(FfiType\s*\{)(\s*name:)', '$1 parsed_from: String::new(),$2'
    
    # Fix FfiConstant
    $content = $content -replace '(FfiConstant\s*\{)(\s*name:)', '$1 parsed_from: String::new(),$2'
    $content = $content -replace '(value:\s*"([^"]+)",)\s*(docs:)', '$1 ty_spec: c_header_analyzer::TypeSpec::Simple { base_type: "i32".to_string(), const_: false }, $3'
    
    # Only write if changed
    if ($content -ne $original) {
        Set-Content $file -Value $content -NoNewline
        Write-Host "Fixed: $($_.Name)"
    }
}

# Process safe-wrappers-gen-rust files
Get-ChildItem -Path "crates\safe-wrappers-gen-rust\src" -Recurse -Filter "*.rs" | ForEach-Object {
    $file = $_.FullName
    $content = Get-Content $file -Raw
    $original = $content
    
    # Fix FfiFunction
    $content = $content -replace '(FfiFunction\s*\{[^}]*?docs:\s*(?:Some\([^)]+\)|None))(,?\s*\})', '$1, parsed_from: String::new(), return_spec: None$2'
    
    # Fix FfiParam is_pointer and is_mut references
    $content = $content -replace '\.is_pointer', '.pointer_depth > 0'
    $content = $content -replace '\.is_mut', '.pointer_mut.iter().any(|&m| m)'
    
    # Fix DeprecationInfo.since to deprecated_in
    $content = $content -replace '\.since\b', '.deprecated_in'
    
    # Only write if changed
    if ($content -ne $original) {
        Set-Content $file -Value $content -NoNewline
        Write-Host "Fixed: $($_.Name)"
    }
}

Write-Host "Done fixing test structs!"
