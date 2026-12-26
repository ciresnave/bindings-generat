//! Phase goals and verification system
//!
//! Each phase has specific goals that must be achieved for the phase to be considered complete.
//! This module manages those goals and provides verification logic.

use crate::dashboard::types::{PhaseGoal, PhaseGoals};

/// Define the goals for each phase
pub fn get_phase_goals(phase: &str) -> PhaseGoals {
    match phase {
        "Discovery" => discovery_phase_goals(),
        "CodeGeneration" => generation_phase_goals(),
        "Validation" => validation_phase_goals(),
        _ => PhaseGoals {
            phase: phase.to_string(),
            goals: vec![],
            verified_goals: vec![],
            failed_goals: vec![],
        },
    }
}

/// Discovery phase: Understand the library structure and API
fn discovery_phase_goals() -> PhaseGoals {
    PhaseGoals {
        phase: "Discovery".to_string(),
        goals: vec![
            PhaseGoal {
                id: "find_headers".to_string(),
                description: "All header files have been located in the source directory".to_string(),
                required: true,
                verification_prompt: "Verify that all C/C++ header files (.h, .hpp) have been found in the library source. Did we locate all headers including nested ones?".to_string(),
            },
            PhaseGoal {
                id: "parse_headers".to_string(),
                description: "Header files have been parsed and function signatures extracted".to_string(),
                required: true,
                verification_prompt: "Verify that we successfully parsed the header files and extracted function signatures, type definitions, and constants. Are all exported API functions documented?".to_string(),
            },
            PhaseGoal {
                id: "understand_structure".to_string(),
                description: "Library structure and organization is understood".to_string(),
                required: true,
                verification_prompt: "Verify that we understand the library's API structure - what modules/categories of functions exist, how they relate to each other, and what the main entry points are".to_string(),
            },
            PhaseGoal {
                id: "identify_dependencies".to_string(),
                description: "Library dependencies and external requirements are identified".to_string(),
                required: true,
                verification_prompt: "Verify that we've identified all external dependencies (other libraries this depends on), system requirements, and linking requirements".to_string(),
            },
            PhaseGoal {
                id: "analyze_patterns".to_string(),
                description: "RAII patterns, error codes, and resource management are identified".to_string(),
                required: false,
                verification_prompt: "Verify that we've identified RAII patterns (create/destroy pairs), error handling patterns, and resource management strategies".to_string(),
            },
        ],
        verified_goals: vec![],
        failed_goals: vec![],
    }
}

/// Generation phase: Create the Rust bindings and safe wrappers
fn generation_phase_goals() -> PhaseGoals {
    PhaseGoals {
        phase: "CodeGeneration".to_string(),
        goals: vec![
            PhaseGoal {
                id: "cargo_toml".to_string(),
                description: "Cargo.toml has been generated with correct metadata and dependencies".to_string(),
                required: true,
                verification_prompt: "Verify that Cargo.toml has been created with proper metadata (name, version, description), correct dependencies, and appropriate feature flags".to_string(),
            },
            PhaseGoal {
                id: "ffi_bindings".to_string(),
                description: "FFI bindings have been generated for all exported functions".to_string(),
                required: true,
                verification_prompt: "Verify that FFI bindings (extern C declarations) have been generated for all exported library functions, properly handling calling conventions and data types".to_string(),
            },
            PhaseGoal {
                id: "safe_wrappers".to_string(),
                description: "Safe Rust wrappers have been created for public APIs".to_string(),
                required: true,
                verification_prompt: "Verify that safe Rust wrapper functions have been created that encapsulate unsafe operations, handle errors appropriately, and provide idiomatic Rust interfaces".to_string(),
            },
            PhaseGoal {
                id: "build_script".to_string(),
                description: "Build script (build.rs) has been generated for library linking".to_string(),
                required: true,
                verification_prompt: "Verify that a build.rs script has been created that correctly discovers and links the C/C++ library on the target platform".to_string(),
            },
            PhaseGoal {
                id: "module_structure".to_string(),
                description: "Module organization is logical and follows Rust conventions".to_string(),
                required: false,
                verification_prompt: "Verify that the generated code is organized into logical modules that follow Rust naming and organization conventions".to_string(),
            },
            PhaseGoal {
                id: "documentation".to_string(),
                description: "API documentation has been generated".to_string(),
                required: false,
                verification_prompt: "Verify that documentation comments have been added to public APIs explaining their purpose and usage".to_string(),
            },
        ],
        verified_goals: vec![],
        failed_goals: vec![],
    }
}

/// Validation phase: Ensure the bindings work correctly
fn validation_phase_goals() -> PhaseGoals {
    PhaseGoals {
        phase: "Validation".to_string(),
        goals: vec![
            PhaseGoal {
                id: "compiles".to_string(),
                description: "Generated code compiles without errors".to_string(),
                required: true,
                verification_prompt: "Verify that the generated Rust code compiles successfully without compilation errors or blockers".to_string(),
            },
            PhaseGoal {
                id: "links".to_string(),
                description: "Build successfully links against the C/C++ library".to_string(),
                required: true,
                verification_prompt: "Verify that the build successfully finds and links against the C/C++ library, with no linker errors".to_string(),
            },
            PhaseGoal {
                id: "no_safety_issues".to_string(),
                description: "Code review found no critical safety issues".to_string(),
                required: true,
                verification_prompt: "Verify that the generated code has been reviewed for safety issues - are all unsafe blocks properly justified and documented? Are there any potential undefined behavior risks?".to_string(),
            },
            PhaseGoal {
                id: "basic_functionality".to_string(),
                description: "Basic functionality tests pass".to_string(),
                required: false,
                verification_prompt: "Verify that at least some basic tests can run against the generated bindings to confirm the FFI interface works".to_string(),
            },
            PhaseGoal {
                id: "no_warnings".to_string(),
                description: "Code compiles with minimal compiler warnings".to_string(),
                required: false,
                verification_prompt: "Verify that the generated code compiles with no unnecessary warnings, or that any warnings are intentional and documented".to_string(),
            },
        ],
        verified_goals: vec![],
        failed_goals: vec![],
    }
}

/// Get goals that are still pending (not verified and required)
pub fn get_pending_goals(phase_goals: &PhaseGoals) -> Vec<&PhaseGoal> {
    phase_goals
        .goals
        .iter()
        .filter(|g| {
            g.required
                && !phase_goals.verified_goals.contains(&g.id)
                && !phase_goals.failed_goals.contains(&g.id)
        })
        .collect()
}

/// Check if a phase can be marked as complete
pub fn can_complete_phase(phase_goals: &PhaseGoals) -> bool {
    // All required goals must be verified
    phase_goals.goals.iter().all(|goal| {
        if goal.required {
            phase_goals.verified_goals.contains(&goal.id)
        } else {
            true // Optional goals don't block completion
        }
    })
}

/// Generate a summary of phase goal status
pub fn get_phase_completion_summary(phase_goals: &PhaseGoals) -> String {
    let total_goals = phase_goals.goals.len();
    let required_goals = phase_goals.goals.iter().filter(|g| g.required).count();
    let verified = phase_goals.verified_goals.len();
    let failed = phase_goals.failed_goals.len();
    let pending = get_pending_goals(phase_goals).len();

    format!(
        "{}: {}/{} verified, {} failed, {} pending (required: {})",
        phase_goals.phase, verified, total_goals, failed, pending, required_goals
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_discovery_goals() {
        let goals = discovery_phase_goals();
        assert_eq!(goals.phase, "Discovery");
        assert!(!goals.goals.is_empty());

        let required = goals.goals.iter().filter(|g| g.required).count();
        assert_eq!(required, 4); // 4 required goals
    }

    #[test]
    fn test_can_complete_phase() {
        let mut goals = discovery_phase_goals();
        assert!(!can_complete_phase(&goals)); // Not verified yet

        goals.verified_goals = goals
            .goals
            .iter()
            .filter(|g| g.required)
            .map(|g| g.id.clone())
            .collect();

        assert!(can_complete_phase(&goals)); // All required verified
    }

    #[test]
    fn test_pending_goals() {
        let goals = discovery_phase_goals();
        let pending = get_pending_goals(&goals);
        assert_eq!(pending.len(), 4); // All 4 required goals pending
    }

    #[test]
    fn test_completion_summary() {
        let goals = discovery_phase_goals();
        let summary = get_phase_completion_summary(&goals);
        assert!(summary.contains("Discovery"));
    }
}
