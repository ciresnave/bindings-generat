// src/dashboard/integration_tests.rs
// Phase 7.7: End-to-End Integration Tests
//
// Comprehensive integration tests verifying the complete dashboard workflow
// across all components (infrastructure, server, events, refinement, persistence)

#[allow(unused_imports)]
use crate::GenerationPhase;
#[allow(unused_imports)]
use crate::dashboard::{
    ApprovalDecision, ConfigurationManager, LibraryConfig, PromptHistoryEntry, PromptRefiner,
};
#[allow(unused_imports)]
use chrono::Utc;

// ============================================================================
// WORKFLOW 1: Configuration Management
// ============================================================================

#[test]
fn test_config_creation_and_storage() {
    let _state = crate::dashboard::state::DashboardState::new();
    let config = LibraryConfig::new(
        "test-lib".to_string(),
        "1.0.0".to_string(),
        "/test/path".to_string(),
        "/test/output".to_string(),
    );

    let config_name = config.config_name();
    assert_eq!(config_name, "test-lib-1.0.0.toml");
}

#[test]
fn test_multiple_configs() {
    let mut state = crate::dashboard::state::DashboardState::new();

    for i in 0..5 {
        let config = LibraryConfig::new(
            format!("lib-{}", i),
            "1.0.0".to_string(),
            format!("/path/{}", i),
            format!("/output/{}", i),
        );
        state.save_config(config);
    }

    let configs = state.list_configs();
    assert_eq!(configs.len(), 5);
}

#[test]
fn test_config_name_formatting() {
    let config = LibraryConfig::new(
        "cudnn".to_string(),
        "12.0.1".to_string(),
        "/usr/local/cuda".to_string(),
        "/output/cudnn".to_string(),
    );

    assert_eq!(config.config_name(), "cudnn-12.0.1.toml");
}

// ============================================================================
// WORKFLOW 2: Prompt Refinement Cycle
// ============================================================================

#[test]
fn test_prompt_refinement_full_cycle() {
    let mut refiner = PromptRefiner::new("session-1".to_string());

    let suggestion = crate::dashboard::PromptSuggestion {
        id: uuid::Uuid::new_v4().to_string(),
        phase: GenerationPhase::Discovery.as_str().to_string(),
        original_prompt: "Find functions".to_string(),
        suggested_prompt: "Discover all C functions with signatures".to_string(),
        explanation: "Better specificity".to_string(),
        confidence_score: 0.85,
        created_at: Utc::now(),
    };

    refiner.add_suggestion(suggestion.clone());
    assert_eq!(refiner.get_suggestions().len(), 1);

    let approved = refiner.approve_suggestion(&suggestion.id, Some("Looks good".to_string()));
    assert!(approved.is_some());
    assert_eq!(refiner.get_approvals().len(), 1);
}

#[test]
fn test_prompt_approval_workflow() {
    let mut refiner = PromptRefiner::new("session-2".to_string());

    let s1 = crate::dashboard::PromptSuggestion {
        id: uuid::Uuid::new_v4().to_string(),
        phase: "Discovery".to_string(),
        original_prompt: "original".to_string(),
        suggested_prompt: "refined".to_string(),
        explanation: "explanation".to_string(),
        confidence_score: 0.9,
        created_at: Utc::now(),
    };

    let s2 = crate::dashboard::PromptSuggestion {
        id: uuid::Uuid::new_v4().to_string(),
        phase: "Generation".to_string(),
        original_prompt: "original2".to_string(),
        suggested_prompt: "refined2".to_string(),
        explanation: "explanation2".to_string(),
        confidence_score: 0.7,
        created_at: Utc::now(),
    };

    refiner.add_suggestion(s1.clone());
    refiner.add_suggestion(s2.clone());

    refiner.approve_suggestion(&s1.id, None);
    refiner.reject_suggestion(&s2.id, Some("Needs more work".to_string()));

    let approved = refiner.get_approved_suggestions();
    assert_eq!(approved.len(), 1);
    assert_eq!(approved[0].id, s1.id);
}

#[test]
fn test_prompt_comparison() {
    let original = "Find all C functions";
    let refined = "Discover all C functions with parameters and return types";

    let comparison = crate::dashboard::PromptComparator::compare(original, refined);

    assert!(comparison.is_longer);
    assert!(!comparison.is_shorter);
    assert!(comparison.length_change > 0);
    assert_eq!(comparison.original_length, original.len());
    assert_eq!(comparison.refined_length, refined.len());
}

#[test]
fn test_prompt_comparison_shorter() {
    let original = "Find all C functions with parameters and return types";
    let refined = "Find functions";

    let comparison = crate::dashboard::PromptComparator::compare(original, refined);

    assert!(!comparison.is_longer);
    assert!(comparison.is_shorter);
    assert!(comparison.length_change < 0);
}

#[test]
fn test_confidence_score_clamping() {
    // Test that constructor clamps values > 1.0 to 1.0
    let suggestion1 = crate::dashboard::PromptSuggestion::new(
        "Test".to_string(),
        "original".to_string(),
        "refined".to_string(),
        "test".to_string(),
        1.5, // Over 1.0 - should be clamped to 1.0
    );

    // Test that constructor clamps values < 0.0 to 0.0
    let suggestion2 = crate::dashboard::PromptSuggestion::new(
        "Test".to_string(),
        "original".to_string(),
        "refined".to_string(),
        "test".to_string(),
        -0.5, // Below 0.0 - should be clamped to 0.0
    );

    assert_eq!(suggestion1.confidence_score, 1.0);
    assert_eq!(suggestion2.confidence_score, 0.0);
}

// ============================================================================
// WORKFLOW 3: Configuration Persistence
// ============================================================================

#[test]
fn test_config_persistence_full_cycle() {
    let temp_dir = std::env::temp_dir().join("test-e2e-config");
    if temp_dir.exists() {
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    let manager = ConfigurationManager::with_dir(temp_dir.clone());

    let mut config = LibraryConfig::new(
        "e2e-lib".to_string(),
        "1.0.0".to_string(),
        "/e2e/path".to_string(),
        "/e2e/output".to_string(),
    );
    config.notes = "E2E test config".to_string();
    config.success_count = 5;
    config.generation_count = 8;

    let save_result = manager.save_config(&config);
    assert!(save_result.is_ok());

    let loaded = manager.load_config("e2e-lib", "1.0.0");
    assert!(loaded.is_ok());

    let loaded_config = loaded.unwrap();
    assert_eq!(loaded_config.library_name, "e2e-lib");
    assert_eq!(loaded_config.notes, "E2E test config");
    assert_eq!(loaded_config.success_count, 5);
    assert_eq!(loaded_config.generation_count, 8);

    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_prompt_history_persistence() {
    let temp_dir = std::env::temp_dir().join("test-e2e-history");
    if temp_dir.exists() {
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    let manager = ConfigurationManager::with_dir(temp_dir.clone());

    let entries = vec![
        PromptHistoryEntry {
            phase: "Discovery".to_string(),
            original_prompt: "Find functions".to_string(),
            refined_prompt: Some("Discover all functions".to_string()),
            effectiveness_score: 0.95,
            user_feedback: Some("Excellent".to_string()),
            created_at: Utc::now().to_rfc3339(),
        },
        PromptHistoryEntry {
            phase: "Generation".to_string(),
            original_prompt: "Generate code".to_string(),
            refined_prompt: None,
            effectiveness_score: 0.72,
            user_feedback: None,
            created_at: Utc::now().to_rfc3339(),
        },
    ];

    let save_result = manager.save_prompt_history("e2e-lib", &entries);
    assert!(save_result.is_ok());

    let loaded = manager.load_prompt_history("e2e-lib");
    assert!(loaded.is_ok());

    let loaded_entries = loaded.unwrap();
    assert_eq!(loaded_entries.len(), 2);
    assert_eq!(loaded_entries[0].phase, "Discovery");
    assert_eq!(loaded_entries[0].effectiveness_score, 0.95);

    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_config_list_and_delete() {
    let temp_dir = std::env::temp_dir().join("test-list-delete");
    if temp_dir.exists() {
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    let manager = ConfigurationManager::with_dir(temp_dir.clone());

    // Save three configs
    for i in 0..3 {
        let config = LibraryConfig::new(
            format!("lib-{}", i),
            "1.0.0".to_string(),
            format!("/path/{}", i),
            format!("/output/{}", i),
        );
        let _ = manager.save_config(&config);
    }

    // List all
    let configs = manager.list_configs().unwrap();
    assert_eq!(configs.len(), 3);

    // Delete one
    let _ = manager.delete_config("lib-0", "1.0.0");

    // Verify deletion
    let configs = manager.list_configs().unwrap();
    assert_eq!(configs.len(), 2);

    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_nonexistent_config_load() {
    let temp_dir = std::env::temp_dir().join("test-nonexistent");
    let manager = ConfigurationManager::with_dir(temp_dir);

    let result = manager.load_config("nonexistent", "1.0.0");
    assert!(result.is_err());
}

// ============================================================================
// WORKFLOW 4: Multi-Library Scenarios
// ============================================================================

#[test]
fn test_multiple_libraries_persistence() {
    let temp_dir = std::env::temp_dir().join("test-multi-lib");
    if temp_dir.exists() {
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    let manager = ConfigurationManager::with_dir(temp_dir.clone());

    // Save configs for different libraries
    for lib_num in 0..3 {
        let config = LibraryConfig::new(
            format!("lib-{}", lib_num),
            "1.0.0".to_string(),
            format!("/path/{}", lib_num),
            format!("/output/{}", lib_num),
        );
        let _ = manager.save_config(&config);
    }

    // Load each one
    for lib_num in 0..3 {
        let loaded = manager.load_config(&format!("lib-{}", lib_num), "1.0.0");
        assert!(loaded.is_ok());
        assert_eq!(loaded.unwrap().library_name, format!("lib-{}", lib_num));
    }

    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_session_isolation() {
    let refiner1 = PromptRefiner::new("session-1".to_string());
    let refiner2 = PromptRefiner::new("session-2".to_string());

    assert_eq!(refiner1.get_suggestions().len(), 0);
    assert_eq!(refiner2.get_suggestions().len(), 0);
}

// ============================================================================
// WORKFLOW 5: Regeneration Management
// ============================================================================

#[test]
fn test_regeneration_manager_workflow() {
    let mut manager = crate::dashboard::RegenerationManager::new("session-regen".to_string());

    manager.set_original_prompt("Discovery".to_string(), "Find functions".to_string());
    manager.set_refined_prompt("Discovery".to_string(), "Find all functions".to_string());

    let regen_id = manager.start_regeneration(vec!["Discovery".to_string()]);
    assert!(!regen_id.is_empty());

    let completed = manager.complete_regeneration(&regen_id, "Success".to_string());
    assert!(completed);

    let history = manager.get_history();
    assert_eq!(history.len(), 1);
    assert_eq!(history[0].phases_refined.len(), 1);
}

#[test]
fn test_regeneration_prompt_merging() {
    let mut manager = crate::dashboard::RegenerationManager::new("session-merge".to_string());

    manager.set_original_prompt("Discovery".to_string(), "original".to_string());
    manager.set_refined_prompt("Discovery".to_string(), "refined".to_string());
    manager.set_original_prompt("Generation".to_string(), "original-gen".to_string());
    // No refined for Generation

    let merged = manager.get_regeneration_prompts();
    assert_eq!(merged.get("Discovery").unwrap(), "refined");
    assert_eq!(merged.get("Generation").unwrap(), "original-gen");
}

// ============================================================================
// WORKFLOW 6: Data Integrity Tests
// ============================================================================

#[test]
fn test_approval_record_integrity() {
    let mut refiner = PromptRefiner::new("integrity-test".to_string());

    let suggestion = crate::dashboard::PromptSuggestion {
        id: "test-id".to_string(),
        phase: "Test".to_string(),
        original_prompt: "original".to_string(),
        suggested_prompt: "refined".to_string(),
        explanation: "test".to_string(),
        confidence_score: 0.8,
        created_at: Utc::now(),
    };

    refiner.add_suggestion(suggestion.clone());
    refiner.approve_suggestion(&suggestion.id, Some("Good".to_string()));

    let approvals = refiner.get_approvals();
    assert_eq!(approvals[0].suggestion_id, "test-id");
    assert_eq!(approvals[0].decision, ApprovalDecision::Approved);
    assert!(approvals[0].user_comment.is_some());
}

#[test]
fn test_prompt_history_data_preservation() {
    let temp_dir = std::env::temp_dir().join("test-preservation");
    if temp_dir.exists() {
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    let manager = ConfigurationManager::with_dir(temp_dir.clone());

    let timestamp = Utc::now().to_rfc3339();
    let original = "Find all C functions";
    let refined = "Discover all C functions with signatures";
    let feedback = "Improved specificity";

    let entry = PromptHistoryEntry {
        phase: "Discovery".to_string(),
        original_prompt: original.to_string(),
        refined_prompt: Some(refined.to_string()),
        effectiveness_score: 0.88,
        user_feedback: Some(feedback.to_string()),
        created_at: timestamp.clone(),
    };

    let _ = manager.save_prompt_history("preservation-test", &vec![entry]);
    let loaded = manager.load_prompt_history("preservation-test").unwrap();

    assert_eq!(loaded[0].phase, "Discovery");
    assert_eq!(loaded[0].original_prompt, original);
    assert_eq!(loaded[0].refined_prompt, Some(refined.to_string()));
    assert_eq!(loaded[0].user_feedback, Some(feedback.to_string()));
    assert_eq!(loaded[0].effectiveness_score, 0.88);

    let _ = std::fs::remove_dir_all(&temp_dir);
}

// ============================================================================
// WORKFLOW 7: Error Handling and Edge Cases
// ============================================================================

#[test]
fn test_empty_prompt_history_load() {
    let temp_dir = std::env::temp_dir().join("test-empty-history");
    let manager = ConfigurationManager::with_dir(temp_dir);

    let result = manager.load_prompt_history("nonexistent");
    assert!(result.is_ok());
    assert_eq!(result.unwrap().len(), 0);
}

#[test]
fn test_config_count_consistency() {
    let mut state = crate::dashboard::state::DashboardState::new();

    assert_eq!(state.config_count(), 0);

    for i in 0..10 {
        let config = LibraryConfig::new(
            format!("lib-{}", i),
            "1.0.0".to_string(),
            "/path".to_string(),
            "/output".to_string(),
        );
        state.save_config(config);
    }

    assert_eq!(state.config_count(), 10);
    assert_eq!(state.list_configs().len(), 10);
}

#[test]
fn test_success_rate_calculation() {
    let config1 = LibraryConfig::new(
        "test".to_string(),
        "1.0.0".to_string(),
        "/path".to_string(),
        "/output".to_string(),
    );
    assert_eq!(config1.success_rate(), 0.0);

    let mut config2 = LibraryConfig::new(
        "test".to_string(),
        "1.0.0".to_string(),
        "/path".to_string(),
        "/output".to_string(),
    );
    config2.success_count = 8;
    config2.generation_count = 10;
    assert_eq!(config2.success_rate(), 0.8);
}
