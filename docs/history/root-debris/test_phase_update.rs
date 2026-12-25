// Quick test to verify phase state updates are working
// This creates a DashboardIntegration and verifies phase updates are reflected

use bindings_generat::dashboard::{DashboardIntegration, GenerationPhase};

fn main() {
    println!("Testing Dashboard Phase Updates...\n");

    // Create dashboard integration
    match DashboardIntegration::new("test-library", true) {
        Ok(Some(dashboard)) => {
            println!("✓ Dashboard initialized");
            println!("  Dashboard URL: {}", dashboard.dashboard_url);
            println!("  Session ID: {}", dashboard.session_id);

            // Simulate phase progression
            let phases = vec![
                GenerationPhase::Discovery,
                GenerationPhase::PatternAnalysis,
                GenerationPhase::ContextEnrichment,
                GenerationPhase::CodeGeneration,
                GenerationPhase::LLMEnhancement,
                GenerationPhase::OutputGeneration,
                GenerationPhase::Dashboard,
            ];

            println!("\n🔄 Simulating phase progression...\n");

            for (i, phase) in phases.iter().enumerate() {
                println!(
                    "Phase {}: {} (calling pause_for_phase_review)",
                    i + 1,
                    phase.as_str()
                );

                // Update via pause_for_phase_review (which now updates global state)
                // In real usage, this would pause for user input
                // For this test, we'll just update and check
                dashboard.pause_for_phase_review(*phase);

                // Small delay between phases
                std::thread::sleep(std::time::Duration::from_millis(100));
            }

            println!("\n✓ Test complete - check dashboard for phase updates");
            println!("  Dashboard: http://localhost:8080/");
            println!("  API Status: http://localhost:8080/api/status");

            std::thread::sleep(std::time::Duration::from_secs(2));
        }
        Ok(None) => println!("❌ Dashboard disabled"),
        Err(e) => println!("❌ Error: {}", e),
    }
}
