//! Aeon & Seed — Bevy 0.20 desktop observatory client.
//!
//! Combines `sim_core` headless galaxy/astrobiology simulation with:
//! - Interactive forward-stepping & backward-scrubbable timeline + Abiogenesis vs. Panspermia chart
//! - Static galactic density map with filtered living-star marker overlays
//! - Composable star glossary filter table & detailed system telemetry inspector
//! - On-demand 3D single-system viewer (`Representative` lineup vs. `TrueScale` floating origin)

mod state;
mod system_view;
mod textures;
mod ui;

use bevy::asset::AssetMetaCheck;
use bevy::prelude::*;

fn main() {
    App::new()
        .add_plugins(
            DefaultPlugins
                .set(AssetPlugin {
                    meta_check: AssetMetaCheck::Never,
                    ..default()
                })
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "Aeon & Seed — Galactic Astrobiology Observatory".into(),
                        resolution: (1440, 880).into(),
                        fit_canvas_to_parent: true,
                        prevent_default_event_handling: true,
                        #[cfg(target_arch = "wasm32")]
                        canvas: Some("#bevy".into()),
                        ..default()
                    }),
                    ..default()
                }),
        )
        .add_plugins((
            state::SimRunnerPlugin,
            textures::VisualTexturesPlugin,
            ui::ObservatoryUiPlugin,
            system_view::SystemViewPlugin,
        ))
        .run();
}

#[cfg(test)]
mod smoke_tests {
    use super::*;
    use crate::state::{
        BiosphereMode, FilterPreset, FocusTarget, LabTab, SimPreset, SimRunner, ViewMode,
        ViewportMode,
    };
    use sim_core::OriginType;

    /// Verifies that switching to Pansp-Dom, stepping forward, filtering Panspermia systems,
    /// selecting a multi-planet panspermia system, jumping to its donor, scrubbing backward,
    /// and switching to True-Scale all run cleanly without panicking.
    #[test]
    fn panspermia_selection_and_texture_generation_do_not_panic() {
        let mut runner = SimRunner::new(SimPreset::PanspermiaDominant, 42);
        runner.step_batch(140);
        runner.apply_filter_preset(FilterPreset::Panspermia);
        runner.refresh_cached_queries();

        assert!(
            !runner.glossary_result.entries.is_empty(),
            "expected panspermia systems after stepping Pansp-Dom"
        );

        // Select a panspermia star and materialize its full system + procedural textures
        let pans_idx = runner.glossary_result.entries[0].star_index;
        runner.select_star(pans_idx);
        let sys = runner.expanded_system.clone().expect("expanded panspermia system");
        assert_eq!(sys.origin_at_tick, OriginType::Panspermia);

        // Exercise procedural star & planet texture generation across every planet
        let _ = system_view::generate_star_texture_for_test(sys.star.rgb_color, sys.star.star_id.0);
        for (idx, p) in sys.planets.iter().enumerate() {
            let p_seed = sim_core::rng::splitmix64(
                sys.star.star_id.0 ^ (idx as u64 + 1).wrapping_mul(0xA076_1D64_78BD_642F),
            );
            let _ = system_view::generate_planet_texture_for_test(
                p.class,
                p.solvent_flags,
                p.biosphere_origin,
                p_seed,
            );
        }

        // Jump to donor and toggle True-Scale + focus planets + scrub backward
        if let Some(donor) = &sys.panspermia_donor {
            let d_idx = donor.donor_index;
            runner.select_star(d_idx);
        }
        runner.set_view_mode(ViewMode::TrueScale);
        runner.set_focus_target(FocusTarget::Planet(0));
        runner.set_view_tick(20);
        runner.refresh_cached_queries();
        runner.snap_to_live();
        runner.refresh_cached_queries();
    }

    #[test]
    fn galaxy_3d_pin_ab_and_sterilized_filter_work() {
        let mut runner = SimRunner::new(SimPreset::Balanced, 99);
        assert_eq!(runner.viewport_mode, ViewportMode::System3D);
        assert!(runner.orbit_motion);
        assert!(runner.show_3d_labels);

        // Pin A/B baseline, switch preset, verify unified chart ceiling
        runner.toggle_pin_baseline();
        assert!(runner.pinned_baseline.is_some());
        let max_with_pin = textures::chart_max_for_runner(&runner);
        assert!(max_with_pin >= 1.0);
        runner.toggle_pin_baseline();
        assert!(runner.pinned_baseline.is_none());

        // Toggle Galaxy 3D mode and Lab tabs
        runner.set_viewport_mode(ViewportMode::Galaxy3D);
        assert_eq!(runner.viewport_mode, ViewportMode::Galaxy3D);
        assert!(runner.dirty_galaxy_3d);
        runner.lab_tab = LabTab::SolventsHazards;

        // Exercise Sterilized biosphere filter cleanly
        runner.set_biosphere_mode(BiosphereMode::Sterilized);
        runner.refresh_cached_queries();
        assert!(runner.active_filter_summary().contains("Sterilized"));
    }
}
