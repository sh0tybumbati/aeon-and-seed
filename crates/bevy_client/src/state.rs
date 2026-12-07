//! Central Bevy simulation resource (`SimRunner`), epoch clock, scrub cursor,
//! intuitive star-system filter helpers, and live tuning state.

use bevy::prelude::*;
use sim_core::{
    DetailedSystem, EpochSummary, GalacticMapMarker, GalacticRegion, GalaxySeed, GlossaryQuery,
    GlossaryResult, GlossarySort, LifeFilter, OriginType, SavedRunConfig, SimConfig,
    SimulationState, SolventFlags, SpectralClass, expand_system_from_sim, filter_glossary,
    sample_map_markers,
};

/// Curated parameter presets for exploring abiogenesis vs. panspermia dynamics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimPreset {
    Balanced,
    AbiogenesisDominant,
    PanspermiaDominant,
}

impl SimPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::Balanced => "Balanced",
            Self::AbiogenesisDominant => "Abio-Dom",
            Self::PanspermiaDominant => "Pansp-Dom",
        }
    }

    pub fn build_config(self) -> SimConfig {
        let mut cfg = match self {
            Self::Balanced => SimConfig::default(),
            Self::AbiogenesisDominant => SimConfig::abiogenesis_dominant_preset(),
            Self::PanspermiaDominant => SimConfig::panspermia_dominant_preset(),
        };
        // Interactive scale: ~50k-150k stars across cosmic aeons for instant stepping & scrubbing
        cfg.sfr.peak_stars_per_tick = 400;
        cfg.sfr.initial_burst_stars = 900;
        cfg.metallicity.initial_metallicity = 0.20;
        cfg
    }
}

/// One-click discovery presets for rapidly exploring interesting star systems.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterPreset {
    AllLiving,
    Abiogenesis,
    Panspermia,
    Spacefaring,
    EarthLike,
}

/// Mutually exclusive segmented biosphere filter mode for clear UI controls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BiosphereMode {
    Any,
    Lifeless,
    AnyLife,
    Abiogenesis,
    Panspermia,
    Spacefaring,
    Sterilized,
}

/// Segmented metallicity tier filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetallicityFilter {
    Any,
    Low,  // Z0..=1 (< 0.15 Z_sun)
    Mid,  // Z2..=7 (>= 0.15 Z_sun)
    Rich, // Z4..=7 (>= 0.70 Z_sun)
}

/// Segmented planet-multiplicity filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanetCountFilter {
    Any,
    HasPlanets, // bucket >= 1 (1+ planets)
    Multi,      // bucket >= 3 (4+ planets)
    Rich,       // bucket >= 4 (6+ planets)
}

/// Segmented galactic region filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionChoice {
    All,
    Bulge,
    Arms,
    InterArm,
    Halo,
}

/// Auto-stepping playback mode for the epoch clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaybackSpeed {
    Paused,
    Normal,
    Fast,
}

/// Single-system rendering scale mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewMode {
    Representative,
    TrueScale,
}

/// Bottom-right time-series chart visualization mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChartMode {
    ActiveLife,
    CumulativeLife,
    Solvents,
    Astro,
}

/// Primary 3D viewport mode: singled-out planetary system vs. interactive 3D galaxy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewportMode {
    System3D,
    Galaxy3D,
}

/// Active tab inside the Live Tuning Lab drawer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabTab {
    DrakePanspermia,
    SolventsHazards,
}

/// Pinned historical curve snapshot for side-by-side A/B ghost-curve comparison on the chart.
#[derive(Clone, Debug)]
pub struct PinnedBaseline {
    pub label: String,
    pub history: Vec<EpochSummary>,
}

/// Focused celestial body in the 3D system viewer (floating origin anchor in TrueScale).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FocusTarget {
    Star,
    Planet(usize),
    Moon(usize, usize),
}

/// Maximum glossary entries shown per page in the left panel.
pub const GLOSSARY_PAGE_SIZE: usize = 7;
/// Maximum markers plotted onto the static galactic density map.
pub const MAX_MAP_MARKERS: usize = 4_000;

/// Primary Bevy `Resource` owning the headless `SimulationState` and all UI view state.
#[derive(Resource)]
pub struct SimRunner {
    pub sim: SimulationState,
    pub preset: SimPreset,
    pub seed_value: u64,
    pub speed: PlaybackSpeed,
    pub step_accumulator: f32,

    /// Current non-destructive scrub cursor (`0..=sim.generated_max_tick()`).
    pub view_tick: u16,
    /// When true, `view_tick` follows newly generated ticks automatically.
    pub follow_live: bool,

    /// Active glossary filter criteria and cached page/markers at `view_tick`.
    pub query: GlossaryQuery,
    pub glossary_result: GlossaryResult,
    pub map_markers: Vec<GalacticMapMarker>,
    pub map_total_matches: usize,

    /// Singled-out star index and materialized `DetailedSystem`.
    pub selected_star_index: Option<u32>,
    pub expanded_system: Option<DetailedSystem>,
    pub viewport_mode: ViewportMode,
    pub view_mode: ViewMode,
    pub focus_target: FocusTarget,
    pub orbit_motion: bool,
    pub show_3d_labels: bool,

    /// Whether the live Drake & Panspermia parameter tuning drawer is open and which tab is shown.
    pub tuning_open: bool,
    pub lab_tab: LabTab,
    /// Whether panspermia seeding arcs and expanding donor wavefronts render on the galactic map.
    pub show_panspermia_overlay: bool,
    /// Active chart visualization mode in the bottom-right dock.
    pub chart_mode: ChartMode,
    /// Optional pinned A/B baseline curve overlaid as dashed ghost lines on the chart.
    pub pinned_baseline: Option<PinnedBaseline>,
    /// Brief feedback message shown after CSV export or Save/Load.
    pub export_status: Option<String>,

    /// Dirty flags so UI, textures, and 3D meshes only rebuild when needed.
    pub dirty_glossary: bool,
    pub dirty_map: bool,
    pub dirty_chart: bool,
    pub dirty_system_mesh: bool,
    pub dirty_galaxy_3d: bool,
    pub dirty_ui: bool,
}

impl SimRunner {
    pub fn new(preset: SimPreset, seed_value: u64) -> Self {
        let cfg = preset.build_config();
        let mut sim = SimulationState::new(GalaxySeed::new(seed_value), cfg);
        // Pre-advance 140 ticks (1.4 Gyr) so launch immediately displays rich history & life curves
        sim.advance_ticks(140);
        let max_tick = sim.generated_max_tick();

        let query = GlossaryQuery {
            limit: GLOSSARY_PAGE_SIZE,
            ..Default::default()
        };

        let mut runner = Self {
            sim,
            preset,
            seed_value,
            speed: PlaybackSpeed::Paused,
            step_accumulator: 0.0,
            view_tick: max_tick,
            follow_live: true,
            query,
            glossary_result: GlossaryResult::default(),
            map_markers: Vec::new(),
            map_total_matches: 0,
            selected_star_index: None,
            expanded_system: None,
            viewport_mode: ViewportMode::System3D,
            view_mode: ViewMode::Representative,
            focus_target: FocusTarget::Star,
            orbit_motion: true,
            show_3d_labels: true,
            tuning_open: false,
            lab_tab: LabTab::DrakePanspermia,
            show_panspermia_overlay: true,
            chart_mode: ChartMode::ActiveLife,
            pinned_baseline: None,
            export_status: None,
            dirty_glossary: true,
            dirty_map: true,
            dirty_chart: true,
            dirty_system_mesh: true,
            dirty_galaxy_3d: true,
            dirty_ui: true,
        };
        runner.refresh_cached_queries();

        // Auto-select an interesting living star on launch (prefer living biosphere, else first match)
        let preferred = runner
            .glossary_result
            .entries
            .iter()
            .find(|e| !matches!(e.origin_at_tick, OriginType::None))
            .or_else(|| runner.glossary_result.entries.first())
            .map(|e| e.star_index);
        if let Some(idx) = preferred {
            runner.select_star(idx);
        }

        runner
    }

    pub fn reset(&mut self, preset: SimPreset, seed_value: u64) {
        let cfg = preset.build_config();
        let mut sim = SimulationState::new(GalaxySeed::new(seed_value), cfg);
        sim.advance_ticks(140);
        let max_tick = sim.generated_max_tick();

        self.sim = sim;
        self.preset = preset;
        self.seed_value = seed_value;
        self.speed = PlaybackSpeed::Paused;
        self.step_accumulator = 0.0;
        self.view_tick = max_tick;
        self.follow_live = true;
        self.query.offset = 0;
        self.selected_star_index = None;
        self.expanded_system = None;
        self.focus_target = FocusTarget::Star;
        self.mark_all_dirty();
        self.refresh_cached_queries();

        if let Some(first) = self.glossary_result.entries.first() {
            let idx = first.star_index;
            self.select_star(idx);
        }
    }

    /// Re-runs the simulation from tick 0 using the current tuned `SimConfig` and same `GalaxySeed`
    /// so birth-time Drake factors (`R*`, `f_p`, `n_e`) and full histories can be compared cleanly.
    pub fn rerun_with_current_config(&mut self) {
        let cfg = self.sim.config().clone();
        let target_ticks = self.sim.generated_max_tick().clamp(140, 450);
        let mut sim = SimulationState::new(GalaxySeed::new(self.seed_value), cfg);
        sim.advance_ticks(target_ticks);
        let max_tick = sim.generated_max_tick();

        self.sim = sim;
        self.speed = PlaybackSpeed::Paused;
        self.step_accumulator = 0.0;
        self.view_tick = max_tick;
        self.follow_live = true;
        self.query.offset = 0;
        self.selected_star_index = None;
        self.expanded_system = None;
        self.focus_target = FocusTarget::Star;
        self.export_status = None;
        self.mark_all_dirty();
        self.refresh_cached_queries();

        if let Some(first) = self.glossary_result.entries.first() {
            let idx = first.star_index;
            self.select_star(idx);
        }
    }

    pub fn mark_all_dirty(&mut self) {
        self.dirty_glossary = true;
        self.dirty_map = true;
        self.dirty_chart = true;
        self.dirty_system_mesh = true;
        self.dirty_galaxy_3d = true;
        self.dirty_ui = true;
    }

    pub fn set_viewport_mode(&mut self, mode: ViewportMode) {
        if self.viewport_mode != mode {
            self.viewport_mode = mode;
            if matches!(mode, ViewportMode::Galaxy3D) {
                self.dirty_galaxy_3d = true;
            }
            self.dirty_ui = true;
        }
    }

    pub fn toggle_pin_baseline(&mut self) {
        if self.pinned_baseline.is_some() {
            self.pinned_baseline = None;
            self.export_status = Some("Cleared A/B baseline".into());
        } else {
            let p_tag = if self.sim.config().panspermia.enabled {
                "Pansp ON"
            } else {
                "Pansp OFF"
            };
            let label = format!("{} ({p_tag}, f_l={:.3})", self.preset.label(), self.sim.config().drake.f_l);
            self.pinned_baseline = Some(PinnedBaseline {
                label: label.clone(),
                history: self.sim.history().to_vec(),
            });
            self.export_status = Some(format!("Pinned A/B: {label}"));
        }
        self.dirty_chart = true;
        self.dirty_ui = true;
    }

    pub fn save_run_snapshot(&mut self) {
        const PATH: &str = "aeon_seed_snapshot.json";
        let snap = SavedRunConfig {
            seed: self.seed_value,
            target_ticks: self.sim.generated_max_tick(),
            config: self.sim.config().clone(),
        };
        #[cfg(not(target_arch = "wasm32"))]
        let result = snap
            .to_json_pretty()
            .map_err(|e| e.to_string())
            .and_then(|json| std::fs::write(PATH, json).map_err(|e| e.to_string()));
        #[cfg(target_arch = "wasm32")]
        let result = snap
            .to_json_pretty()
            .map_err(|e| e.to_string())
            .and_then(|json| wasm_local_storage_set(PATH, &json));

        match result {
            Ok(()) => {
                info!("Saved snapshot to {PATH}");
                #[cfg(not(target_arch = "wasm32"))]
                {
                    self.export_status = Some(format!("Saved {PATH}"));
                }
                #[cfg(target_arch = "wasm32")]
                {
                    self.export_status = Some("Saved to browser storage".into());
                }
            }
            Err(err) => {
                warn!("Save failed: {err}");
                self.export_status = Some(format!("Save err: {err}"));
            }
        }
        self.dirty_ui = true;
    }

    pub fn load_run_snapshot(&mut self) {
        const PATH: &str = "aeon_seed_snapshot.json";
        #[cfg(not(target_arch = "wasm32"))]
        let raw_result = std::fs::read_to_string(PATH).map_err(|e| e.to_string());
        #[cfg(target_arch = "wasm32")]
        let raw_result = wasm_local_storage_get(PATH);

        match raw_result.and_then(|s| SavedRunConfig::from_json(&s).map_err(|e| e.to_string())) {
            Ok(snap) => {
                let ticks = snap.target_ticks.clamp(1, 600);
                let mut sim = SimulationState::new(GalaxySeed::new(snap.seed), snap.config);
                sim.advance_ticks(ticks);
                let max_t = sim.generated_max_tick();
                self.sim = sim;
                self.seed_value = snap.seed;
                self.speed = PlaybackSpeed::Paused;
                self.step_accumulator = 0.0;
                self.view_tick = max_t;
                self.follow_live = true;
                self.query.offset = 0;
                self.selected_star_index = None;
                self.expanded_system = None;
                self.focus_target = FocusTarget::Star;
                self.export_status = Some(format!("Loaded snapshot (Seed {})", snap.seed));
                self.mark_all_dirty();
                self.refresh_cached_queries();
                if let Some(first) = self.glossary_result.entries.first() {
                    let idx = first.star_index;
                    self.select_star(idx);
                }
            }
            Err(err) => {
                warn!("Load failed ({PATH}): {err}");
                self.export_status = Some("No saved snapshot found".into());
                self.dirty_ui = true;
            }
        }
    }

    pub fn step_batch(&mut self, ticks: u16) {
        if ticks == 0 {
            return;
        }
        self.sim.advance_ticks(ticks);
        if self.follow_live {
            self.view_tick = self.sim.generated_max_tick();
            self.refresh_expanded_system();
        }
        self.dirty_glossary = true;
        self.dirty_map = true;
        self.dirty_chart = true;
        self.dirty_ui = true;
    }

    pub fn set_view_tick(&mut self, tick: u16) {
        let clamped = tick.min(self.sim.generated_max_tick());
        if clamped == self.view_tick {
            return;
        }
        self.view_tick = clamped;
        self.follow_live = clamped == self.sim.generated_max_tick();
        self.query.offset = 0;
        self.refresh_expanded_system();
        self.dirty_glossary = true;
        self.dirty_map = true;
        self.dirty_chart = true;
        self.dirty_ui = true;
    }

    pub fn snap_to_live(&mut self) {
        let max_t = self.sim.generated_max_tick();
        self.follow_live = true;
        if self.view_tick != max_t {
            self.view_tick = max_t;
            self.query.offset = 0;
            self.refresh_expanded_system();
            self.dirty_glossary = true;
            self.dirty_map = true;
            self.dirty_chart = true;
            self.dirty_ui = true;
        }
    }

    pub fn select_star(&mut self, star_index: u32) {
        if self.selected_star_index == Some(star_index) && self.expanded_system.is_some() {
            return;
        }
        self.selected_star_index = Some(star_index);
        self.focus_target = FocusTarget::Star;
        self.refresh_expanded_system();
        self.dirty_map = true;
        self.dirty_system_mesh = true;
        self.dirty_ui = true;
    }

    pub fn set_view_mode(&mut self, mode: ViewMode) {
        if self.view_mode != mode {
            self.view_mode = mode;
            self.dirty_system_mesh = true;
            self.dirty_ui = true;
        }
    }

    pub fn set_focus_target(&mut self, target: FocusTarget) {
        if self.focus_target != target {
            self.focus_target = target;
            self.dirty_ui = true;
        }
    }

    pub fn set_chart_mode(&mut self, mode: ChartMode) {
        if self.chart_mode != mode {
            self.chart_mode = mode;
            self.dirty_chart = true;
            self.dirty_ui = true;
        }
    }

    pub fn set_glossary_sort(&mut self, sort: GlossarySort) {
        if self.query.sort != sort {
            self.query.sort = sort;
            self.query.offset = 0;
            self.dirty_glossary = true;
            self.dirty_ui = true;
        }
    }

    pub fn export_history_csv_to_disk(&mut self) {
        let filename = format!(
            "aeon_seed_{}_t{}.csv",
            self.seed_value,
            self.sim.generated_max_tick()
        );
        let csv = self.sim.export_history_csv();
        #[cfg(not(target_arch = "wasm32"))]
        let result = std::fs::write(&filename, csv).map_err(|e| e.to_string());
        #[cfg(target_arch = "wasm32")]
        let result = wasm_trigger_csv_download(&filename, &csv);

        match result {
            Ok(()) => {
                info!("Exported epoch history to {filename}");
                self.export_status = Some(format!("Exported {filename}"));
            }
            Err(err) => {
                warn!("Failed to export CSV {filename}: {err}");
                self.export_status = Some(format!("CSV error: {err}"));
            }
        }
        self.dirty_ui = true;
    }

    // ==================== Intuitive Filter Helpers ====================

    /// Smart solo-first spectral class selection:
    /// - If all 7 classes are currently enabled (`0x7F`), clicking `G` isolates ONLY `G`.
    /// - Otherwise toggles `cls` in/out of the active set; turning off the last class resets to All.
    pub fn click_spectral_class(&mut self, cls: SpectralClass) {
        let bit = cls.bit();
        if (self.query.spectral_mask & 0x7F) == 0x7F {
            self.query.spectral_mask = bit;
        } else {
            self.query.spectral_mask ^= bit;
            if (self.query.spectral_mask & 0x7F) == 0 {
                self.query.spectral_mask = 0x7F;
            }
        }
        self.query.offset = 0;
        self.dirty_glossary = true;
    }

    pub fn set_all_spectral_classes(&mut self) {
        self.query.spectral_mask = 0x7F;
        self.query.offset = 0;
        self.dirty_glossary = true;
    }

    pub fn biosphere_mode(&self) -> BiosphereMode {
        if self.query.sterilized_only {
            BiosphereMode::Sterilized
        } else if self.query.spacefaring == Some(true) {
            BiosphereMode::Spacefaring
        } else if self.query.origin == Some(OriginType::Abiogenesis) {
            BiosphereMode::Abiogenesis
        } else if self.query.origin == Some(OriginType::Panspermia) {
            BiosphereMode::Panspermia
        } else {
            match self.query.life_status {
                LifeFilter::Any => BiosphereMode::Any,
                LifeFilter::NoLife => BiosphereMode::Lifeless,
                LifeFilter::HasLife => BiosphereMode::AnyLife,
            }
        }
    }

    pub fn set_biosphere_mode(&mut self, mode: BiosphereMode) {
        self.query.life_status = LifeFilter::Any;
        self.query.origin = None;
        self.query.spacefaring = None;
        self.query.sterilized_only = false;
        match mode {
            BiosphereMode::Any => {}
            BiosphereMode::Lifeless => {
                self.query.life_status = LifeFilter::NoLife;
            }
            BiosphereMode::AnyLife => {
                self.query.life_status = LifeFilter::HasLife;
            }
            BiosphereMode::Abiogenesis => {
                self.query.life_status = LifeFilter::HasLife;
                self.query.origin = Some(OriginType::Abiogenesis);
            }
            BiosphereMode::Panspermia => {
                self.query.life_status = LifeFilter::HasLife;
                self.query.origin = Some(OriginType::Panspermia);
            }
            BiosphereMode::Spacefaring => {
                self.query.life_status = LifeFilter::HasLife;
                self.query.spacefaring = Some(true);
            }
            BiosphereMode::Sterilized => {
                self.query.sterilized_only = true;
            }
        }
        self.query.offset = 0;
        self.dirty_glossary = true;
    }

    pub fn metallicity_filter(&self) -> MetallicityFilter {
        match (self.query.metallicity_min, self.query.metallicity_max) {
            (None, Some(1)) => MetallicityFilter::Low,
            (Some(2), None) => MetallicityFilter::Mid,
            (Some(4), None) => MetallicityFilter::Rich,
            _ => MetallicityFilter::Any,
        }
    }

    pub fn set_metallicity_filter(&mut self, z: MetallicityFilter) {
        match z {
            MetallicityFilter::Any => {
                self.query.metallicity_min = None;
                self.query.metallicity_max = None;
            }
            MetallicityFilter::Low => {
                self.query.metallicity_min = None;
                self.query.metallicity_max = Some(1);
            }
            MetallicityFilter::Mid => {
                self.query.metallicity_min = Some(2);
                self.query.metallicity_max = None;
            }
            MetallicityFilter::Rich => {
                self.query.metallicity_min = Some(4);
                self.query.metallicity_max = None;
            }
        }
        self.query.offset = 0;
        self.dirty_glossary = true;
    }

    pub fn planet_count_filter(&self) -> PlanetCountFilter {
        match self.query.min_planet_bucket {
            None | Some(0) => PlanetCountFilter::Any,
            Some(1..=2) => PlanetCountFilter::HasPlanets,
            Some(3) => PlanetCountFilter::Multi,
            Some(_) => PlanetCountFilter::Rich,
        }
    }

    pub fn set_planet_count_filter(&mut self, pf: PlanetCountFilter) {
        self.query.min_planet_bucket = match pf {
            PlanetCountFilter::Any => None,
            PlanetCountFilter::HasPlanets => Some(1),
            PlanetCountFilter::Multi => Some(3),
            PlanetCountFilter::Rich => Some(4),
        };
        self.query.offset = 0;
        self.dirty_glossary = true;
    }

    pub fn region_choice(&self) -> RegionChoice {
        if self.query.any_spiral_arm {
            RegionChoice::Arms
        } else {
            match self.query.region {
                None => RegionChoice::All,
                Some(GalacticRegion::Bulge) => RegionChoice::Bulge,
                Some(GalacticRegion::SpiralArm(_)) => RegionChoice::Arms,
                Some(GalacticRegion::InterArm) => RegionChoice::InterArm,
                Some(GalacticRegion::Halo) => RegionChoice::Halo,
            }
        }
    }

    pub fn set_region_choice(&mut self, choice: RegionChoice) {
        self.query.any_spiral_arm = false;
        self.query.region = None;
        match choice {
            RegionChoice::All => {}
            RegionChoice::Bulge => self.query.region = Some(GalacticRegion::Bulge),
            RegionChoice::Arms => self.query.any_spiral_arm = true,
            RegionChoice::InterArm => self.query.region = Some(GalacticRegion::InterArm),
            RegionChoice::Halo => self.query.region = Some(GalacticRegion::Halo),
        }
        self.query.offset = 0;
        self.dirty_glossary = true;
    }

    pub fn apply_filter_preset(&mut self, preset: FilterPreset) {
        self.query = GlossaryQuery {
            limit: GLOSSARY_PAGE_SIZE,
            ..Default::default()
        };
        match preset {
            FilterPreset::AllLiving => {}
            FilterPreset::Abiogenesis => {
                self.set_biosphere_mode(BiosphereMode::Abiogenesis);
            }
            FilterPreset::Panspermia => {
                self.set_biosphere_mode(BiosphereMode::Panspermia);
            }
            FilterPreset::Spacefaring => {
                self.set_biosphere_mode(BiosphereMode::Spacefaring);
            }
            FilterPreset::EarthLike => {
                self.query.spectral_mask =
                    SpectralClass::F.bit() | SpectralClass::G.bit() | SpectralClass::K.bit();
                self.query.solvent_mask = SolventFlags::WATER;
                self.query.min_planet_bucket = Some(1);
                self.query.metallicity_min = Some(2);
            }
        }
        self.query.offset = 0;
        self.dirty_glossary = true;
    }

    /// Plain-English summary of active star-system filters.
    pub fn active_filter_summary(&self) -> String {
        if !self.query.has_active_filters() {
            return "Showing: All living star systems".into();
        }
        let mut parts: Vec<String> = Vec::new();
        if (self.query.spectral_mask & 0x7F) != 0x7F {
            let mut letters = String::new();
            for cls in SpectralClass::ALL {
                if (self.query.spectral_mask & cls.bit()) != 0 {
                    if !letters.is_empty() {
                        letters.push(',');
                    }
                    letters.push(cls.letter());
                }
            }
            parts.push(format!("Class {letters}"));
        }
        match self.biosphere_mode() {
            BiosphereMode::Any => {}
            BiosphereMode::Lifeless => parts.push("Lifeless".into()),
            BiosphereMode::AnyLife => parts.push("Has Life".into()),
            BiosphereMode::Abiogenesis => parts.push("Abiogenesis".into()),
            BiosphereMode::Panspermia => parts.push("Panspermia".into()),
            BiosphereMode::Spacefaring => parts.push("Spacefaring".into()),
            BiosphereMode::Sterilized => parts.push("Sterilized".into()),
        }
        if !self.query.solvent_mask.is_empty() {
            let mut s = Vec::new();
            if self.query.solvent_mask.has_water() {
                s.push("Water");
            }
            if self.query.solvent_mask.has_methane() {
                s.push("Methane");
            }
            if self.query.solvent_mask.has_subsurface() {
                s.push("Brine");
            }
            let sep = if self.query.require_all_solvents { "+" } else { "/" };
            parts.push(s.join(sep));
        }
        match self.planet_count_filter() {
            PlanetCountFilter::Any => {}
            PlanetCountFilter::HasPlanets => parts.push("1+ Planets".into()),
            PlanetCountFilter::Multi => parts.push("4+ Planets".into()),
            PlanetCountFilter::Rich => parts.push("6+ Planets".into()),
        }
        match self.metallicity_filter() {
            MetallicityFilter::Any => {}
            MetallicityFilter::Low => parts.push("Low Z".into()),
            MetallicityFilter::Mid => parts.push("Mid+ Z".into()),
            MetallicityFilter::Rich => parts.push("Metal-Rich".into()),
        }
        match self.region_choice() {
            RegionChoice::All => {}
            RegionChoice::Bulge => parts.push("Bulge".into()),
            RegionChoice::Arms => parts.push("Spiral Arms".into()),
            RegionChoice::InterArm => parts.push("Inter-Arm".into()),
            RegionChoice::Halo => parts.push("Halo".into()),
        }
        format!("Filter: {}", parts.join(" · "))
    }

    pub fn refresh_expanded_system(&mut self) {
        if let Some(idx) = self.selected_star_index {
            self.expanded_system = expand_system_from_sim(&self.sim, idx as usize, self.view_tick);
            if let Some(sys) = &self.expanded_system {
                match self.focus_target {
                    FocusTarget::Star => {}
                    FocusTarget::Planet(pi) => {
                        if pi >= sys.planets.len() {
                            self.focus_target = FocusTarget::Star;
                        }
                    }
                    FocusTarget::Moon(pi, mi) => {
                        if sys
                            .planets
                            .get(pi)
                            .is_none_or(|p| mi >= p.moons.len())
                        {
                            self.focus_target = FocusTarget::Star;
                        }
                    }
                }
            }
            self.dirty_system_mesh = true;
        }
    }

    pub fn refresh_cached_queries(&mut self) {
        if self.dirty_glossary {
            self.glossary_result = filter_glossary(&self.sim, self.view_tick, &self.query);
            if self.query.offset > 0 && self.query.offset >= self.glossary_result.total_matches {
                self.query.offset = 0;
                self.glossary_result = filter_glossary(&self.sim, self.view_tick, &self.query);
            }
            let (total, markers) =
                sample_map_markers(&self.sim, self.view_tick, &self.query, MAX_MAP_MARKERS);
            self.map_total_matches = total;
            self.map_markers = markers;
            self.dirty_glossary = false;
            self.dirty_map = true;
            self.dirty_galaxy_3d = true;
            self.dirty_ui = true;
        }
    }
}

/// Plugin advancing the simulation clock according to `PlaybackSpeed` and keeping queries fresh.
pub struct SimRunnerPlugin;

impl Plugin for SimRunnerPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(SimRunner::new(SimPreset::Balanced, 42))
            .add_systems(Update, (tick_epoch_clock, refresh_queries_system).chain());
    }
}

fn tick_epoch_clock(time: Res<Time>, mut runner: ResMut<SimRunner>) {
    match runner.speed {
        PlaybackSpeed::Paused => {
            runner.step_accumulator = 0.0;
        }
        PlaybackSpeed::Normal => {
            runner.step_accumulator += time.delta_secs();
            if runner.step_accumulator >= 0.20 {
                runner.step_accumulator = 0.0;
                runner.step_batch(1);
            }
        }
        PlaybackSpeed::Fast => {
            runner.step_accumulator += time.delta_secs();
            if runner.step_accumulator >= 0.06 {
                runner.step_accumulator = 0.0;
                runner.step_batch(4);
            }
        }
    }
}

fn refresh_queries_system(mut runner: ResMut<SimRunner>) {
    runner.refresh_cached_queries();
}

#[cfg(target_arch = "wasm32")]
fn wasm_local_storage_set(key: &str, value: &str) -> Result<(), String> {
    let win = web_sys::window().ok_or_else(|| "no window".to_string())?;
    let storage = win
        .local_storage()
        .map_err(|_| "localStorage unavailable".to_string())?
        .ok_or_else(|| "localStorage unavailable".to_string())?;
    storage
        .set_item(key, value)
        .map_err(|_| "localStorage write failed".to_string())
}

#[cfg(target_arch = "wasm32")]
fn wasm_local_storage_get(key: &str) -> Result<String, String> {
    let win = web_sys::window().ok_or_else(|| "no window".to_string())?;
    let storage = win
        .local_storage()
        .map_err(|_| "localStorage unavailable".to_string())?
        .ok_or_else(|| "localStorage unavailable".to_string())?;
    storage
        .get_item(key)
        .map_err(|_| "localStorage read failed".to_string())?
        .ok_or_else(|| "no saved snapshot".to_string())
}

#[cfg(target_arch = "wasm32")]
fn wasm_trigger_csv_download(filename: &str, contents: &str) -> Result<(), String> {
    use wasm_bindgen::JsCast;

    let win = web_sys::window().ok_or_else(|| "no window".to_string())?;
    let doc = win.document().ok_or_else(|| "no document".to_string())?;

    let parts = js_sys::Array::new();
    parts.push(&wasm_bindgen::JsValue::from_str(contents));
    let opts = web_sys::BlobPropertyBag::new();
    opts.set_type("text/csv;charset=utf-8;");
    let blob = web_sys::Blob::new_with_str_sequence_and_options(&parts, &opts)
        .map_err(|_| "Blob creation failed".to_string())?;
    let url = web_sys::Url::create_object_url_with_blob(&blob)
        .map_err(|_| "Object URL failed".to_string())?;

    let el = doc
        .create_element("a")
        .map_err(|_| "createElement failed".to_string())?;
    let anchor: web_sys::HtmlAnchorElement =
        el.dyn_into().map_err(|_| "anchor cast failed".to_string())?;
    anchor.set_href(&url);
    anchor.set_download(filename);
    anchor.click();
    let _ = web_sys::Url::revoke_object_url(&url);
    Ok(())
}
