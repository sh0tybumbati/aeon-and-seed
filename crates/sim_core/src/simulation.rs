//! Forward-stepping aeon simulation engine, spatial-grid panspermia propagation,
//! and macro `EpochSummary` time-series recorder.

use std::collections::HashMap;

use rand::Rng;
use rand_distr::{Distribution, Poisson};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::astro::{death_enrichment, derive_star_physics, sfr_curve_factor};
use crate::config::SimConfig;
use crate::ids::{
    GRID_X, GRID_Y, GRID_Z, GalacticRegion, GalaxySeed, SectorCoord, SectorId, StarId,
    TOTAL_SECTORS,
};
use crate::planets::summarize_planetary_system;
use crate::record::{OriginType, SolventFlags, StarRecord};
use crate::rng::{
    DOMAIN_BIO_TICK, DOMAIN_HAZARD, DOMAIN_PANSPERMIA, DOMAIN_SECTOR_BIRTH, DetRng,
    derive_star_position_by_id, hash_u64_pair, sector_density_and_region,
};

/// Macro statistics recorded at every generated tick for time-series charting
/// (abiogenesis vs. panspermia curves, stellar demographics, and metallicity).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EpochSummary {
    pub tick: u16,
    pub time_gyr: f32,
    pub total_stars_born: u64,
    pub living_stars: u64,
    pub dead_stars: u64,
    pub stars_born_this_tick: u64,
    pub stars_died_this_tick: u64,
    pub supernovae_this_tick: u64,
    pub mean_metallicity: f32,
    pub planetary_living_stars: u64,
    pub habitable_living_stars: u64,
    pub active_abiogenesis_stars: u64,
    pub active_panspermia_stars: u64,
    pub cumulative_abiogenesis_stars: u64,
    pub cumulative_panspermia_stars: u64,
    pub active_spacefaring_stars: u64,
    pub cumulative_spacefaring_stars: u64,
    pub sterilizations_this_tick: u64,
    /// Active living biospheres per solvent regime: `[Water, Methane, Subsurface]`.
    pub solvent_biosphere_counts: [u64; 3],
    /// Living main-sequence stars per spectral class `[O, B, A, F, G, K, M]`.
    pub spectral_living_counts: [u64; 7],
}

/// Per-sector coarse state on the `64 x 64 x 16` galactic grid.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SectorState {
    pub density_weight: f32,
    pub region: GalacticRegion,
    pub gas_mass: f32,
    pub metallicity: f32,
    pub local_star_count: u32,
    pub recent_supernovae: u32,
    /// Indices into `SimulationState::stars` for living stars with at least one habitable solvent.
    pub habitable_stars: Vec<u32>,
    /// Indices into `SimulationState::stars` for living spacefaring donor stars in this sector.
    pub active_donors: Vec<u32>,
}

/// Sparse record of a deliberate panspermia seeding event (donor star -> target star at `tick`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PanspermiaLink {
    pub donor_index: u32,
    pub target_index: u32,
    pub tick: u16,
}

/// Sparse record of a core-collapse supernova event (`M >= 8 M_sun`) for galactic map flash overlays.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupernovaEvent {
    pub star_index: u32,
    pub tick: u16,
}

/// Active spacefaring donor wavefront at a scrubbed `view_tick`, used for galactic map visualization.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct DonorWavefront {
    pub donor_index: u32,
    pub position_ly: [f32; 3],
    pub reach_ly: f32,
    pub spacefaring_tick: u16,
}

/// Analytical vs. simulated 7-factor Drake equation snapshot at an arbitrary `view_tick`.
///
/// Classical equation: `N = R* · f_p · n_e · f_l · f_i · f_c · L`
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct DrakeSnapshot {
    pub view_tick: u16,
    /// Recent average star formation rate `R*` (stars per Gyr).
    pub r_star_per_gyr: f32,
    /// Configured `f_p` and realized fraction of living stars with planets.
    pub f_p_config: f32,
    pub f_p_realized: f32,
    /// Configured `n_e` scale and realized habitable-system fraction per planetary star.
    pub n_e_scale: f32,
    pub n_e_realized: f32,
    /// Classical Drake probabilities in `[0, 1]`.
    pub f_l: f32,
    pub f_i: f32,
    pub f_c: f32,
    /// Civilization active communicative / seeding longevity `L` (in Gyr).
    pub longevity_gyr: f32,
    /// Analytical steady-state Drake prediction `N_Drake` (abiogenesis-only baseline).
    pub n_drake_analytical: f32,
    /// Actual active communicating/spacefaring civilizations in the galaxy at `view_tick`.
    pub n_simulated_active: u64,
    /// `N_sim / N_Drake` (>1.0 indicates panspermia amplification beyond local abiogenesis).
    pub amplification_ratio: f32,
}

/// Incremental running counters kept in sync across aeon ticks.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct LiveCounters {
    living_stars: u64,
    dead_stars: u64,
    planetary_living_stars: u64,
    habitable_living_stars: u64,
    active_abiogenesis_stars: u64,
    active_panspermia_stars: u64,
    cumulative_abiogenesis_stars: u64,
    cumulative_panspermia_stars: u64,
    active_spacefaring_stars: u64,
    cumulative_spacefaring_stars: u64,
    solvent_biosphere_counts: [u64; 3],
    spectral_living_counts: [u64; 7],
}

/// Primary headless simulation state for Aeon & Seed.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimulationState {
    seed: GalaxySeed,
    config: SimConfig,
    current_tick: u16,
    stars: Vec<StarRecord>,
    sectors: Vec<SectorState>,
    /// Indices of sectors with `density_weight > 0`, precomputed once for fast stepping.
    active_sector_ids: Vec<u16>,
    /// Stars scheduled to die at each future tick (`death_tick < u16::MAX`).
    death_buckets: HashMap<u16, Vec<u32>>,
    /// Exact tick when a star became spacefaring (for exact backward scrubbing).
    spacefaring_ticks: HashMap<u32, u16>,
    /// Exact tick when a spacefaring civilization's communicative/seeding window `L` expires.
    spacefaring_expiries: HashMap<u32, u16>,
    /// O(1) schedule of civilizations expiring at each future tick (`sf_tick + L_ticks`).
    spacefaring_expiry_buckets: HashMap<u16, Vec<u32>>,
    /// Exact tick when a star's biosphere was sterilized (cleared if later recolonized).
    sterilization_ticks: HashMap<u32, u16>,
    /// Chronological list of deliberate panspermia seeding links (naturally sorted by `tick`).
    panspermia_links: Vec<PanspermiaLink>,
    /// Latest panspermia donor link per target star index (for O(1) inspector & ancestor chain lookup).
    seeded_by: HashMap<u32, PanspermiaLink>,
    /// Chronological list of core-collapse supernovae (sorted by `tick`) for map flashes & GHZ hazards.
    supernova_events: Vec<SupernovaEvent>,
    /// Compact lookup from `StarId` -> index in `stars`? Avoided for 100M memory budget;
    /// lookup by `StarId` scans or uses `star_index` returned by glossary queries.
    counters: LiveCounters,
    history: Vec<EpochSummary>,
}

impl SimulationState {
    /// Initializes a new deterministic galaxy simulation at tick 0.
    pub fn new(seed: GalaxySeed, config: SimConfig) -> Self {
        let mut raw_weights = Vec::with_capacity(TOTAL_SECTORS);
        let mut regions = Vec::with_capacity(TOTAL_SECTORS);
        let mut weight_sum = 0.0f64;

        for idx in 0..TOTAL_SECTORS {
            let sid = SectorId(idx as u16);
            let (w, reg) = sector_density_and_region(sid, &config.galaxy);
            raw_weights.push(w);
            regions.push(reg);
            weight_sum += w as f64;
        }

        let inv_sum = if weight_sum > 0.0 {
            1.0 / weight_sum
        } else {
            1.0 / (TOTAL_SECTORS as f64)
        };

        // Estimate total lifetime galaxy star budget for gas reservoir scaling
        let nominal_total_stars = (config.sfr.peak_stars_per_tick as f64)
            * ((config.sfr.peak_time_gyr + config.sfr.decay_timescale_gyr * 1.5) as f64
                * 1000.0
                / config.tick_myr.max(0.1) as f64)
            * (config.sfr.initial_gas_pool_multiplier as f64);

        let mut sectors = Vec::with_capacity(TOTAL_SECTORS);
        let mut active_sector_ids = Vec::with_capacity(TOTAL_SECTORS / 2);

        for idx in 0..TOTAL_SECTORS {
            let norm_w = (raw_weights[idx] as f64 * inv_sum) as f32;
            if norm_w > 1e-8 {
                active_sector_ids.push(idx as u16);
            }
            let gas_mass = (norm_w as f64 * nominal_total_stars).max(0.0) as f32;
            sectors.push(SectorState {
                density_weight: norm_w,
                region: regions[idx],
                gas_mass,
                metallicity: config.metallicity.initial_metallicity,
                local_star_count: 0,
                recent_supernovae: 0,
                habitable_stars: Vec::new(),
                active_donors: Vec::new(),
            });
        }

        let mut state = Self {
            seed,
            config,
            current_tick: 0,
            stars: Vec::new(),
            sectors,
            active_sector_ids,
            death_buckets: HashMap::new(),
            spacefaring_ticks: HashMap::new(),
            spacefaring_expiries: HashMap::new(),
            spacefaring_expiry_buckets: HashMap::new(),
            sterilization_ticks: HashMap::new(),
            panspermia_links: Vec::new(),
            seeded_by: HashMap::new(),
            supernova_events: Vec::new(),
            counters: LiveCounters::default(),
            history: Vec::with_capacity(256),
        };

        // Optional primordial burst at tick 0
        let burst = state.config.sfr.initial_burst_stars;
        let born = if burst > 0 {
            state.birth_cohort(0, burst)
        } else {
            0
        };

        let summary0 = state.build_epoch_summary(0, born, 0, 0, 0);
        state.history.push(summary0);
        state
    }

    #[inline]
    pub const fn seed(&self) -> GalaxySeed {
        self.seed
    }

    #[inline]
    pub const fn config(&self) -> &SimConfig {
        &self.config
    }

    /// Mutable access to tunable simulation parameters between ticks (e.g. from UI sliders).
    pub fn config_mut(&mut self) -> &mut SimConfig {
        &mut self.config
    }

    /// Highest generated tick (`0..=current_tick` can be scrubbed non-destructively).
    #[inline]
    pub const fn current_tick(&self) -> u16 {
        self.current_tick
    }

    #[inline]
    pub const fn generated_max_tick(&self) -> u16 {
        self.current_tick
    }

    #[inline]
    pub fn tick_to_gyr(&self, tick: u16) -> f32 {
        (tick as f32) * self.config.tick_myr * 0.001
    }

    #[inline]
    pub fn stars(&self) -> &[StarRecord] {
        &self.stars
    }

    #[inline]
    pub fn sectors(&self) -> &[SectorState] {
        &self.sectors
    }

    #[inline]
    pub fn history(&self) -> &[EpochSummary] {
        &self.history
    }

    #[inline]
    pub fn summary_at(&self, tick: u16) -> Option<&EpochSummary> {
        self.history.get(tick as usize)
    }

    /// Exports the full recorded `EpochSummary` history as a clean RFC-4180 CSV string
    /// ready for external analysis or plotting.
    pub fn export_history_csv(&self) -> String {
        use std::fmt::Write;
        let mut out = String::with_capacity(self.history.len() * 110 + 256);
        out.push_str(
            "tick,time_gyr,total_stars_born,living_stars,dead_stars,stars_born,stars_died,supernovae,mean_metallicity,habitable_living,active_abiogenesis,active_panspermia,cumulative_abiogenesis,cumulative_panspermia,active_spacefaring,cumulative_spacefaring,sterilizations,water_biospheres,methane_biospheres,subsurface_biospheres\n",
        );
        for h in &self.history {
            let _ = writeln!(
                out,
                "{},{:.4},{},{},{},{},{},{},{:.5},{},{},{},{},{},{},{},{},{},{},{}",
                h.tick,
                h.time_gyr,
                h.total_stars_born,
                h.living_stars,
                h.dead_stars,
                h.stars_born_this_tick,
                h.stars_died_this_tick,
                h.supernovae_this_tick,
                h.mean_metallicity,
                h.habitable_living_stars,
                h.active_abiogenesis_stars,
                h.active_panspermia_stars,
                h.cumulative_abiogenesis_stars,
                h.cumulative_panspermia_stars,
                h.active_spacefaring_stars,
                h.cumulative_spacefaring_stars,
                h.sterilizations_this_tick,
                h.solvent_biosphere_counts[0],
                h.solvent_biosphere_counts[1],
                h.solvent_biosphere_counts[2],
            );
        }
        out
    }

    /// Evaluates whether star `star_idx` had an active biosphere at `view_tick`,
    /// respecting birth, death, origin tick, and sterilization tick for exact backward scrubbing.
    #[inline]
    pub fn star_origin_at(&self, star_idx: usize, view_tick: u16) -> OriginType {
        let rec = &self.stars[star_idx];
        let orig = rec.origin_at(view_tick);
        if matches!(orig, OriginType::None) {
            return OriginType::None;
        }
        if rec.was_sterilized() {
            if let Some(&ster_tick) = self.sterilization_ticks.get(&(star_idx as u32)) {
                // If sterilized AFTER origin and not recolonized afterward, biosphere died at ster_tick
                if let Some(o_tick) = rec.origin_tick() {
                    if ster_tick >= o_tick && view_tick >= ster_tick {
                        return OriginType::None;
                    }
                }
            }
        }
        orig
    }

    /// Evaluates whether star `star_idx` was actively spacefaring/communicating at `view_tick`
    /// within its Drake longevity window `L` (zero future leakage when scrubbing backward).
    #[inline]
    pub fn star_is_spacefaring_at(&self, star_idx: usize, view_tick: u16) -> bool {
        let rec = &self.stars[star_idx];
        if !rec.is_spacefaring() || !rec.is_alive_at(view_tick) {
            return false;
        }
        if matches!(self.star_origin_at(star_idx, view_tick), OriginType::None) {
            return false;
        }
        let idx_u32 = star_idx as u32;
        let Some(&sf_tick) = self.spacefaring_ticks.get(&idx_u32) else {
            return false;
        };
        if view_tick < sf_tick {
            return false;
        }
        match self.spacefaring_expiries.get(&idx_u32) {
            Some(&exp_tick) => view_tick < exp_tick,
            None => true,
        }
    }

    /// Computes the 7-factor analytical Drake equation estimate (`N_Drake`) alongside
    /// the actual simulated active communicating/spacefaring count at `view_tick`.
    pub fn drake_snapshot(&self, view_tick: u16) -> DrakeSnapshot {
        let t = view_tick.min(self.current_tick);
        let summary = self
            .summary_at(t)
            .cloned()
            .unwrap_or_default();

        // Recent average star formation rate R* (stars / Gyr) over up to last 20 ticks
        let win_start = t.saturating_sub(19);
        let mut born_sum = 0u64;
        let mut ticks_counted = 0u64;
        for k in win_start..=t {
            if let Some(h) = self.summary_at(k) {
                born_sum += h.stars_born_this_tick;
                ticks_counted += 1;
            }
        }
        let tick_gyr = (self.config.tick_myr * 0.001).max(1e-5);
        let r_star_per_gyr = if ticks_counted > 0 {
            (born_sum as f32) / ((ticks_counted as f32) * tick_gyr)
        } else {
            0.0
        };

        let f_p_realized = if summary.living_stars > 0 {
            (summary.planetary_living_stars as f32) / (summary.living_stars as f32)
        } else {
            0.0
        };
        let n_e_realized = if summary.planetary_living_stars > 0 {
            (summary.habitable_living_stars as f32) / (summary.planetary_living_stars as f32)
        } else {
            0.0
        };

        let d = &self.config.drake;
        let longevity_gyr = (d.civilization_longevity_myr * 0.001).max(0.0);
        let n_drake_analytical = r_star_per_gyr
            * f_p_realized
            * n_e_realized
            * d.f_l.clamp(0.0, 1.0)
            * d.f_i.clamp(0.0, 1.0)
            * d.f_c.clamp(0.0, 1.0)
            * longevity_gyr;

        let n_simulated_active = summary.active_spacefaring_stars;
        let amplification_ratio = if n_drake_analytical > 0.01 {
            (n_simulated_active as f32) / n_drake_analytical
        } else {
            0.0
        };

        DrakeSnapshot {
            view_tick: t,
            r_star_per_gyr,
            f_p_config: d.f_p,
            f_p_realized,
            n_e_scale: d.n_e_scale,
            n_e_realized,
            f_l: d.f_l,
            f_i: d.f_i,
            f_c: d.f_c,
            longevity_gyr,
            n_drake_analytical,
            n_simulated_active,
            amplification_ratio,
        }
    }

    /// Returns true if `star_idx` had been sterilized on or before `view_tick`.
    #[inline]
    pub fn star_was_sterilized_at(&self, star_idx: usize, view_tick: u16) -> bool {
        let rec = &self.stars[star_idx];
        if !rec.was_sterilized() {
            return false;
        }
        match self.sterilization_ticks.get(&(star_idx as u32)) {
            Some(&st) => st <= view_tick,
            None => false,
        }
    }

    /// Returns core-collapse supernovae that occurred within `[view_tick - window_ticks ..= view_tick]`.
    pub fn recent_supernovae_at(&self, view_tick: u16, window_ticks: u16) -> &[SupernovaEvent] {
        let min_tick = view_tick.saturating_sub(window_ticks);
        let start = self.supernova_events.partition_point(|e| e.tick < min_tick);
        let end = self.supernova_events.partition_point(|e| e.tick <= view_tick);
        &self.supernova_events[start..end]
    }

    /// Returns the exact tick a star reached spacefaring status, if any.
    #[inline]
    pub fn spacefaring_tick_of(&self, star_idx: usize) -> Option<u16> {
        self.spacefaring_ticks.get(&(star_idx as u32)).copied()
    }

    /// All recorded panspermia seeding links across generated history (sorted by `tick`).
    #[inline]
    pub fn panspermia_links(&self) -> &[PanspermiaLink] {
        &self.panspermia_links
    }

    /// Returns the slice of panspermia links that occurred on or before `view_tick` (O(log N) scrub).
    #[inline]
    pub fn panspermia_links_up_to(&self, view_tick: u16) -> &[PanspermiaLink] {
        let end = self.panspermia_links.partition_point(|l| l.tick <= view_tick);
        &self.panspermia_links[..end]
    }

    /// Returns the panspermia donor link for `star_idx` at `view_tick`, if it was seeded on or before `view_tick`.
    pub fn donor_of(&self, star_idx: usize, view_tick: u16) -> Option<PanspermiaLink> {
        if !matches!(self.star_origin_at(star_idx, view_tick), OriginType::Panspermia) {
            return None;
        }
        let link = *self.seeded_by.get(&(star_idx as u32))?;
        if link.tick <= view_tick {
            Some(link)
        } else {
            None
        }
    }

    /// Counts how many worlds `donor_idx` has seeded up to `view_tick`.
    pub fn seeded_children_count(&self, donor_idx: usize, view_tick: u16) -> usize {
        let d = donor_idx as u32;
        self.panspermia_links_up_to(view_tick)
            .iter()
            .filter(|l| l.donor_index == d)
            .count()
    }

    /// Traces the ancestor lineage chain `(donor -> target)` backward from `star_idx`
    /// up to the originating natural abiogenesis spark at `view_tick`.
    pub fn lineage_chain(&self, star_idx: usize, view_tick: u16) -> Vec<PanspermiaLink> {
        let mut chain = Vec::new();
        let mut cur = star_idx;
        let mut guard = 0usize;
        while let Some(link) = self.donor_of(cur, view_tick) {
            chain.push(link);
            cur = link.donor_index as usize;
            guard += 1;
            if guard >= 64 {
                break;
            }
        }
        chain
    }

    /// Computes active spacefaring donor wavefronts at an arbitrary scrubbed `view_tick`.
    pub fn active_donor_wavefronts(&self, view_tick: u16) -> Vec<DonorWavefront> {
        let p_cfg = &self.config.panspermia;
        if !p_cfg.enabled || p_cfg.max_reach_ly <= 0.0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (&star_idx, &sf_tick) in &self.spacefaring_ticks {
            if sf_tick > view_tick {
                continue;
            }
            if let Some(&exp_tick) = self.spacefaring_expiries.get(&star_idx) {
                if view_tick >= exp_tick {
                    continue;
                }
            }
            let active_age = view_tick.saturating_sub(sf_tick);
            let Some(rec) = self.stars.get(star_idx as usize) else {
                continue;
            };
            if !rec.is_alive_at(view_tick) {
                continue;
            }
            let travel_ticks = active_age.max(1) as f32;
            let wavefront_ly =
                travel_ticks * self.config.tick_myr * 1_000_000.0 * p_cfg.speed_c;
            let reach_ly = p_cfg.max_reach_ly.min(wavefront_ly);
            if reach_ly <= 0.0 {
                continue;
            }
            let position_ly =
                derive_star_position_by_id(self.seed, rec.star_id, &self.config.galaxy);
            out.push(DonorWavefront {
                donor_index: star_idx,
                position_ly,
                reach_ly,
                spacefaring_tick: sf_tick,
            });
        }
        out.sort_unstable_by_key(|w| w.donor_index);
        out
    }

    /// Locates the index of a star by `StarId` (linear scan; prefer keeping `star_index`
    /// from `GlossaryEntry` in interactive loops).
    pub fn find_star_index(&self, star_id: StarId) -> Option<usize> {
        self.stars.iter().position(|r| r.star_id == star_id)
    }

    /// Advances the simulation forward by `n` aeon ticks.
    pub fn advance_ticks(&mut self, n: u16) -> &EpochSummary {
        for _ in 0..n {
            if self.current_tick == u16::MAX {
                break;
            }
            self.step_aeon();
        }
        self.history.last().expect("history always has tick 0")
    }

    /// Advances forward until `current_tick >= target_tick` (no-op if already generated).
    pub fn advance_to(&mut self, target_tick: u16) -> &EpochSummary {
        if target_tick > self.current_tick {
            let delta = target_tick - self.current_tick;
            self.advance_ticks(delta);
        }
        self.history
            .get(target_tick as usize)
            .unwrap_or_else(|| self.history.last().expect("history always has tick 0"))
    }

    /// Advances the simulation forward by one discrete aeon tick and records its `EpochSummary`.
    pub fn step_aeon(&mut self) -> &EpochSummary {
        assert!(
            self.current_tick < u16::MAX,
            "simulation reached maximum u16 tick horizon"
        );
        self.current_tick += 1;
        let t = self.current_tick;

        // 1. Stellar deaths, remnant transitions, and sector metallicity enrichment
        let (died_this_tick, supernovae_this_tick) = self.process_deaths_and_enrichment(t);

        // 1b. Civilization communicative/spacefaring longevity (Drake factor L) expirations
        self.process_spacefaring_expirations(t);

        // 2. Gentle pristine inflow dilution in active sectors
        let dilution = self.config.metallicity.pristine_inflow_dilution.clamp(0.0, 0.25);
        if dilution > 0.0 {
            let floor_z = self.config.metallicity.initial_metallicity;
            for &sid in &self.active_sector_ids {
                let sec = &mut self.sectors[sid as usize];
                sec.metallicity = (sec.metallicity * (1.0 - dilution) + floor_z * dilution)
                    .max(floor_z);
            }
        }

        // 3. Star births for this tick
        let time_gyr = self.tick_to_gyr(t);
        let sfr_mult = sfr_curve_factor(time_gyr, &self.config.sfr);
        let target_births = ((self.config.sfr.peak_stars_per_tick as f32) * sfr_mult).round() as u32;
        let born_this_tick = if target_births > 0 {
            self.birth_cohort(t, target_births)
        } else {
            0
        };

        // 4. Supernova sterilization hazards, natural abiogenesis, and spacefaring emergence
        let sterilizations_this_tick = self.process_local_astrobiology(t);

        // 5. Deliberate panspermia propagation across spatial sector neighborhoods
        if self.config.panspermia.enabled {
            self.process_panspermia(t);
        }

        // 6. Snapshot EpochSummary
        let summary = self.build_epoch_summary(
            t,
            born_this_tick,
            died_this_tick,
            supernovae_this_tick,
            sterilizations_this_tick,
        );
        self.history.push(summary);
        self.history.last().unwrap()
    }

    /// Step 1: Resolve all stars scheduled to die at `tick`, enriching their sectors.
    fn process_deaths_and_enrichment(&mut self, tick: u16) -> (u64, u64) {
        // Reset per-tick supernova counters
        for &sid in &self.active_sector_ids {
            self.sectors[sid as usize].recent_supernovae = 0;
        }

        let Some(dying_indices) = self.death_buckets.remove(&tick) else {
            return (0, 0);
        };

        let mut died_count = 0u64;
        let mut sn_count = 0u64;
        let mut dirty_sectors: Vec<u16> = Vec::new();

        for star_idx_u32 in dying_indices {
            let star_idx = star_idx_u32 as usize;
            let rec = self.stars[star_idx];
            let sid = rec.star_id.sector_id().index();
            let physics = derive_star_physics(self.seed, rec.star_id, self.config.tick_myr);

            died_count += 1;
            self.counters.living_stars = self.counters.living_stars.saturating_sub(1);
            self.counters.dead_stars += 1;
            self.counters.spectral_living_counts[rec.spectral_class().index()] =
                self.counters.spectral_living_counts[rec.spectral_class().index()]
                    .saturating_sub(1);

            if rec.planet_count_bucket() > 0 {
                self.counters.planetary_living_stars =
                    self.counters.planetary_living_stars.saturating_sub(1);
            }

            if !rec.solvent_flags().is_empty() {
                self.counters.habitable_living_stars =
                    self.counters.habitable_living_stars.saturating_sub(1);
                dirty_sectors.push(sid as u16);
            }

            // Decrement active biosphere / spacefaring counters if it was still alive right before death
            let was_active_origin = self.star_origin_at(star_idx, tick.saturating_sub(1));
            if !matches!(was_active_origin, OriginType::None) {
                self.decrement_active_biosphere(was_active_origin, rec.solvent_flags());
                if self.star_is_spacefaring_at(star_idx, tick.saturating_sub(1)) {
                    self.counters.active_spacefaring_stars =
                        self.counters.active_spacefaring_stars.saturating_sub(1);
                    dirty_sectors.push(sid as u16);
                }
            }

            // Enrich host sector metallicity
            let (yield_z, is_sn) = death_enrichment(physics.mass_solar, &self.config.metallicity);
            if yield_z > 0.0 {
                let sec = &mut self.sectors[sid];
                // Normalize enrichment by sector gas/star scale so high-density sectors enrich smoothly
                let denom = (sec.gas_mass + sec.local_star_count as f32 + 12.0).max(12.0);
                let delta_z = (yield_z * 25.0) / denom.sqrt();
                sec.metallicity =
                    (sec.metallicity + delta_z).min(self.config.metallicity.max_metallicity);
                if is_sn {
                    sec.recent_supernovae = sec.recent_supernovae.saturating_add(1);
                    self.supernova_events.push(SupernovaEvent {
                        star_index: star_idx_u32,
                        tick,
                    });
                    sn_count += 1;
                }
            }
        }

        // Prune dead stars from affected sectors' habitable & donor lists
        dirty_sectors.sort_unstable();
        dirty_sectors.dedup();
        let stars_ref = &self.stars;
        for sid in dirty_sectors {
            let sec = &mut self.sectors[sid as usize];
            sec.habitable_stars
                .retain(|&idx| stars_ref[idx as usize].is_alive_at(tick));
            sec.active_donors
                .retain(|&idx| stars_ref[idx as usize].is_alive_at(tick));
        }

        (died_count, sn_count)
    }

    /// Step 1b: Expire spacefaring/communicating civilizations whose Drake longevity window `L`
    /// ends at `tick`, keeping `active_spacefaring_stars` and donor lists exact.
    fn process_spacefaring_expirations(&mut self, tick: u16) {
        let Some(expiring) = self.spacefaring_expiry_buckets.remove(&tick) else {
            return;
        };

        for star_idx_u32 in expiring {
            let star_idx = star_idx_u32 as usize;
            // Only decrement if the civilization was actually still active right before `tick`
            // (not already ended by stellar death or supernova sterilization)
            if self.star_is_spacefaring_at(star_idx, tick.saturating_sub(1))
                && self.stars[star_idx].is_alive_at(tick)
            {
                self.counters.active_spacefaring_stars =
                    self.counters.active_spacefaring_stars.saturating_sub(1);
                let sid = self.stars[star_idx].star_id.sector_id().index();
                self.sectors[sid]
                    .active_donors
                    .retain(|&id| id != star_idx_u32);
            }
        }
    }

    /// Step 3: Deterministically birth `target_births` stars across sectors using rayon.
    fn birth_cohort(&mut self, tick: u16, target_births: u32) -> u64 {
        // Compute gas-weighted sector birth expectations
        let mut total_gas_weight = 0.0f64;
        for &sid in &self.active_sector_ids {
            let sec = &self.sectors[sid as usize];
            if sec.gas_mass > 0.01 {
                total_gas_weight += (sec.density_weight as f64) * (sec.gas_mass as f64).min(1000.0);
            }
        }
        if total_gas_weight <= 0.0 {
            return 0;
        }

        // Deterministic Poisson draw per active sector (parallelized safely with per-sector RNG)
        let seed = self.seed;
        let config = &self.config;
        let sectors_ref = &self.sectors;
        let scale = (target_births as f64) / total_gas_weight;

        #[cfg(not(target_arch = "wasm32"))]
        let birth_sector_iter = self.active_sector_ids.par_iter();
        #[cfg(target_arch = "wasm32")]
        let birth_sector_iter = self.active_sector_ids.iter();

        let sector_batches: Vec<(u16, Vec<StarRecord>)> = birth_sector_iter
            .filter_map(|&sid| {
                let sec = &sectors_ref[sid as usize];
                if sec.gas_mass <= 0.01 {
                    return None;
                }
                let lambda = (sec.density_weight as f64)
                    * (sec.gas_mass as f64).min(1000.0)
                    * scale;
                if lambda <= 1e-9 {
                    return None;
                }

                let key = hash_u64_pair(tick as u64, sid as u64);
                let mut rng = DetRng::for_domain(seed, DOMAIN_SECTOR_BIRTH, key);
                let count_f = if lambda < 100.0 {
                    Poisson::new(lambda).ok()?.sample(&mut rng)
                } else {
                    // Normal approximation for large lambda
                    let std_dev = lambda.sqrt();
                    let u1 = rng.next_f64().max(1e-12);
                    let u2 = rng.next_f64();
                    let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
                    (lambda + std_dev * z).max(0.0).round()
                };
                let count = (count_f as u32).min(sec.gas_mass.ceil() as u32);
                if count == 0 {
                    return None;
                }

                let coord = SectorId(sid).coord();
                let birth_z = sec.metallicity;
                let z_bucket = StarRecord::bucket_metallicity(birth_z);
                let base_local = sec.local_star_count;

                let mut batch = Vec::with_capacity(count as usize);
                for offset in 0..count {
                    let local_idx = base_local.wrapping_add(offset);
                    let star_id = StarId::pack(coord, local_idx, birth_z);
                    let phys = derive_star_physics(seed, star_id, config.tick_myr);
                    let death_tick = tick.saturating_add(phys.lifetime_ticks);
                    let p_summary = summarize_planetary_system(seed, star_id, &phys, config);

                    let rec = StarRecord::new(
                        star_id,
                        tick,
                        death_tick,
                        phys.spectral_class,
                        z_bucket,
                        StarRecord::bucket_planet_count(p_summary.planet_count),
                        p_summary.solvent_flags,
                    );
                    batch.push(rec);
                }

                Some((sid, batch))
            })
            .collect();

        // Append in deterministic ascending sector_id order (par_iter on Vec preserves order)
        let mut total_born = 0u64;
        for (sid, batch) in sector_batches {
            let count = batch.len() as u32;
            let sec = &mut self.sectors[sid as usize];
            sec.local_star_count = sec.local_star_count.wrapping_add(count);
            sec.gas_mass = (sec.gas_mass - count as f32).max(0.0);

            for rec in batch {
                let star_idx = self.stars.len() as u32;
                self.stars.push(rec);
                total_born += 1;

                self.counters.living_stars += 1;
                self.counters.spectral_living_counts[rec.spectral_class().index()] += 1;
                if rec.planet_count_bucket() > 0 {
                    self.counters.planetary_living_stars += 1;
                }

                if !rec.solvent_flags().is_empty() {
                    sec.habitable_stars.push(star_idx);
                    self.counters.habitable_living_stars += 1;
                }

                if rec.death_tick < u16::MAX {
                    self.death_buckets
                        .entry(rec.death_tick)
                        .or_default()
                        .push(star_idx);
                }
            }
        }

        total_born
    }

    /// Step 4: Parallel per-sector evaluation of sterilization hazards, natural abiogenesis,
    /// and intelligent/spacefaring emergence.
    fn process_local_astrobiology(&mut self, tick: u16) -> u64 {
        #[derive(Clone, Copy)]
        enum BioEvent {
            Sterilized(u32),
            Abiogenesis(u32),
            Spacefaring(u32),
        }

        let seed = self.seed;
        let config = &self.config;
        let stars_ref = &self.stars;
        let sectors_ref = &self.sectors;
        let ster_map = &self.sterilization_ticks;
        let tick_gyr = config.tick_myr * 0.001;

        #[cfg(not(target_arch = "wasm32"))]
        let bio_sector_iter = self.active_sector_ids.par_iter();
        #[cfg(target_arch = "wasm32")]
        let bio_sector_iter = self.active_sector_ids.iter();

        let events_by_sector: Vec<(u16, Vec<BioEvent>)> = bio_sector_iter
            .filter_map(|&sid| {
                let sec = &sectors_ref[sid as usize];
                if sec.habitable_stars.is_empty() {
                    return None;
                }

                // Per-tick sterilization probability from supernovae inside this sector
                let hazard_mult = if matches!(sec.region, GalacticRegion::Bulge) {
                    config.hazards.bulge_hazard_multiplier
                } else {
                    1.0
                };
                let p_sterilize = if sec.recent_supernovae > 0 {
                    let rate = (sec.recent_supernovae as f32)
                        * config.hazards.supernova_sterilization_rate
                        * hazard_mult;
                    (1.0 - (-rate).exp()).clamp(0.0, 0.95)
                } else {
                    0.0
                };

                let mut local_events = Vec::new();

                for &star_idx in &sec.habitable_stars {
                    let rec = stars_ref[star_idx as usize];
                    if !rec.is_alive_at(tick) {
                        continue;
                    }

                    // Determine active origin taking prior sterilization into account
                    let mut active_origin = rec.origin_type();
                    let mut blocked_from_recolonize = false;
                    if rec.was_sterilized() {
                        if let Some(&ster_tick) = ster_map.get(&star_idx) {
                            if let Some(o_tick) = rec.origin_tick() {
                                if ster_tick >= o_tick {
                                    active_origin = OriginType::None;
                                    if !config.hazards.allow_recolonization {
                                        blocked_from_recolonize = true;
                                    }
                                }
                            }
                        }
                    }

                    let solvents = rec.solvent_flags();

                    // A. Sterilization check on existing biospheres
                    if !matches!(active_origin, OriginType::None) && p_sterilize > 0.0 {
                        let key = hash_u64_pair(tick as u64, rec.star_id.0);
                        let mut h_rng = DetRng::for_domain(seed, DOMAIN_HAZARD, key);
                        // Spacefaring civilizations are more resilient to local radiation bursts
                        let eff_p = if rec.is_spacefaring() {
                            p_sterilize * 0.25
                        } else {
                            p_sterilize
                        };
                        if h_rng.next_f32() < eff_p {
                            local_events.push(BioEvent::Sterilized(star_idx));
                            continue;
                        }
                    }

                    // B. Natural Abiogenesis roll on unseeded habitable stars
                    if matches!(active_origin, OriginType::None) && !blocked_from_recolonize {
                        let solvent_w = best_solvent_weight(
                            solvents,
                            config.drake.solvent_abiogenesis_weights,
                        );
                        // Heavy elements (metallicity) support prebiotic chemistry
                        let z_mult = (rec.star_id.birth_metallicity() / 0.5).clamp(0.15, 1.5);
                        let rate =
                            config.drake.abiogenesis_rate_per_gyr() * tick_gyr * solvent_w * z_mult;
                        if rate > 0.0 {
                            let p_abio = (1.0 - (-rate).exp()).clamp(0.0, 0.999);
                            let key = hash_u64_pair(tick as u64, rec.star_id.0);
                            let mut b_rng = DetRng::for_domain(seed, DOMAIN_BIO_TICK, key);
                            if b_rng.next_f32() < p_abio {
                                local_events.push(BioEvent::Abiogenesis(star_idx));
                            }
                        }
                        continue;
                    }

                    // C. Spacefaring emergence roll on mature non-spacefaring biospheres (f_i * f_c)
                    if !matches!(active_origin, OriginType::None) && !rec.is_spacefaring() {
                        if let Some(orig_tick) = rec.origin_tick() {
                            let bio_age = tick.saturating_sub(orig_tick);
                            if bio_age >= config.drake.min_evolution_ticks {
                                let solvent_w = best_solvent_weight(
                                    solvents,
                                    config.drake.solvent_spacefaring_weights,
                                );
                                let rate =
                                    config.drake.spacefaring_rate_per_gyr() * tick_gyr * solvent_w;
                                if rate > 0.0 {
                                    let p_sf = (1.0 - (-rate).exp()).clamp(0.0, 0.999);
                                    let key = hash_u64_pair(
                                        (tick as u64) | (1u64 << 32),
                                        rec.star_id.0,
                                    );
                                    let mut sf_rng =
                                        DetRng::for_domain(seed, DOMAIN_BIO_TICK, key);
                                    if sf_rng.next_f32() < p_sf {
                                        local_events.push(BioEvent::Spacefaring(star_idx));
                                    }
                                }
                            }
                        }
                    }
                }

                if local_events.is_empty() {
                    None
                } else {
                    Some((sid, local_events))
                }
            })
            .collect();

        // Apply events sequentially in deterministic order
        let mut sterilizations = 0u64;
        for (sid, events) in events_by_sector {
            for ev in events {
                match ev {
                    BioEvent::Sterilized(star_idx) => {
                        let was_active_sf =
                            self.star_is_spacefaring_at(star_idx as usize, tick.saturating_sub(1));
                        let rec = &mut self.stars[star_idx as usize];
                        let prev_origin = rec.origin_type();
                        let solvents = rec.solvent_flags();

                        rec.set_sterilized(true);
                        rec.set_spacefaring(false);
                        self.sterilization_ticks.insert(star_idx, tick);
                        sterilizations += 1;

                        self.decrement_active_biosphere(prev_origin, solvents);
                        if was_active_sf {
                            self.counters.active_spacefaring_stars =
                                self.counters.active_spacefaring_stars.saturating_sub(1);
                            self.sectors[sid as usize]
                                .active_donors
                                .retain(|&id| id != star_idx);
                        }
                    }
                    BioEvent::Abiogenesis(star_idx) => {
                        let rec = &mut self.stars[star_idx as usize];
                        let solvents = rec.solvent_flags();
                        rec.set_origin(OriginType::Abiogenesis, tick);
                        self.sterilization_ticks.remove(&star_idx);

                        self.counters.active_abiogenesis_stars += 1;
                        self.counters.cumulative_abiogenesis_stars += 1;
                        self.increment_solvent_biospheres(solvents);
                    }
                    BioEvent::Spacefaring(star_idx) => {
                        let rec = &mut self.stars[star_idx as usize];
                        rec.set_spacefaring(true);
                        let l_ticks = self.config.drake.longevity_ticks(self.config.tick_myr);
                        let exp_tick = tick.saturating_add(l_ticks);
                        self.spacefaring_ticks.insert(star_idx, tick);
                        self.spacefaring_expiries.insert(star_idx, exp_tick);
                        if exp_tick < u16::MAX {
                            self.spacefaring_expiry_buckets
                                .entry(exp_tick)
                                .or_default()
                                .push(star_idx);
                        }
                        self.sectors[sid as usize].active_donors.push(star_idx);

                        self.counters.active_spacefaring_stars += 1;
                        self.counters.cumulative_spacefaring_stars += 1;
                    }
                }
            }
        }

        sterilizations
    }

    /// Step 5: Spatial sector neighborhood panspermia propagation from active spacefaring donors.
    fn process_panspermia(&mut self, tick: u16) {
        let p_cfg = &self.config.panspermia;
        if p_cfg.max_reach_ly <= 0.0 || p_cfg.max_targets_per_donor_per_tick == 0 {
            return;
        }

        // Gather sectors that currently have active spacefaring donors
        let donor_sector_ids: Vec<u16> = self
            .active_sector_ids
            .iter()
            .copied()
            .filter(|&sid| !self.sectors[sid as usize].active_donors.is_empty())
            .collect();

        if donor_sector_ids.is_empty() {
            return;
        }

        let cell_xy = (2.0 * self.config.galaxy.disk_radius_ly) / (GRID_X as f32);
        let cell_z = (2.0 * self.config.galaxy.vertical_half_height_ly) / (GRID_Z as f32);

        let seed = self.seed;
        let config = &self.config;
        let stars_ref = &self.stars;
        let sectors_ref = &self.sectors;
        let sf_ticks = &self.spacefaring_ticks;
        let sf_expiries = &self.spacefaring_expiries;
        let ster_ticks = &self.sterilization_ticks;

        // Parallel candidate evaluation across donor sectors: (target_idx, donor_idx, donor_star_id)
        #[cfg(not(target_arch = "wasm32"))]
        let donor_sector_iter = donor_sector_ids.par_iter();
        #[cfg(target_arch = "wasm32")]
        let donor_sector_iter = donor_sector_ids.iter();

        let mut seeding_hits: Vec<(u32, u32, u64)> = donor_sector_iter
            .flat_map(|&donor_sid| {
                let sec = &sectors_ref[donor_sid as usize];
                let mut local_hits: Vec<(u32, u32, u64)> = Vec::new();

                for &donor_idx in &sec.active_donors {
                    let donor_rec = stars_ref[donor_idx as usize];
                    if !donor_rec.is_alive_at(tick) || !donor_rec.is_spacefaring() {
                        continue;
                    }
                    let Some(&sf_tick) = sf_ticks.get(&donor_idx) else {
                        continue;
                    };
                    if let Some(&exp_tick) = sf_expiries.get(&donor_idx) {
                        if tick >= exp_tick {
                            continue;
                        }
                    }
                    let active_age = tick.saturating_sub(sf_tick);

                    // Physical wavefront reach: min(max_reach, elapsed_years * speed_c)
                    // (1 year * c = 1 light-year; at least 1 tick of minimum probe travel)
                    let travel_ticks = active_age.max(1) as f32;
                    let wavefront_ly = travel_ticks * config.tick_myr * 1_000_000.0 * p_cfg.speed_c;
                    let reach_ly = p_cfg.max_reach_ly.min(wavefront_ly);
                    if reach_ly <= 0.0 {
                        continue;
                    }
                    let reach_sq = reach_ly * reach_ly;

                    let donor_pos =
                        derive_star_position_by_id(seed, donor_rec.star_id, &config.galaxy);
                    let donor_solvents = donor_rec.solvent_flags();
                    let donor_coord = donor_rec.star_id.sector_coord();

                    let rx = (reach_ly / cell_xy).ceil() as i32;
                    let ry = rx;
                    let rz = (reach_ly / cell_z).ceil() as i32;

                    let x_lo = (donor_coord.x as i32 - rx).max(0) as u8;
                    let x_hi = (donor_coord.x as i32 + rx).min((GRID_X - 1) as i32) as u8;
                    let y_lo = (donor_coord.y as i32 - ry).max(0) as u8;
                    let y_hi = (donor_coord.y as i32 + ry).min((GRID_Y - 1) as i32) as u8;
                    let z_lo = (donor_coord.z as i32 - rz).max(0) as u8;
                    let z_hi = (donor_coord.z as i32 + rz).min((GRID_Z - 1) as i32) as u8;

                    // Collect non-empty neighbor sectors inside bounding box
                    let mut candidate_sectors: Vec<u16> = Vec::new();
                    for nz in z_lo..=z_hi {
                        for ny in y_lo..=y_hi {
                            for nx in x_lo..=x_hi {
                                let nsid = SectorCoord::new(nx, ny, nz).to_id().0;
                                if !sectors_ref[nsid as usize].habitable_stars.is_empty() {
                                    candidate_sectors.push(nsid);
                                }
                            }
                        }
                    }

                    if candidate_sectors.is_empty() {
                        continue;
                    }

                    let key = hash_u64_pair(tick as u64, donor_rec.star_id.0);
                    let mut rng = DetRng::for_domain(seed, DOMAIN_PANSPERMIA, key);

                    let probes = p_cfg.max_targets_per_donor_per_tick as usize;
                    for _ in 0..probes {
                        let pick_s = candidate_sectors[rng.random_range(0..candidate_sectors.len())];
                        let target_list = &sectors_ref[pick_s as usize].habitable_stars;
                        let target_idx = target_list[rng.random_range(0..target_list.len())];
                        if target_idx == donor_idx {
                            continue;
                        }

                        let target_rec = stars_ref[target_idx as usize];
                        if !target_rec.is_alive_at(tick) || target_rec.is_spacefaring() {
                            continue;
                        }

                        // Check target biosphere eligibility
                        let mut target_origin = target_rec.origin_type();
                        if target_rec.was_sterilized() {
                            if let Some(&st) = ster_ticks.get(&target_idx) {
                                if let Some(ot) = target_rec.origin_tick() {
                                    if st >= ot {
                                        target_origin = OriginType::None;
                                        if !config.hazards.allow_recolonization {
                                            continue;
                                        }
                                    }
                                }
                            }
                        }

                        let can_seed = match target_origin {
                            OriginType::None => true,
                            OriginType::Abiogenesis => p_cfg.allow_overwrite_primitive,
                            OriginType::Panspermia => false,
                        };
                        if !can_seed {
                            continue;
                        }

                        // Exact 3D Euclidean distance check via zero-stored-coordinate hashing
                        let target_pos =
                            derive_star_position_by_id(seed, target_rec.star_id, &config.galaxy);
                        let dx = target_pos[0] - donor_pos[0];
                        let dy = target_pos[1] - donor_pos[1];
                        let dz = target_pos[2] - donor_pos[2];
                        let dist_sq = dx * dx + dy * dy + dz * dz;
                        if dist_sq > reach_sq {
                            continue;
                        }

                        // Distance falloff + solvent affinity
                        let dist_frac = (dist_sq.sqrt() / reach_ly).clamp(0.0, 1.0);
                        let dist_weight = 1.0 - 0.65 * dist_frac;
                        let target_solvents = target_rec.solvent_flags();
                        let affinity =
                            best_solvent_weight(target_solvents, p_cfg.target_solvent_affinity);
                        let shared_bonus = if donor_solvents.intersects(target_solvents) {
                            p_cfg.shared_solvent_bonus
                        } else {
                            1.0
                        };

                        let p_seed = (p_cfg.seeding_probability_per_target
                            * dist_weight
                            * affinity
                            * shared_bonus)
                            .clamp(0.0, 0.99);

                        if rng.next_f32() < p_seed {
                            local_hits.push((target_idx, donor_idx, donor_rec.star_id.0));
                        }
                    }
                }

                local_hits
            })
            .collect();

        if seeding_hits.is_empty() {
            return;
        }

        let allow_overwrite = self.config.panspermia.allow_overwrite_primitive;

        // Deterministic deduplication by target star index so parallel threads never affect outcome
        seeding_hits.sort_unstable_by_key(|&(target_idx, _donor_idx, donor_id)| (target_idx, donor_id));
        let mut last_target: Option<u32> = None;

        for (target_idx, donor_idx, _donor_id) in seeding_hits {
            if last_target == Some(target_idx) {
                continue;
            }
            last_target = Some(target_idx);

            let prev_origin = self.star_origin_at(target_idx as usize, tick);
            let solvents = self.stars[target_idx as usize].solvent_flags();

            match prev_origin {
                OriginType::None => {
                    self.stars[target_idx as usize].set_origin(OriginType::Panspermia, tick);
                    self.sterilization_ticks.remove(&target_idx);
                    self.counters.active_panspermia_stars += 1;
                    self.counters.cumulative_panspermia_stars += 1;
                    self.increment_solvent_biospheres(solvents);

                    let link = PanspermiaLink {
                        donor_index: donor_idx,
                        target_index: target_idx,
                        tick,
                    };
                    self.panspermia_links.push(link);
                    self.seeded_by.insert(target_idx, link);
                }
                OriginType::Abiogenesis if allow_overwrite => {
                    self.counters.active_abiogenesis_stars =
                        self.counters.active_abiogenesis_stars.saturating_sub(1);
                    self.stars[target_idx as usize].set_origin(OriginType::Panspermia, tick);
                    self.counters.active_panspermia_stars += 1;
                    self.counters.cumulative_panspermia_stars += 1;

                    let link = PanspermiaLink {
                        donor_index: donor_idx,
                        target_index: target_idx,
                        tick,
                    };
                    self.panspermia_links.push(link);
                    self.seeded_by.insert(target_idx, link);
                }
                _ => {}
            }
        }
    }

    fn increment_solvent_biospheres(&mut self, flags: SolventFlags) {
        if flags.has_water() {
            self.counters.solvent_biosphere_counts[0] += 1;
        }
        if flags.has_methane() {
            self.counters.solvent_biosphere_counts[1] += 1;
        }
        if flags.has_subsurface() {
            self.counters.solvent_biosphere_counts[2] += 1;
        }
    }

    fn decrement_active_biosphere(&mut self, origin: OriginType, flags: SolventFlags) {
        match origin {
            OriginType::Abiogenesis => {
                self.counters.active_abiogenesis_stars =
                    self.counters.active_abiogenesis_stars.saturating_sub(1);
            }
            OriginType::Panspermia => {
                self.counters.active_panspermia_stars =
                    self.counters.active_panspermia_stars.saturating_sub(1);
            }
            OriginType::None => return,
        }
        if flags.has_water() {
            self.counters.solvent_biosphere_counts[0] =
                self.counters.solvent_biosphere_counts[0].saturating_sub(1);
        }
        if flags.has_methane() {
            self.counters.solvent_biosphere_counts[1] =
                self.counters.solvent_biosphere_counts[1].saturating_sub(1);
        }
        if flags.has_subsurface() {
            self.counters.solvent_biosphere_counts[2] =
                self.counters.solvent_biosphere_counts[2].saturating_sub(1);
        }
    }

    fn build_epoch_summary(
        &self,
        tick: u16,
        born_this_tick: u64,
        died_this_tick: u64,
        supernovae_this_tick: u64,
        sterilizations_this_tick: u64,
    ) -> EpochSummary {
        // Density-weighted mean galactic metallicity
        let mut z_sum = 0.0f64;
        let mut w_sum = 0.0f64;
        for &sid in &self.active_sector_ids {
            let sec = &self.sectors[sid as usize];
            z_sum += (sec.metallicity as f64) * (sec.density_weight as f64);
            w_sum += sec.density_weight as f64;
        }
        let mean_metallicity = if w_sum > 0.0 {
            (z_sum / w_sum) as f32
        } else {
            self.config.metallicity.initial_metallicity
        };

        EpochSummary {
            tick,
            time_gyr: self.tick_to_gyr(tick),
            total_stars_born: self.stars.len() as u64,
            living_stars: self.counters.living_stars,
            dead_stars: self.counters.dead_stars,
            stars_born_this_tick: born_this_tick,
            stars_died_this_tick: died_this_tick,
            supernovae_this_tick,
            mean_metallicity,
            planetary_living_stars: self.counters.planetary_living_stars,
            habitable_living_stars: self.counters.habitable_living_stars,
            active_abiogenesis_stars: self.counters.active_abiogenesis_stars,
            active_panspermia_stars: self.counters.active_panspermia_stars,
            cumulative_abiogenesis_stars: self.counters.cumulative_abiogenesis_stars,
            cumulative_panspermia_stars: self.counters.cumulative_panspermia_stars,
            active_spacefaring_stars: self.counters.active_spacefaring_stars,
            cumulative_spacefaring_stars: self.counters.cumulative_spacefaring_stars,
            sterilizations_this_tick,
            solvent_biosphere_counts: self.counters.solvent_biosphere_counts,
            spectral_living_counts: self.counters.spectral_living_counts,
        }
    }
}

/// Returns the strongest applicable solvent weight among the present solvent flags.
#[inline]
fn best_solvent_weight(flags: SolventFlags, weights: [f32; 3]) -> f32 {
    let mut best = 0.0f32;
    if flags.has_water() {
        best = best.max(weights[0]);
    }
    if flags.has_methane() {
        best = best.max(weights[1]);
    }
    if flags.has_subsurface() {
        best = best.max(weights[2]);
    }
    best
}
