//! Non-destructive backward-scrubbable glossary query engine and galactic map marker sampler.

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::ids::{GalacticRegion, SectorCoord, StarId};
use crate::record::{OriginType, SolventFlags, SpectralClass, StarRecord};
use crate::rng::derive_star_position_by_id;
use crate::simulation::SimulationState;

/// Coarse biosphere presence filter for glossary queries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LifeFilter {
    #[default]
    Any,
    HasLife,
    NoLife,
}

/// Ordering applied to living-star glossary query results.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum GlossarySort {
    /// Deterministic birth/index order (fastest O(N) path with zero sorting).
    #[default]
    Default,
    /// Living biospheres first, sorted by ascending `origin_tick` (surfaces the earliest spark!).
    EarliestLife,
    /// Descending `planet_count_bucket`.
    MostPlanets,
    /// Ascending `birth_tick` (oldest living stars first).
    Oldest,
    /// Descending `metallicity_bucket` (most metal-rich stars first).
    RichestZ,
}

/// Composable query over all stars alive at a scrubbed `view_tick`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GlossaryQuery {
    /// Bitmask of allowed spectral classes (`SpectralClass::bit()`, default `0x7F` = all).
    pub spectral_mask: u8,
    /// Minimum metallicity bucket (`0..=7`), inclusive.
    pub metallicity_min: Option<u8>,
    /// Maximum metallicity bucket (`0..=7`), inclusive.
    pub metallicity_max: Option<u8>,
    /// Minimum planet-count bucket (`0..=7`: 0=none, 1=1+, 2=2+, 3=4+, 4=6+, 5=8+).
    pub min_planet_bucket: Option<u8>,
    /// Filter by presence or absence of an active biosphere at `view_tick`.
    pub life_status: LifeFilter,
    /// Required solvent medium(s); empty means no solvent filter.
    pub solvent_mask: SolventFlags,
    /// When true and `solvent_mask` is non-empty, requires ALL bits in `solvent_mask`
    /// instead of ANY matching bit.
    pub require_all_solvents: bool,
    /// Filter by exact biosphere provenance at `view_tick` (`Abiogenesis`, `Panspermia`, `None`).
    pub origin: Option<OriginType>,
    /// Filter by spacefaring status at `view_tick`.
    pub spacefaring: Option<bool>,
    /// When true, restricts to stars that suffered a supernova sterilization event on or before `view_tick`.
    pub sterilized_only: bool,
    /// Restrict to a specific 3D sector cell.
    pub sector: Option<SectorCoord>,
    /// Restrict to a structural galactic region (Bulge, SpiralArm(i), InterArm, Halo).
    pub region: Option<GalacticRegion>,
    /// When true, matches stars in ANY spiral arm (`GalacticRegion::SpiralArm(_)`).
    pub any_spiral_arm: bool,
    /// Result ordering mode.
    pub sort: GlossarySort,
    /// Pagination offset into matching stars.
    pub offset: usize,
    /// Maximum entries returned in `GlossaryResult::entries`.
    pub limit: usize,
}

impl Default for GlossaryQuery {
    fn default() -> Self {
        Self {
            spectral_mask: 0x7F,
            metallicity_min: None,
            metallicity_max: None,
            min_planet_bucket: None,
            life_status: LifeFilter::Any,
            solvent_mask: SolventFlags::NONE,
            require_all_solvents: false,
            origin: None,
            spacefaring: None,
            sterilized_only: false,
            sector: None,
            region: None,
            any_spiral_arm: false,
            sort: GlossarySort::Default,
            offset: 0,
            limit: 200,
        }
    }
}

impl GlossaryQuery {
    /// Returns true if any filter criterion narrows the default "all living stars" view.
    pub fn has_active_filters(&self) -> bool {
        (self.spectral_mask & 0x7F) != 0x7F
            || self.metallicity_min.is_some()
            || self.metallicity_max.is_some()
            || self.min_planet_bucket.is_some()
            || !matches!(self.life_status, LifeFilter::Any)
            || !self.solvent_mask.is_empty()
            || self.origin.is_some()
            || self.spacefaring.is_some()
            || self.sterilized_only
            || self.sector.is_some()
            || self.region.is_some()
            || self.any_spiral_arm
    }
}

/// Single living star returned by a glossary query at `view_tick`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GlossaryEntry {
    pub star_index: u32,
    pub star_id: StarId,
    pub position_ly: [f32; 3],
    pub spectral_class: SpectralClass,
    pub metallicity_bucket: u8,
    pub planet_count_bucket: u8,
    pub birth_tick: u16,
    pub age_gyr: f32,
    pub solvent_flags: SolventFlags,
    pub origin_at_tick: OriginType,
    pub origin_tick: Option<u16>,
    pub is_spacefaring_at_tick: bool,
    pub region: GalacticRegion,
}

/// Paginated result of a glossary query at `view_tick`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GlossaryResult {
    pub view_tick: u16,
    pub total_matches: usize,
    pub entries: Vec<GlossaryEntry>,
}

/// Lightweight marker payload for rendering filtered star overlays on the galactic map.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GalacticMapMarker {
    pub star_index: u32,
    pub star_id: StarId,
    pub position_ly: [f32; 3],
    pub spectral_class: SpectralClass,
    pub origin_at_tick: OriginType,
    pub is_spacefaring_at_tick: bool,
}

#[inline]
fn matches_query(
    sim: &SimulationState,
    star_idx: usize,
    rec: &StarRecord,
    view_tick: u16,
    q: &GlossaryQuery,
) -> Option<(OriginType, bool, GalacticRegion)> {
    // 1. Living at view_tick (cheap branch first)
    if !rec.is_alive_at(view_tick) {
        return None;
    }

    // 2. Spectral class bitmask
    if (q.spectral_mask & rec.spectral_class().bit()) == 0 {
        return None;
    }

    // 3. Metallicity tier & planet count bounds
    let z_bucket = rec.metallicity_bucket();
    if let Some(min_z) = q.metallicity_min {
        if z_bucket < min_z {
            return None;
        }
    }
    if let Some(max_z) = q.metallicity_max {
        if z_bucket > max_z {
            return None;
        }
    }
    if let Some(min_p) = q.min_planet_bucket {
        if rec.planet_count_bucket() < min_p {
            return None;
        }
    }

    // 4. Solvent filter
    if !q.solvent_mask.is_empty() {
        let sf = rec.solvent_flags();
        let ok = if q.require_all_solvents {
            sf.contains(q.solvent_mask)
        } else {
            sf.intersects(q.solvent_mask)
        };
        if !ok {
            return None;
        }
    }

    // 5. Sector / Region spatial filter
    if let Some(target_sec) = q.sector {
        if rec.star_id.sector_coord() != target_sec {
            return None;
        }
    }
    let region = sim.sectors()[rec.star_id.sector_id().index()].region;
    if q.any_spiral_arm {
        if !matches!(region, GalacticRegion::SpiralArm(_)) {
            return None;
        }
    } else if let Some(target_reg) = q.region {
        if region != target_reg {
            return None;
        }
    }

    // 6. Time-accurate biosphere & spacefaring state at view_tick
    let origin_at_tick = sim.star_origin_at(star_idx, view_tick);
    match q.life_status {
        LifeFilter::Any => {}
        LifeFilter::HasLife => {
            if matches!(origin_at_tick, OriginType::None) {
                return None;
            }
        }
        LifeFilter::NoLife => {
            if !matches!(origin_at_tick, OriginType::None) {
                return None;
            }
        }
    }

    if let Some(want_origin) = q.origin {
        if origin_at_tick != want_origin {
            return None;
        }
    }

    let is_sf_at_tick = sim.star_is_spacefaring_at(star_idx, view_tick);
    if let Some(want_sf) = q.spacefaring {
        if is_sf_at_tick != want_sf {
            return None;
        }
    }

    if q.sterilized_only && !sim.star_was_sterilized_at(star_idx, view_tick) {
        return None;
    }

    Some((origin_at_tick, is_sf_at_tick, region))
}

fn build_entry(
    sim: &SimulationState,
    star_idx: usize,
    rec: &StarRecord,
    view_tick: u16,
    origin_at_tick: OriginType,
    is_spacefaring_at_tick: bool,
    region: GalacticRegion,
) -> GlossaryEntry {
    let pos = derive_star_position_by_id(sim.seed(), rec.star_id, &sim.config().galaxy);
    let age_ticks = view_tick.saturating_sub(rec.birth_tick);
    let age_gyr = (age_ticks as f32) * sim.config().tick_myr * 0.001;
    let origin_tick = if matches!(origin_at_tick, OriginType::None) {
        None
    } else {
        rec.origin_tick()
    };
    GlossaryEntry {
        star_index: star_idx as u32,
        star_id: rec.star_id,
        position_ly: pos,
        spectral_class: rec.spectral_class(),
        metallicity_bucket: rec.metallicity_bucket(),
        planet_count_bucket: rec.planet_count_bucket(),
        birth_tick: rec.birth_tick,
        age_gyr,
        solvent_flags: rec.solvent_flags(),
        origin_at_tick,
        origin_tick,
        is_spacefaring_at_tick,
        region,
    }
}

/// Filters all stars alive at `view_tick` against `query` without mutating or losing
/// future simulation history.
///
/// Returns an empty result if `view_tick > sim.generated_max_tick()`.
pub fn filter_glossary(
    sim: &SimulationState,
    view_tick: u16,
    query: &GlossaryQuery,
) -> GlossaryResult {
    if view_tick > sim.generated_max_tick() {
        return GlossaryResult {
            view_tick,
            total_matches: 0,
            entries: Vec::new(),
        };
    }

    let stars = sim.stars();
    let end = query.offset.saturating_add(query.limit);

    // When a custom sort order is requested, collect all matches, sort deterministically, then slice
    if !matches!(query.sort, GlossarySort::Default) {
        let mut matched: Vec<(usize, OriginType, bool, GalacticRegion)> = {
            #[cfg(not(target_arch = "wasm32"))]
            let use_par = stars.len() >= 100_000;
            #[cfg(target_arch = "wasm32")]
            let use_par = false;

            #[cfg(not(target_arch = "wasm32"))]
            if use_par {
                const CHUNK_SIZE: usize = 32_768;
                stars
                    .par_chunks(CHUNK_SIZE)
                    .enumerate()
                    .flat_map(|(chunk_idx, slice)| {
                        let base = chunk_idx * CHUNK_SIZE;
                        let mut local = Vec::new();
                        for (i, rec) in slice.iter().enumerate() {
                            let star_idx = base + i;
                            if let Some((orig, sf, reg)) =
                                matches_query(sim, star_idx, rec, view_tick, query)
                            {
                                local.push((star_idx, orig, sf, reg));
                            }
                        }
                        local
                    })
                    .collect()
            } else {
                let mut local = Vec::new();
                for (star_idx, rec) in stars.iter().enumerate() {
                    if let Some((orig, sf, reg)) =
                        matches_query(sim, star_idx, rec, view_tick, query)
                    {
                        local.push((star_idx, orig, sf, reg));
                    }
                }
                local
            }

            #[cfg(target_arch = "wasm32")]
            {
                let _ = use_par;
                let mut local = Vec::new();
                for (star_idx, rec) in stars.iter().enumerate() {
                    if let Some((orig, sf, reg)) =
                        matches_query(sim, star_idx, rec, view_tick, query)
                    {
                        local.push((star_idx, orig, sf, reg));
                    }
                }
                local
            }
        };

        let total_matches = matched.len();
        match query.sort {
            GlossarySort::Default => {}
            GlossarySort::EarliestLife => {
                matched.sort_unstable_by_key(|&(idx, orig, _, _)| {
                    let has_life_rank = if matches!(orig, OriginType::None) { 1u8 } else { 0u8 };
                    let o_tick = if has_life_rank == 0 {
                        stars[idx].origin_tick().unwrap_or(u16::MAX)
                    } else {
                        u16::MAX
                    };
                    (has_life_rank, o_tick, idx)
                });
            }
            GlossarySort::MostPlanets => {
                matched.sort_unstable_by_key(|&(idx, _, _, _)| {
                    (std::cmp::Reverse(stars[idx].planet_count_bucket()), idx)
                });
            }
            GlossarySort::Oldest => {
                matched.sort_unstable_by_key(|&(idx, _, _, _)| (stars[idx].birth_tick, idx));
            }
            GlossarySort::RichestZ => {
                matched.sort_unstable_by_key(|&(idx, _, _, _)| {
                    (std::cmp::Reverse(stars[idx].metallicity_bucket()), idx)
                });
            }
        }

        let start = query.offset.min(total_matches);
        let stop = end.min(total_matches);
        let entries = matched[start..stop]
            .iter()
            .map(|&(star_idx, orig, sf, reg)| {
                build_entry(sim, star_idx, &stars[star_idx], view_tick, orig, sf, reg)
            })
            .collect();

        return GlossaryResult {
            view_tick,
            total_matches,
            entries,
        };
    }

    // Parallel chunked scan for large galaxies (>= 100k stars), preserving deterministic order
    #[cfg(not(target_arch = "wasm32"))]
    if stars.len() >= 100_000 {
        const CHUNK_SIZE: usize = 32_768;
        let chunk_matches: Vec<Vec<(usize, OriginType, bool, GalacticRegion)>> = stars
            .par_chunks(CHUNK_SIZE)
            .enumerate()
            .map(|(chunk_idx, slice)| {
                let base = chunk_idx * CHUNK_SIZE;
                let mut local = Vec::new();
                for (i, rec) in slice.iter().enumerate() {
                    let star_idx = base + i;
                    if let Some((orig, sf, reg)) = matches_query(sim, star_idx, rec, view_tick, query)
                    {
                        local.push((star_idx, orig, sf, reg));
                    }
                }
                local
            })
            .collect();

        let total_matches: usize = chunk_matches.iter().map(Vec::len).sum();
        let mut entries = Vec::with_capacity(query.limit.min(total_matches.saturating_sub(query.offset)));

        let mut seen = 0usize;
        'outer: for chunk in chunk_matches {
            let chunk_len = chunk.len();
            if seen + chunk_len <= query.offset {
                seen += chunk_len;
                continue;
            }
            for (star_idx, orig, sf, reg) in chunk {
                if seen >= query.offset && seen < end {
                    entries.push(build_entry(
                        sim,
                        star_idx,
                        &stars[star_idx],
                        view_tick,
                        orig,
                        sf,
                        reg,
                    ));
                }
                seen += 1;
                if seen >= end {
                    break 'outer;
                }
            }
        }

        return GlossaryResult {
            view_tick,
            total_matches,
            entries,
        };
    }

    // Fast sequential scan for smaller runs
    let mut total_matches = 0usize;
    let mut entries = Vec::with_capacity(query.limit.min(256));

    for (star_idx, rec) in stars.iter().enumerate() {
        if let Some((orig, sf, reg)) = matches_query(sim, star_idx, rec, view_tick, query) {
            if total_matches >= query.offset && total_matches < end {
                entries.push(build_entry(sim, star_idx, rec, view_tick, orig, sf, reg));
            }
            total_matches += 1;
        }
    }

    GlossaryResult {
        view_tick,
        total_matches,
        entries,
    }
}

/// Samples up to `max_markers` evenly strided markers matching `query` at `view_tick`
/// for plotting over the static galactic background map.
pub fn sample_map_markers(
    sim: &SimulationState,
    view_tick: u16,
    query: &GlossaryQuery,
    max_markers: usize,
) -> (usize, Vec<GalacticMapMarker>) {
    if view_tick > sim.generated_max_tick() || max_markers == 0 {
        return (0, Vec::new());
    }

    let stars = sim.stars();
    #[cfg(not(target_arch = "wasm32"))]
    let matched: Vec<(usize, OriginType, bool)> = if stars.len() >= 100_000 {
        const CHUNK_SIZE: usize = 32_768;
        stars
            .par_chunks(CHUNK_SIZE)
            .enumerate()
            .flat_map(|(chunk_idx, slice)| {
                let base = chunk_idx * CHUNK_SIZE;
                let mut local = Vec::new();
                for (i, rec) in slice.iter().enumerate() {
                    let star_idx = base + i;
                    if let Some((orig, sf, _)) = matches_query(sim, star_idx, rec, view_tick, query) {
                        local.push((star_idx, orig, sf));
                    }
                }
                local
            })
            .collect()
    } else {
        let mut out = Vec::new();
        for (star_idx, rec) in stars.iter().enumerate() {
            if let Some((orig, sf, _)) = matches_query(sim, star_idx, rec, view_tick, query) {
                out.push((star_idx, orig, sf));
            }
        }
        out
    };
    #[cfg(target_arch = "wasm32")]
    let matched: Vec<(usize, OriginType, bool)> = {
        let mut out = Vec::new();
        for (star_idx, rec) in stars.iter().enumerate() {
            if let Some((orig, sf, _)) = matches_query(sim, star_idx, rec, view_tick, query) {
                out.push((star_idx, orig, sf));
            }
        }
        out
    };

    let total = matched.len();
    if total == 0 {
        return (0, Vec::new());
    }

    let stride = (total / max_markers).max(1);
    let mut markers = Vec::with_capacity(max_markers.min(total));
    for &(star_idx, orig, sf) in matched.iter().step_by(stride).take(max_markers) {
        let rec = &stars[star_idx];
        markers.push(GalacticMapMarker {
            star_index: star_idx as u32,
            star_id: rec.star_id,
            position_ly: derive_star_position_by_id(sim.seed(), rec.star_id, &sim.config().galaxy),
            spectral_class: rec.spectral_class(),
            origin_at_tick: orig,
            is_spacefaring_at_tick: sf,
        });
    }

    (total, markers)
}
