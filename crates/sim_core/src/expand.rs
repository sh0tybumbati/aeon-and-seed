//! On-demand single-system materializer (`expand_system`) feeding both the
//! Representative Lineup view and the True-Scale Floating-Origin view.

use serde::{Deserialize, Serialize};

use crate::astro::{
    ElementalComposition, SOLAR_RADIUS_KM, blackbody_rgb, derive_star_physics,
};
use crate::config::SimConfig;
use crate::ids::{GalacticRegion, GalaxySeed, StarId};
use crate::planets::{
    DetailedPlanet, HabitableZoneBands, apply_luminosity_migration, generate_detailed_planets,
};
use crate::record::{OriginType, RemnantKind, SpectralClass};
use crate::rng::{derive_star_position_by_id, sector_density_and_region};
use crate::simulation::SimulationState;

/// Lifecycle status of the host star at the inspected `view_tick`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LifecycleStage {
    MainSequence,
    RedGiant,
    Remnant(RemnantKind),
}

/// Complete host star telemetry materialized on demand.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DetailedStar {
    pub star_id: StarId,
    pub designation: String,
    pub position_ly: [f32; 3],
    pub region: GalacticRegion,
    pub mass_solar: f32,
    pub luminosity_solar: f32,
    pub radius_solar: f32,
    pub radius_km: f64,
    pub effective_temp_k: f32,
    pub spectral_class: SpectralClass,
    pub spectral_subtype: u8,
    pub spectral_label: String,
    pub rgb_color: [f32; 3],
    pub composition: ElementalComposition,
    pub birth_tick: Option<u16>,
    pub death_tick: Option<u16>,
    pub age_gyr: f32,
    pub lifetime_gyr: f32,
    pub lifecycle: LifecycleStage,
}

/// Provenance details when a star system's biosphere originated via deliberate panspermia.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PanspermiaDonorInfo {
    pub donor_index: u32,
    pub donor_star_id: StarId,
    pub donor_designation: String,
    pub seeded_tick: u16,
    pub seeded_gyr: f32,
    pub distance_ly: f32,
}

/// Complete planetary system materialized on demand for a singled-out star.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DetailedSystem {
    pub view_tick: u16,
    pub star: DetailedStar,
    pub habitable_zones: HabitableZoneBands,
    pub planets: Vec<DetailedPlanet>,
    pub origin_at_tick: OriginType,
    pub origin_tick: Option<u16>,
    pub is_spacefaring_at_tick: bool,
    pub spacefaring_tick: Option<u16>,
    pub panspermia_donor: Option<PanspermiaDonorInfo>,
    pub seeded_children_count: usize,
}

/// Builds a human-readable catalog designation from a star's packed sector and local index.
pub fn format_star_designation(star_id: StarId) -> String {
    let c = star_id.sector_coord();
    format!(
        "AS-{:02}{:02}{:02}-{:04}",
        c.x,
        c.y,
        c.z,
        star_id.local_index()
    )
}

/// Stateless on-demand system materializer matching `expand_system(seed, star_id, tick)`.
///
/// Reconstructs the exact star physics, 3D galactic coordinates, elemental composition,
/// Goldilocks bands, and planetary roster solely from `(seed, star_id, view_tick, config)`.
/// When full live biosphere provenance is needed, prefer [`expand_system_from_sim`].
pub fn expand_system(
    seed: GalaxySeed,
    star_id: StarId,
    view_tick: u16,
    config: &SimConfig,
) -> DetailedSystem {
    let physics = derive_star_physics(seed, star_id, config.tick_myr);
    let position_ly = derive_star_position_by_id(seed, star_id, &config.galaxy);
    let (_, region) = sector_density_and_region(star_id.sector_id(), &config.galaxy);
    let composition = ElementalComposition::from_metallicity_solar(star_id.birth_metallicity());
    let habitable_zones =
        HabitableZoneBands::from_luminosity(physics.luminosity_solar, &config.solvents);
    let planets =
        generate_detailed_planets(seed, star_id, &physics, config, OriginType::None, false);

    let age_gyr = (view_tick as f32) * config.tick_myr * 0.001;
    let spectral_label = format!("{}{}V", physics.spectral_class.letter(), physics.spectral_subtype);

    DetailedSystem {
        view_tick,
        star: DetailedStar {
            star_id,
            designation: format_star_designation(star_id),
            position_ly,
            region,
            mass_solar: physics.mass_solar,
            luminosity_solar: physics.luminosity_solar,
            radius_solar: physics.radius_solar,
            radius_km: (physics.radius_solar as f64) * SOLAR_RADIUS_KM,
            effective_temp_k: physics.effective_temp_k,
            spectral_class: physics.spectral_class,
            spectral_subtype: physics.spectral_subtype,
            spectral_label,
            rgb_color: physics.rgb_color,
            composition,
            birth_tick: None,
            death_tick: None,
            age_gyr,
            lifetime_gyr: physics.lifetime_gyr,
            lifecycle: LifecycleStage::MainSequence,
        },
        habitable_zones,
        planets,
        origin_at_tick: OriginType::None,
        origin_tick: None,
        is_spacefaring_at_tick: false,
        spacefaring_tick: None,
        panspermia_donor: None,
        seeded_children_count: 0,
    }
}

/// Materializes a `DetailedSystem` enriched with the live simulation state (exact age,
/// main-sequence vs. remnant stage, biosphere provenance, and spacefaring state) at `view_tick`.
pub fn expand_system_from_sim(
    sim: &SimulationState,
    star_index: usize,
    view_tick: u16,
) -> Option<DetailedSystem> {
    let rec = sim.stars().get(star_index)?;
    let config = sim.config();
    let seed = sim.seed();

    let physics = derive_star_physics(seed, rec.star_id, config.tick_myr);
    let position_ly = derive_star_position_by_id(seed, rec.star_id, &config.galaxy);
    let region = sim.sectors()[rec.star_id.sector_id().index()].region;
    let composition = ElementalComposition::from_metallicity_solar(rec.star_id.birth_metallicity());

    let origin_at_tick = sim.star_origin_at(star_index, view_tick);
    let is_spacefaring_at_tick = sim.star_is_spacefaring_at(star_index, view_tick);
    let origin_tick = if matches!(origin_at_tick, OriginType::None) {
        None
    } else {
        rec.origin_tick()
    };
    let spacefaring_tick = if is_spacefaring_at_tick {
        sim.spacefaring_tick_of(star_index)
    } else {
        None
    };

    let panspermia_donor = sim.donor_of(star_index, view_tick).and_then(|link| {
        let donor_rec = sim.stars().get(link.donor_index as usize)?;
        let donor_pos = derive_star_position_by_id(seed, donor_rec.star_id, &config.galaxy);
        let dx = position_ly[0] - donor_pos[0];
        let dy = position_ly[1] - donor_pos[1];
        let dz = position_ly[2] - donor_pos[2];
        let distance_ly = (dx * dx + dy * dy + dz * dz).sqrt();
        Some(PanspermiaDonorInfo {
            donor_index: link.donor_index,
            donor_star_id: donor_rec.star_id,
            donor_designation: format_star_designation(donor_rec.star_id),
            seeded_tick: link.tick,
            seeded_gyr: sim.tick_to_gyr(link.tick),
            distance_ly,
        })
    });
    let seeded_children_count = sim.seeded_children_count(star_index, view_tick);

    let age_ticks = view_tick.saturating_sub(rec.birth_tick);
    let age_gyr = (age_ticks as f32) * config.tick_myr * 0.001;

    let (lifecycle, eff_lum, eff_radius_solar, eff_temp, spectral_label, rgb_color) =
        if view_tick >= rec.death_tick {
            let rem = physics.remnant_kind;
            match rem {
                RemnantKind::WhiteDwarf => (
                    LifecycleStage::Remnant(rem),
                    0.002,
                    0.012,
                    12_000.0,
                    "WD".to_string(),
                    [0.82, 0.89, 1.0],
                ),
                RemnantKind::NeutronStar => (
                    LifecycleStage::Remnant(rem),
                    0.0005,
                    0.000_015,
                    60_000.0,
                    "NS".to_string(),
                    [0.65, 0.80, 1.0],
                ),
                RemnantKind::BlackHole => (
                    LifecycleStage::Remnant(rem),
                    0.0,
                    0.000_04,
                    0.0,
                    "BH".to_string(),
                    [0.12, 0.08, 0.18],
                ),
            }
        } else {
            let life_ticks = rec.death_tick.saturating_sub(rec.birth_tick).max(1) as f32;
            let age_frac = (age_ticks as f32) / life_ticks;
            let is_rgb = rec.death_tick < u16::MAX
                && physics.mass_solar >= 0.50
                && physics.mass_solar < 8.0
                && age_frac >= 0.90;

            if is_rgb {
                let p = ((age_frac - 0.90) / 0.10).clamp(0.0, 1.0);
                let lum_rgb = physics.luminosity_solar * (1.0 + 38.0 * p * p);
                let rad_rgb = physics.radius_solar * (1.0 + 18.0 * p * p);
                let temp_rgb =
                    physics.effective_temp_k + (3_400.0 - physics.effective_temp_k) * (p * 0.85);
                let rgb_label = if temp_rgb < 3_900.0 {
                    "M1III".to_string()
                } else {
                    "K3III".to_string()
                };
                (
                    LifecycleStage::RedGiant,
                    lum_rgb,
                    rad_rgb,
                    temp_rgb,
                    rgb_label,
                    blackbody_rgb(temp_rgb),
                )
            } else {
                (
                    LifecycleStage::MainSequence,
                    physics.luminosity_solar,
                    physics.radius_solar,
                    physics.effective_temp_k,
                    format!("{}{}V", physics.spectral_class.letter(), physics.spectral_subtype),
                    physics.rgb_color,
                )
            }
        };

    let habitable_zones = HabitableZoneBands::from_luminosity(eff_lum, &config.solvents);
    let mut planets = generate_detailed_planets(
        seed,
        rec.star_id,
        &physics,
        config,
        origin_at_tick,
        is_spacefaring_at_tick,
    );
    if !matches!(lifecycle, LifecycleStage::MainSequence) {
        apply_luminosity_migration(&mut planets, physics.luminosity_solar, eff_lum, &config.solvents);
    }

    Some(DetailedSystem {
        view_tick,
        star: DetailedStar {
            star_id: rec.star_id,
            designation: format_star_designation(rec.star_id),
            position_ly,
            region,
            mass_solar: physics.mass_solar,
            luminosity_solar: eff_lum,
            radius_solar: eff_radius_solar,
            radius_km: (eff_radius_solar as f64) * SOLAR_RADIUS_KM,
            effective_temp_k: eff_temp,
            spectral_class: physics.spectral_class,
            spectral_subtype: physics.spectral_subtype,
            spectral_label,
            rgb_color,
            composition,
            birth_tick: Some(rec.birth_tick),
            death_tick: Some(rec.death_tick),
            age_gyr,
            lifetime_gyr: physics.lifetime_gyr,
            lifecycle,
        },
        habitable_zones,
        planets,
        origin_at_tick,
        origin_tick,
        is_spacefaring_at_tick,
        spacefaring_tick,
        panspermia_donor,
        seeded_children_count,
    })
}

/// Convenience helper expanding a star system by `StarId` inside a `SimulationState`.
pub fn expand_system_by_id(
    sim: &SimulationState,
    star_id: StarId,
    view_tick: u16,
) -> Option<DetailedSystem> {
    let idx = sim.find_star_index(star_id)?;
    expand_system_from_sim(sim, idx, view_tick)
}
