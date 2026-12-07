//! Planetary system synthesis and multi-medium Goldilocks zone evaluation.
//!
//! Uses a single deterministic visitor pipeline so that:
//! - Star birth computes compact `(planet_count, SolventFlags)` with **zero heap allocations**.
//! - On-demand `expand_system` produces the **exact same planets, orbits, temperatures,
//!   and solvent classifications**.

use rand::Rng;
use rand_distr::{Distribution, Normal};
use serde::{Deserialize, Serialize};

use crate::astro::{AU_IN_KM, EARTH_RADIUS_KM, StarPhysics};
use crate::config::{DrakeConfig, MetallicityConfig, SimConfig, SolventConfig};
use crate::ids::{GalaxySeed, StarId};
use crate::record::{OriginType, SolventFlags};
use crate::rng::{DetRng, splitmix64};

/// Bulk physical archetype of a generated planet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlanetClass {
    Rocky,
    SuperEarth,
    OceanWorld,
    IceWorld,
    SubNeptune,
    GasGiant,
}

/// Bulk physical archetype of a major natural satellite (moon / exomoon).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MoonClass {
    Rocky,
    Ice,
    Volcanic,
    Ocean,
    HazyMethane,
}

/// Full per-moon telemetry materialized on demand inside `DetailedPlanet::moons`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DetailedMoon {
    pub index: u8,
    /// Roman numeral suffix (e.g. `"I"`, `"II"`, `"III"`).
    pub designation: String,
    pub class: MoonClass,
    pub orbit_radius_km: f64,
    pub radius_km: f64,
    pub surface_temp_k: f32,
    pub tidal_heating: f32,
    pub solvent_flags: SolventFlags,
    pub biosphere_origin: OriginType,
    pub is_spacefaring_home: bool,
}

/// Orbital distance bands (in AU) for the three liquid solvent regimes around a star.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct HabitableZoneBands {
    pub water_inner_au: f32,
    pub water_outer_au: f32,
    pub methane_inner_au: f32,
    pub methane_outer_au: f32,
    /// Snow/frost line beyond which icy worlds can host subsurface brine oceans.
    pub subsurface_frost_line_au: f32,
}

impl HabitableZoneBands {
    /// Derives reference AU bands from stellar luminosity `L / L_sun` and solvent temperature bounds.
    pub fn from_luminosity(luminosity_solar: f32, solvents: &SolventConfig) -> Self {
        let sqrt_l = luminosity_solar.max(1e-5).sqrt();
        // Reference Earth-like albedo A=0.30, mild greenhouse ~25 K => T_ref(1 AU) ≈ 280 K
        let t_ref = 280.0f32;
        let au_for_temp = |temp_k: f32| -> f32 {
            let ratio = t_ref / temp_k.max(20.0);
            sqrt_l * ratio * ratio
        };

        // Water band allows optimistic greenhouse on the outer edge (~1.45x conservative outer)
        let water_inner_au = au_for_temp(solvents.water_max_k) * 0.90;
        let water_outer_au = au_for_temp(solvents.water_min_k) * 1.45;

        // Methane/Ethane band (Titan-like dense N2/CH4 atmosphere)
        let methane_inner_au = au_for_temp(solvents.methane_max_k) * 0.92;
        let methane_outer_au = au_for_temp(solvents.methane_min_k) * 1.35;

        // Water-ice frost line (~170 K equilibrium)
        let subsurface_frost_line_au = au_for_temp(170.0);

        Self {
            water_inner_au,
            water_outer_au,
            methane_inner_au,
            methane_outer_au,
            subsurface_frost_line_au,
        }
    }
}

/// Full per-planet telemetry materialized on demand by `expand_system`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DetailedPlanet {
    pub index: u8,
    pub designation: String,
    pub class: PlanetClass,
    pub semi_major_axis_au: f64,
    pub semi_major_axis_km: f64,
    pub orbital_period_days: f64,
    pub eccentricity: f32,
    pub mass_earth: f32,
    pub radius_earth: f32,
    pub radius_km: f64,
    pub incident_flux_earth: f32,
    pub equilibrium_temp_k: f32,
    pub surface_temp_k: f32,
    pub atmosphere_retention: f32,
    pub internal_heating: f32,
    pub solvent_flags: SolventFlags,
    /// Biosphere state on this planet at the requested `view_tick`.
    pub biosphere_origin: OriginType,
    pub is_spacefaring_home: bool,
    /// Major natural satellites (including habitable tidal/methane exomoons).
    pub moons: Vec<DetailedMoon>,
}

/// Zero-allocation summary computed at star birth for packing into `StarRecord`.
#[derive(Clone, Copy, Debug, Default)]
pub struct PlanetarySummary {
    pub planet_count: u8,
    pub solvent_flags: SolventFlags,
    pub habitable_planet_count: u8,
}

/// Stack-allocated planet description yielded by the unified deterministic generator.
#[derive(Clone, Copy, Debug)]
struct GeneratedPlanet {
    index: u8,
    class: PlanetClass,
    semi_major_axis_au: f64,
    orbital_period_days: f64,
    eccentricity: f32,
    mass_earth: f32,
    radius_earth: f32,
    incident_flux_earth: f32,
    equilibrium_temp_k: f32,
    surface_temp_k: f32,
    atmosphere_retention: f32,
    internal_heating: f32,
    solvent_flags: SolventFlags,
}

/// Unified deterministic planet generator invoked by both birth-time summarization
/// (zero heap allocations) and on-demand `expand_system`.
fn generate_planets_with_visitor<F>(
    seed: GalaxySeed,
    star_id: StarId,
    physics: &StarPhysics,
    drake: &DrakeConfig,
    metallicity_cfg: &MetallicityConfig,
    solvents: &SolventConfig,
    mut visitor: F,
) where
    F: FnMut(GeneratedPlanet),
{
    let mut rng = DetRng::for_planets(seed, star_id);
    let z = star_id.birth_metallicity();

    // 1. Roll f_p conditioned on birth metallicity and stellar mass.
    // Very massive O/B stars evaporate protoplanetary disks rapidly.
    let mass_disk_factor = if physics.mass_solar > 12.0 {
        0.08
    } else if physics.mass_solar > 4.0 {
        0.35
    } else if physics.mass_solar > 2.0 {
        0.72
    } else {
        1.0
    };

    let z_factor = (z / metallicity_cfg.rocky_planet_threshold.max(0.05))
        .clamp(0.05, 1.15)
        .powf(0.75);
    let effective_fp = (drake.f_p * mass_disk_factor * z_factor).clamp(0.0, 0.99);

    if rng.next_f32() > effective_fp {
        return;
    }

    // 2. Sample planet count N_p conditioned on metallicity, stellar mass, and n_e_scale.
    let mean_planets =
        (3.6 + 2.8 * z.sqrt().min(1.8) + 1.2 * physics.mass_solar.clamp(0.1, 2.0).sqrt())
            * drake.n_e_scale.clamp(0.25, 2.5);
    let normal = Normal::new(mean_planets as f64, 2.1).unwrap();
    let count = normal.sample(&mut rng).round().clamp(1.0, 12.0) as u8;

    let sqrt_l = (physics.luminosity_solar as f64).max(1e-5).sqrt();
    let frost_line_au = 2.7 * sqrt_l;
    let m_star = (physics.mass_solar as f64).max(0.08);

    // 3. Initial innermost semi-major axis scaled by sublimation radius.
    let inner_base = (0.04 + 0.16 * rng.next_f64()) * sqrt_l.powf(0.65).max(0.08);
    let mut current_au = inner_base.max(0.012);

    for idx in 0..count {
        if idx > 0 {
            // Hill-stability-guarded geometric spacing (1.48x .. 2.18x)
            let spacing = 1.48 + rng.next_f64() * 0.70;
            current_au *= spacing;
        }

        let a_au = current_au;
        let period_years = (a_au.powi(3) / m_star).sqrt();
        let orbital_period_days = period_years * 365.25;

        // Low-to-moderate orbital eccentricity (slightly higher in outer orbits / resonances)
        let ecc_raw = rng.next_f32().powf(2.4) * 0.28;
        let eccentricity = ecc_raw.clamp(0.002, 0.35);

        let flux = (physics.luminosity_solar as f64 / (a_au * a_au)) as f32;

        // 4. Determine planet class & mass/radius based on snow line and metallicity.
        let outside_frost = a_au > frost_line_au;
        let u_class = rng.next_f32();
        let giant_chance = if outside_frost {
            (0.28 + 0.22 * z.min(1.5)).clamp(0.10, 0.65)
        } else {
            (0.04 + 0.05 * z.min(1.5)).clamp(0.02, 0.15)
        };

        let (class, mass_earth, radius_earth, albedo, greenhouse_k) = if u_class < giant_chance {
            let m = 45.0 * (10.0f32).powf(rng.next_f32() * 1.4); // 45..1100 M_earth
            let r = 8.5 + rng.next_f32() * 4.5;
            (PlanetClass::GasGiant, m, r, 0.38, 0.0)
        } else if u_class < giant_chance + 0.20 {
            let m = 5.0 + rng.next_f32() * 20.0;
            let r = 2.1 + rng.next_f32() * 2.2;
            (PlanetClass::SubNeptune, m, r, 0.35, 18.0)
        } else if outside_frost {
            if rng.next_f32() < 0.72 {
                // Ice world (Europa / Titan / Enceladus / Ganymede / Pluto-scale to super-icy)
                let m = 0.03 * (10.0f32).powf(rng.next_f32() * 2.1); // 0.03..3.8 M_earth
                let r = 1.15 * m.powf(0.28);
                let alb = 0.22 + rng.next_f32() * 0.48;
                let gh = if m > 0.04 && flux < 0.05 {
                    6.0 + rng.next_f32() * 18.0 // dense N2/CH4 haze warming
                } else {
                    rng.next_f32() * 5.0
                };
                (PlanetClass::IceWorld, m, r, alb, gh)
            } else {
                let m = 0.8 + rng.next_f32() * 5.5;
                let r = 1.12 * m.powf(0.27);
                let alb = 0.25 + rng.next_f32() * 0.30;
                let gh = 15.0 + rng.next_f32() * 45.0;
                (PlanetClass::OceanWorld, m, r, alb, gh)
            }
        } else if rng.next_f32() < 0.26 {
            let m = 1.6 + rng.next_f32() * 5.4;
            let r = 1.03 * m.powf(0.27);
            let alb = 0.20 + rng.next_f32() * 0.25;
            let gh = 18.0 + rng.next_f32() * 55.0;
            (PlanetClass::SuperEarth, m, r, alb, gh)
        } else if rng.next_f32() < 0.22 {
            let m = 0.6 + rng.next_f32() * 3.5;
            let r = 1.10 * m.powf(0.27);
            let alb = 0.24 + rng.next_f32() * 0.22;
            let gh = 20.0 + rng.next_f32() * 45.0;
            (PlanetClass::OceanWorld, m, r, alb, gh)
        } else {
            let m = 0.08 * (10.0f32).powf(rng.next_f32() * 1.45); // 0.08..2.25 M_earth
            let r = m.powf(0.28);
            let alb = 0.14 + rng.next_f32() * 0.30;
            let gh = if m > 0.25 {
                12.0 + rng.next_f32() * 48.0
            } else {
                rng.next_f32() * 10.0
            };
            (PlanetClass::Rocky, m, r, alb, gh)
        };

        // 5. Equilibrium & surface temperatures
        let eq_temp = (278.5 * (((1.0 - albedo) / 0.70).max(0.05)).powf(0.25) * flux.max(1e-7).powf(0.25))
            .clamp(12.0, 4_500.0);

        // 6. Atmosphere retention score (gravity vs. escape velocity + M-dwarf XUV stripping)
        let grav_score = (mass_earth / 0.35).clamp(0.0, 1.0).powf(0.5);
        let flare_penalty = if physics.mass_solar < 0.45 && a_au < 0.25 {
            1.0 - solvents.m_dwarf_flare_stripping * (1.0 - (a_au as f32 / 0.25)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let atmosphere_retention = (grav_score * flare_penalty * (0.75 + 0.25 * rng.next_f32())).clamp(0.0, 1.0);

        let effective_greenhouse = greenhouse_k * atmosphere_retention;
        let surface_temp_k = eq_temp + effective_greenhouse;

        // 7. Internal tidal + radiogenic heating score in [0, 1]
        let tidal_boost = (eccentricity * 3.0).clamp(0.0, 0.75);
        let radiogenic = (z.min(1.5) * 0.25 + (mass_earth.min(4.0) * 0.08)).clamp(0.0, 0.45);
        let resonance_roll = rng.next_f32() * 0.35;
        let internal_heating = (tidal_boost + radiogenic + resonance_roll).clamp(0.0, 1.0);

        // 8. Evaluate multi-medium Goldilocks solvent eligibility
        let mut p_solvents = SolventFlags::NONE;
        let solid_surface = matches!(
            class,
            PlanetClass::Rocky | PlanetClass::SuperEarth | PlanetClass::OceanWorld | PlanetClass::IceWorld
        );

        if solid_surface {
            // Liquid Water (H2O)
            if !matches!(class, PlanetClass::IceWorld)
                && mass_earth >= 0.18
                && mass_earth <= 10.0
                && atmosphere_retention >= 0.38
                && surface_temp_k >= solvents.water_min_k
                && surface_temp_k <= solvents.water_max_k
            {
                p_solvents = p_solvents.union(SolventFlags::WATER);
            }

            // Liquid Methane / Ethane (CH4 / C2H6)
            if mass_earth >= 0.025
                && mass_earth <= 8.0
                && atmosphere_retention >= 0.25
                && surface_temp_k >= solvents.methane_min_k
                && surface_temp_k <= solvents.methane_max_k
            {
                p_solvents = p_solvents.union(SolventFlags::METHANE);
            }

            // Subsurface / Cryogenic Brines (icy worlds outside surface water zone)
            if matches!(
                class,
                PlanetClass::IceWorld | PlanetClass::OceanWorld | PlanetClass::SuperEarth
            ) && outside_frost
                && surface_temp_k <= solvents.subsurface_max_surface_k
                && internal_heating >= solvents.subsurface_min_heating
            {
                p_solvents = p_solvents.union(SolventFlags::SUBSURFACE);
            }
        }

        visitor(GeneratedPlanet {
            index: idx,
            class,
            semi_major_axis_au: a_au,
            orbital_period_days,
            eccentricity,
            mass_earth,
            radius_earth,
            incident_flux_earth: flux,
            equilibrium_temp_k: eq_temp,
            surface_temp_k,
            atmosphere_retention,
            internal_heating,
            solvent_flags: p_solvents,
        });
    }
}

/// Stack-allocated moon description yielded by the unified deterministic moon generator.
#[derive(Clone, Copy, Debug)]
struct GeneratedMoon {
    index: u8,
    class: MoonClass,
    orbit_radius_km: f64,
    radius_km: f64,
    surface_temp_k: f32,
    tidal_heating: f32,
    solvent_flags: SolventFlags,
}

fn moon_roman_numeral(idx: u8) -> &'static str {
    match idx {
        0 => "I",
        1 => "II",
        2 => "III",
        3 => "IV",
        _ => "V",
    }
}

/// Deterministically generates major moons for eligible planets (Gas Giants, Sub-Neptunes,
/// large Super-Earths/Ocean worlds) using an isolated per-planet RNG stream so planet
/// properties remain completely invariant.
fn generate_moons_with_visitor<F>(
    seed: GalaxySeed,
    star_id: StarId,
    planet: &GeneratedPlanet,
    frost_line_au: f64,
    solvents: &SolventConfig,
    mut visitor: F,
) where
    F: FnMut(GeneratedMoon),
{
    let m_seed = splitmix64(
        seed.0
            ^ star_id.coordinate_key()
            ^ (planet.index as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95),
    );
    let mut rng = DetRng::from_seed(m_seed);

    let moon_count: u8 = match planet.class {
        PlanetClass::GasGiant => {
            if planet.semi_major_axis_au < 0.15 {
                0 // Hot Jupiters strip moons via tidal decay
            } else {
                1 + rng.random_range(0..=3) // 1..=4 Galilean/Saturnian major moons
            }
        }
        PlanetClass::SubNeptune => {
            if planet.semi_major_axis_au < 0.25 || rng.next_f32() > 0.55 {
                0
            } else {
                1 + rng.random_range(0..=1)
            }
        }
        PlanetClass::SuperEarth | PlanetClass::OceanWorld => {
            if planet.semi_major_axis_au > 0.25 && rng.next_f32() < 0.28 {
                1
            } else {
                0
            }
        }
        _ => 0,
    };

    if moon_count == 0 {
        return;
    }

    let parent_r_km = (planet.radius_earth as f64) * EARTH_RADIUS_KM;
    let outside_frost = planet.semi_major_axis_au > frost_line_au;
    let mut orbit_km = parent_r_km * (4.2 + rng.next_f64() * 3.0);

    for m_idx in 0..moon_count {
        if m_idx > 0 {
            orbit_km *= 1.62 + rng.next_f64() * 0.52;
        }
        // Cap within a plausible Hill-sphere bound
        orbit_km = orbit_km.min(2_600_000.0);

        let radius_km = match planet.class {
            PlanetClass::GasGiant => 1_250.0 + rng.next_f64() * 2_250.0, // Europa..Titan/Ganymede scale
            _ => 900.0 + rng.next_f64() * 1_450.0,
        };

        // Inner moons of Gas Giants experience strong Laplace-resonance tidal heating
        let dist_ratio = (parent_r_km / orbit_km).clamp(0.01, 0.35) as f32;
        let tidal_heating = match planet.class {
            PlanetClass::GasGiant => (dist_ratio * 3.8 + rng.next_f32() * 0.42).clamp(0.0, 1.0),
            PlanetClass::SubNeptune => (dist_ratio * 2.2 + rng.next_f32() * 0.30).clamp(0.0, 1.0),
            _ => (rng.next_f32() * 0.25).clamp(0.0, 1.0),
        };

        let mut m_solvents = SolventFlags::NONE;
        let base_t = planet.equilibrium_temp_k;

        // Classify moon & evaluate exomoon solvent habitability
        let (class, surface_temp_k) = if !outside_frost {
            if base_t >= solvents.water_min_k - 25.0
                && base_t <= solvents.water_max_k + 15.0
                && radius_km >= 2_200.0
                && rng.next_f32() < 0.45
            {
                // Temperate habitable ocean exomoon (Pandora / Endor archetype)
                let t = (base_t + 18.0 + rng.next_f32() * 22.0).clamp(260.0, 380.0);
                if t >= solvents.water_min_k && t <= solvents.water_max_k {
                    m_solvents = m_solvents.union(SolventFlags::WATER);
                }
                (MoonClass::Ocean, t)
            } else if tidal_heating > 0.72 {
                (MoonClass::Volcanic, (base_t + 65.0).max(180.0))
            } else {
                (MoonClass::Rocky, base_t)
            }
        } else if tidal_heating > 0.80 && m_idx == 0 {
            // Io-like tidally tortured volcanic moon
            (MoonClass::Volcanic, (base_t + 45.0).max(135.0))
        } else if radius_km >= 2_250.0
            && base_t >= solvents.methane_min_k - 18.0
            && base_t <= solvents.methane_max_k + 12.0
        {
            // Titan-like dense N2/CH4 hazy exomoon
            let t = (base_t + 8.0 + rng.next_f32() * 14.0).clamp(70.0, 130.0);
            if t >= solvents.methane_min_k && t <= solvents.methane_max_k {
                m_solvents = m_solvents.union(SolventFlags::METHANE);
            }
            if tidal_heating >= solvents.subsurface_min_heating {
                m_solvents = m_solvents.union(SolventFlags::SUBSURFACE);
            }
            (MoonClass::HazyMethane, t)
        } else {
            // Europa / Ganymede / Enceladus icy moon
            if base_t <= solvents.subsurface_max_surface_k
                && tidal_heating >= solvents.subsurface_min_heating
            {
                m_solvents = m_solvents.union(SolventFlags::SUBSURFACE);
            }
            (MoonClass::Ice, base_t)
        };

        visitor(GeneratedMoon {
            index: m_idx,
            class,
            orbit_radius_km: orbit_km,
            radius_km,
            surface_temp_k,
            tidal_heating,
            solvent_flags: m_solvents,
        });
    }
}

/// Zero-allocation planetary summary used at star birth to populate `StarRecord`.
pub fn summarize_planetary_system(
    seed: GalaxySeed,
    star_id: StarId,
    physics: &StarPhysics,
    config: &SimConfig,
) -> PlanetarySummary {
    let mut summary = PlanetarySummary::default();
    let frost_line_au = 2.7 * (physics.luminosity_solar as f64).max(1e-5).sqrt();
    generate_planets_with_visitor(
        seed,
        star_id,
        physics,
        &config.drake,
        &config.metallicity,
        &config.solvents,
        |p| {
            summary.planet_count = summary.planet_count.saturating_add(1);
            let mut combined = p.solvent_flags;
            generate_moons_with_visitor(seed, star_id, &p, frost_line_au, &config.solvents, |m| {
                combined = combined.union(m.solvent_flags);
            });
            if !combined.is_empty() {
                summary.habitable_planet_count = summary.habitable_planet_count.saturating_add(1);
                summary.solvent_flags = summary.solvent_flags.union(combined);
            }
        },
    );
    summary
}

/// Materializes the full planetary & moon roster for `expand_system`, assigning biosphere
/// provenance consistently to eligible solvent planets OR habitable exomoons at `view_tick`.
pub fn generate_detailed_planets(
    seed: GalaxySeed,
    star_id: StarId,
    physics: &StarPhysics,
    config: &SimConfig,
    system_origin_at_tick: OriginType,
    is_spacefaring_at_tick: bool,
) -> Vec<DetailedPlanet> {
    let mut planets = Vec::new();
    let frost_line_au = 2.7 * (physics.luminosity_solar as f64).max(1e-5).sqrt();
    generate_planets_with_visitor(
        seed,
        star_id,
        physics,
        &config.drake,
        &config.metallicity,
        &config.solvents,
        |p| {
            let letter = (b'b' + p.index) as char;
            let mut moons = Vec::new();
            generate_moons_with_visitor(seed, star_id, &p, frost_line_au, &config.solvents, |m| {
                moons.push(DetailedMoon {
                    index: m.index,
                    designation: moon_roman_numeral(m.index).to_string(),
                    class: m.class,
                    orbit_radius_km: m.orbit_radius_km,
                    radius_km: m.radius_km,
                    surface_temp_k: m.surface_temp_k,
                    tidal_heating: m.tidal_heating,
                    solvent_flags: m.solvent_flags,
                    biosphere_origin: OriginType::None,
                    is_spacefaring_home: false,
                });
            });
            planets.push(DetailedPlanet {
                index: p.index,
                designation: letter.to_string(),
                class: p.class,
                semi_major_axis_au: p.semi_major_axis_au,
                semi_major_axis_km: p.semi_major_axis_au * AU_IN_KM,
                orbital_period_days: p.orbital_period_days,
                eccentricity: p.eccentricity,
                mass_earth: p.mass_earth,
                radius_earth: p.radius_earth,
                radius_km: (p.radius_earth as f64) * EARTH_RADIUS_KM,
                incident_flux_earth: p.incident_flux_earth,
                equilibrium_temp_k: p.equilibrium_temp_k,
                surface_temp_k: p.surface_temp_k,
                atmosphere_retention: p.atmosphere_retention,
                internal_heating: p.internal_heating,
                solvent_flags: p.solvent_flags,
                biosphere_origin: OriginType::None,
                is_spacefaring_home: false,
                moons,
            });
        },
    );

    // If the star system hosts an active biosphere at `view_tick`, deterministically pick
    // the primary host body (planet OR habitable exomoon, preferring Water > Subsurface > Methane).
    if !matches!(system_origin_at_tick, OriginType::None) {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum HostBody {
            Planet(usize),
            Moon(usize, usize),
        }

        let score_solvents = |sf: SolventFlags, bonus: f32| -> f32 {
            let mut s = bonus;
            if sf.has_water() {
                s += 3.0;
            }
            if sf.has_subsurface() {
                s += 1.5;
            }
            if sf.has_methane() {
                s += 1.2;
            }
            s
        };

        let mut best_host: Option<HostBody> = None;
        let mut best_score: f32 = -1.0;

        for (pi, p) in planets.iter().enumerate() {
            if !p.solvent_flags.is_empty() {
                let s = score_solvents(p.solvent_flags, p.atmosphere_retention * 0.5);
                if s > best_score {
                    best_score = s;
                    best_host = Some(HostBody::Planet(pi));
                }
            }
            for (mi, m) in p.moons.iter().enumerate() {
                if !m.solvent_flags.is_empty() {
                    let s = score_solvents(m.solvent_flags, m.tidal_heating * 0.35);
                    if s > best_score {
                        best_score = s;
                        best_host = Some(HostBody::Moon(pi, mi));
                    }
                }
            }
        }

        if let Some(host) = best_host {
            match host {
                HostBody::Planet(pi) => {
                    planets[pi].biosphere_origin = system_origin_at_tick;
                    planets[pi].is_spacefaring_home = is_spacefaring_at_tick;
                }
                HostBody::Moon(pi, mi) => {
                    planets[pi].moons[mi].biosphere_origin = system_origin_at_tick;
                    planets[pi].moons[mi].is_spacefaring_home = is_spacefaring_at_tick;
                }
            }

            // Secondary eligible planets & exomoons in the same system can also be locally seeded
            let mut sub_rng = DetRng::from_seed(star_id.0 ^ 0xA5A5_5A5A_F00D_CAFE);
            let spread_chance = if is_spacefaring_at_tick { 0.65 } else { 0.15 };
            for (pi, p) in planets.iter_mut().enumerate() {
                if host != HostBody::Planet(pi)
                    && !p.solvent_flags.is_empty()
                    && sub_rng.random::<f32>() < spread_chance
                {
                    p.biosphere_origin = OriginType::Panspermia;
                }
                for (mi, m) in p.moons.iter_mut().enumerate() {
                    if host != HostBody::Moon(pi, mi)
                        && !m.solvent_flags.is_empty()
                        && sub_rng.random::<f32>() < spread_chance
                    {
                        m.biosphere_origin = OriginType::Panspermia;
                    }
                }
            }
        }
    }

    planets
}

/// Re-evaluates incident flux, surface temperatures, and liquid solvent zones when a host
/// star evolves off the main sequence (e.g., Red Giant brightening or Remnant cooling).
///
/// During a Red Giant Branch expansion (`luminosity_ratio >> 1`), inner Water worlds can
/// become scorched while previously frozen outer Ice worlds and exomoons thaw into late-stage
/// liquid Water Goldilocks regimes!
pub fn apply_luminosity_migration(
    planets: &mut [DetailedPlanet],
    main_seq_luminosity: f32,
    current_luminosity: f32,
    solvents: &SolventConfig,
) {
    let lum_ratio = (current_luminosity / main_seq_luminosity.max(1e-6)).max(0.0);
    if (lum_ratio - 1.0).abs() < 0.05 {
        return;
    }

    let temp_scale = lum_ratio.powf(0.25);
    let current_frost_au = 2.7 * (current_luminosity as f64).max(1e-5).sqrt();

    for p in planets.iter_mut() {
        let greenhouse = (p.surface_temp_k - p.equilibrium_temp_k).max(0.0);
        p.incident_flux_earth *= lum_ratio;
        p.equilibrium_temp_k = (p.equilibrium_temp_k * temp_scale).clamp(4.0, 5_000.0);
        p.surface_temp_k = (p.equilibrium_temp_k + greenhouse * temp_scale.clamp(0.4, 1.5))
            .clamp(4.0, 5_500.0);

        // Recompute planet solvent flags under evolved stellar output
        let mut p_solv = SolventFlags::NONE;
        let solid = matches!(
            p.class,
            PlanetClass::Rocky
                | PlanetClass::SuperEarth
                | PlanetClass::OceanWorld
                | PlanetClass::IceWorld
        );
        if solid {
            if p.mass_earth >= 0.15
                && p.mass_earth <= 10.0
                && p.atmosphere_retention >= 0.30
                && p.surface_temp_k >= solvents.water_min_k
                && p.surface_temp_k <= solvents.water_max_k
            {
                p_solv = p_solv.union(SolventFlags::WATER);
            }
            if p.mass_earth >= 0.025
                && p.mass_earth <= 8.0
                && p.atmosphere_retention >= 0.25
                && p.surface_temp_k >= solvents.methane_min_k
                && p.surface_temp_k <= solvents.methane_max_k
            {
                p_solv = p_solv.union(SolventFlags::METHANE);
            }
            if matches!(
                p.class,
                PlanetClass::IceWorld | PlanetClass::OceanWorld | PlanetClass::SuperEarth
            ) && p.semi_major_axis_au > current_frost_au
                && p.surface_temp_k <= solvents.subsurface_max_surface_k
                && p.internal_heating >= solvents.subsurface_min_heating
            {
                p_solv = p_solv.union(SolventFlags::SUBSURFACE);
            }
        }
        p.solvent_flags = p_solv;

        // Recompute exomoon temperatures & solvent migration
        for m in &mut p.moons {
            m.surface_temp_k = (m.surface_temp_k * temp_scale).clamp(4.0, 4_500.0);
            let mut m_solv = SolventFlags::NONE;
            if m.radius_km >= 1_500.0
                && m.surface_temp_k >= solvents.water_min_k
                && m.surface_temp_k <= solvents.water_max_k
            {
                m_solv = m_solv.union(SolventFlags::WATER);
            }
            if m.radius_km >= 2_250.0
                && m.surface_temp_k >= solvents.methane_min_k
                && m.surface_temp_k <= solvents.methane_max_k
            {
                m_solv = m_solv.union(SolventFlags::METHANE);
            }
            if matches!(m.class, MoonClass::Ice | MoonClass::HazyMethane)
                && p.semi_major_axis_au > current_frost_au
                && m.surface_temp_k <= solvents.subsurface_max_surface_k
                && m.tidal_heating >= solvents.subsurface_min_heating
            {
                m_solv = m_solv.union(SolventFlags::SUBSURFACE);
            }
            m.solvent_flags = m_solv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::astro::derive_star_physics;
    use crate::ids::SectorCoord;

    #[test]
    fn summary_and_detailed_planets_match_identically() {
        let cfg = SimConfig::default();
        let seed = GalaxySeed::new(2026);

        for local_idx in 0..200u32 {
            let id = StarId::pack(SectorCoord::new(20, 30, 8), local_idx, 1.0);
            let phys = derive_star_physics(seed, id, cfg.tick_myr);
            let summary = summarize_planetary_system(seed, id, &phys, &cfg);
            let detailed = generate_detailed_planets(
                seed,
                id,
                &phys,
                &cfg,
                OriginType::None,
                false,
            );

            assert_eq!(summary.planet_count as usize, detailed.len());
            let mut detailed_solvents = SolventFlags::NONE;
            let mut detailed_hab_count = 0u8;
            for p in &detailed {
                let mut combined = p.solvent_flags;
                for m in &p.moons {
                    combined = combined.union(m.solvent_flags);
                }
                if !combined.is_empty() {
                    detailed_hab_count += 1;
                    detailed_solvents = detailed_solvents.union(combined);
                }
            }
            assert_eq!(summary.solvent_flags, detailed_solvents);
            assert_eq!(summary.habitable_planet_count, detailed_hab_count);
        }
    }
}
