//! Simulation configuration parameters for Aeon & Seed.

use serde::{Deserialize, Serialize};

/// Top-level configuration driving galactic genesis, astrophysics, Drake chain,
/// and deliberate panspermia propagation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimConfig {
    /// Duration of one discrete simulation tick in megayears (default: 10.0 Myr).
    pub tick_myr: f32,
    pub galaxy: GalaxyConfig,
    pub sfr: StarFormationConfig,
    pub metallicity: MetallicityConfig,
    pub solvents: SolventConfig,
    pub drake: DrakeConfig,
    pub panspermia: PanspermiaConfig,
    pub hazards: HazardConfig,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            tick_myr: 10.0,
            galaxy: GalaxyConfig::default(),
            sfr: StarFormationConfig::default(),
            metallicity: MetallicityConfig::default(),
            solvents: SolventConfig::default(),
            drake: DrakeConfig::default(),
            panspermia: PanspermiaConfig::default(),
            hazards: HazardConfig::default(),
        }
    }
}

impl SimConfig {
    /// Preset tuned for an abiogenesis-dominant galaxy (high natural f_l,
    /// low f_i * f_c, short civilization longevity L, and short panspermia reach).
    pub fn abiogenesis_dominant_preset() -> Self {
        let mut cfg = Self::default();
        cfg.drake.f_l = 0.55;
        cfg.drake.f_i = 0.15;
        cfg.drake.f_c = 0.25;
        cfg.drake.civilization_longevity_myr = 50.0; // L = 50 Myr (5 ticks)
        cfg.panspermia.max_reach_ly = 1_500.0;
        cfg.panspermia.seeding_probability_per_target = 0.03;
        cfg
    }

    /// Preset tuned for a panspermia-dominant galaxy (rare natural f_l,
    /// high f_i * f_c, long civilization longevity L, and broad interstellar reach).
    pub fn panspermia_dominant_preset() -> Self {
        let mut cfg = Self::default();
        cfg.drake.f_l = 0.012;
        cfg.drake.f_i = 0.75;
        cfg.drake.f_c = 0.85;
        cfg.drake.civilization_longevity_myr = 1_400.0; // L = 1.4 Gyr (140 ticks)
        cfg.drake.solvent_spacefaring_weights = [1.0, 0.55, 0.50];
        cfg.drake.min_evolution_ticks = 15;
        cfg.panspermia.max_reach_ly = 8_500.0;
        cfg.panspermia.speed_c = 0.005;
        cfg.panspermia.seeding_probability_per_target = 0.40;
        cfg.panspermia.max_targets_per_donor_per_tick = 24;
        cfg
    }
}

/// Serializable run snapshot capturing a deterministic seed, target tick horizon,
/// and full `SimConfig` for saving/loading custom experiments cleanly.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedRunConfig {
    pub seed: u64,
    pub target_ticks: u16,
    pub config: SimConfig,
}

impl SavedRunConfig {
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn from_json(s: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(s)
    }
}

/// Spatial geometry of the simulated galaxy mapped onto a 64 x 64 x 16 sector grid.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GalaxyConfig {
    /// Outer radial extent of the galactic disk in light-years (half-width of X/Y grid).
    pub disk_radius_ly: f32,
    /// Half-thickness of the vertical grid in light-years (Z spans [-half_height, +half_height]).
    pub vertical_half_height_ly: f32,
    /// Exponential radial scale length of the stellar disk in light-years.
    pub disk_scale_length_ly: f32,
    /// Vertical scale height of the thin disk in light-years.
    pub disk_scale_height_ly: f32,
    /// Radius of the central galactic bulge in light-years.
    pub bulge_radius_ly: f32,
    /// Relative stellar density contribution of the bulge vs. disk.
    pub bulge_weight: f32,
    /// Number of logarithmic spiral arms (0 disables spiral arms).
    pub spiral_arms: u8,
    /// Pitch angle of spiral arms in degrees.
    pub spiral_pitch_deg: f32,
    /// Density contrast multiplier for spiral arms (0.0 = smooth disk, 1.0+ = pronounced arms).
    pub spiral_arm_strength: f32,
    /// Optional central bar strength (0.0 = axisymmetric bulge).
    pub bar_strength: f32,
}

impl Default for GalaxyConfig {
    fn default() -> Self {
        Self {
            disk_radius_ly: 50_000.0,
            vertical_half_height_ly: 5_000.0,
            disk_scale_length_ly: 12_500.0,
            disk_scale_height_ly: 1_000.0,
            bulge_radius_ly: 8_000.0,
            bulge_weight: 0.45,
            spiral_arms: 4,
            spiral_pitch_deg: 13.0,
            spiral_arm_strength: 0.65,
            bar_strength: 0.25,
        }
    }
}

/// Star formation rate (SFR) history parameters.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StarFormationConfig {
    /// Target number of stars born per tick at peak SFR (scales galaxy population cleanly
    /// from quick interactive runs of ~100k stars up to 100M+ star stress tests).
    pub peak_stars_per_tick: u32,
    /// Cosmic time (in Gyr) when global SFR peaks (Madau-Dickinson style curve).
    pub peak_time_gyr: f32,
    /// Early-epoch ramp slope before `peak_time_gyr`.
    pub rise_exponent: f32,
    /// Exponential gas-depletion decay timescale after peak (in Gyr).
    pub decay_timescale_gyr: f32,
    /// Baseline gas budget per unit normalized sector weight (controls local gas exhaustion).
    pub initial_gas_pool_multiplier: f32,
    /// Small primordial stellar seed population born at tick 0 (0 = start empty at tick 0).
    pub initial_burst_stars: u32,
}

impl Default for StarFormationConfig {
    fn default() -> Self {
        Self {
            peak_stars_per_tick: 1_000,
            peak_time_gyr: 3.0,
            rise_exponent: 1.5,
            decay_timescale_gyr: 6.5,
            initial_gas_pool_multiplier: 1.8,
            initial_burst_stars: 500,
        }
    }
}

/// Chemical enrichment rules governing galactic metallicity evolution.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetallicityConfig {
    /// Primordial metallicity at tick 0 in solar units (Z / Z_sun).
    pub initial_metallicity: f32,
    /// Maximum metallicity cap in solar units (Z / Z_sun).
    pub max_metallicity: f32,
    /// Enrichment yield coefficient from core-collapse supernovae (M >= 8 M_sun).
    pub supernova_yield: f32,
    /// Enrichment yield coefficient from AGB stellar winds (0.8 <= M < 8 M_sun).
    pub agb_yield: f32,
    /// Fractional dilution from pristine extragalactic gas inflow per tick.
    pub pristine_inflow_dilution: f32,
    /// Metallicity threshold (Z / Z_sun) above which rocky planet formation reaches full efficiency.
    pub rocky_planet_threshold: f32,
}

impl Default for MetallicityConfig {
    fn default() -> Self {
        Self {
            initial_metallicity: 0.04,
            max_metallicity: 3.0,
            supernova_yield: 0.12,
            agb_yield: 0.015,
            pristine_inflow_dilution: 0.001,
            rocky_planet_threshold: 0.35,
        }
    }
}

/// Temperature and geophysical windows for the three liquid solvent Goldilocks regimes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SolventConfig {
    /// Liquid water (H2O) surface temperature band in Kelvin.
    pub water_min_k: f32,
    pub water_max_k: f32,
    /// Liquid methane/ethane (CH4/C2H6) surface temperature band in Kelvin.
    pub methane_min_k: f32,
    pub methane_max_k: f32,
    /// Maximum surface temperature (K) for icy worlds eligible for subsurface brine oceans.
    pub subsurface_max_surface_k: f32,
    /// Minimum internal tidal/radiogenic heating score (0..1) for subsurface liquid brines.
    pub subsurface_min_heating: f32,
    /// Penalty factor [0..1] applied to atmospheric retention on close-in M-dwarf worlds.
    pub m_dwarf_flare_stripping: f32,
}

impl Default for SolventConfig {
    fn default() -> Self {
        Self {
            water_min_k: 273.0,
            water_max_k: 373.0,
            methane_min_k: 85.0,
            methane_max_k: 118.0,
            subsurface_max_surface_k: 260.0,
            subsurface_min_heating: 0.42,
            m_dwarf_flare_stripping: 0.45,
        }
    }
}

/// Classical 7-factor Drake equation parameters (`R*` lives in `StarFormationConfig`,
/// while `f_p`, `n_e`, `f_l`, `f_i`, `f_c`, and `L` live here).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DrakeConfig {
    /// `f_p ∈ [0, 1]`: Base fraction of stars that form planetary systems (modulated by metallicity).
    pub f_p: f32,
    /// Scales `n_e` (mean planet multiplicity / habitable candidate abundance per planetary system).
    pub n_e_scale: f32,
    /// `f_l ∈ [0, 1]`: Probability that a habitable world develops life via natural abiogenesis
    /// within `abiogenesis_timescale_gyr`.
    pub f_l: f32,
    /// Reference cosmic emergence horizon (Gyr) converting `f_l` into a continuous hazard rate
    /// `λ_l = -ln(1 - f_l) / τ_l`.
    pub abiogenesis_timescale_gyr: f32,
    /// Relative abiogenesis efficiency multiplier by solvent: `[Water, Methane, Subsurface]`.
    pub solvent_abiogenesis_weights: [f32; 3],
    /// `f_i ∈ [0, 1]`: Probability that a mature living biosphere evolves intelligence within
    /// `evolution_timescale_gyr`.
    pub f_i: f32,
    /// `f_c ∈ [0, 1]`: Probability that an intelligent civilization becomes communicative / spacefaring.
    pub f_c: f32,
    /// Reference evolutionary horizon (Gyr) converting `f_i * f_c` into a continuous hazard rate
    /// `λ_ic = -ln(1 - f_i * f_c) / τ_i`.
    pub evolution_timescale_gyr: f32,
    /// Relative intelligence/spacefaring emergence weight by solvent: `[Water, Methane, Subsurface]`.
    pub solvent_spacefaring_weights: [f32; 3],
    /// Minimum biosphere age in ticks before a living system can roll for `f_i * f_c`.
    pub min_evolution_ticks: u16,
    /// `L` (in Myr): Active communicative / spacefaring longevity of a technological civilization.
    /// Governs both `active_spacefaring_stars` lifetime and deliberate panspermia seeding window.
    pub civilization_longevity_myr: f32,
}

impl Default for DrakeConfig {
    fn default() -> Self {
        Self {
            f_p: 0.85,
            n_e_scale: 1.0,
            f_l: 0.16,
            abiogenesis_timescale_gyr: 2.0,
            solvent_abiogenesis_weights: [1.0, 0.35, 0.45],
            f_i: 0.40,
            f_c: 0.55,
            evolution_timescale_gyr: 2.0,
            solvent_spacefaring_weights: [1.0, 0.30, 0.25],
            min_evolution_ticks: 40, // 400 Myr at 10 Myr/tick
            civilization_longevity_myr: 400.0, // L = 400 Myr (40 ticks)
        }
    }
}

impl DrakeConfig {
    /// Converts cumulative probability `p ∈ [0, 1]` over `horizon_gyr` into its exact
    /// Poisson hazard rate `λ = -ln(1 - p) / horizon_gyr` (per Gyr).
    #[inline]
    pub fn prob_to_hazard_per_gyr(p: f32, horizon_gyr: f32) -> f32 {
        let p = p.clamp(0.0, 1.0);
        let tau = horizon_gyr.max(0.05);
        if p <= 0.0 {
            0.0
        } else if p >= 0.9999 {
            9.21034 / tau // 1 - exp(-9.21) ≈ 0.9999
        } else {
            -(1.0 - p).ln() / tau
        }
    }

    /// Continuous abiogenesis hazard rate per Gyr derived from `f_l` and `abiogenesis_timescale_gyr`.
    #[inline]
    pub fn abiogenesis_rate_per_gyr(&self) -> f32 {
        Self::prob_to_hazard_per_gyr(self.f_l, self.abiogenesis_timescale_gyr)
    }

    /// Continuous spacefaring emergence hazard rate per Gyr derived from `f_i * f_c` and `evolution_timescale_gyr`.
    #[inline]
    pub fn spacefaring_rate_per_gyr(&self) -> f32 {
        let p_ic = (self.f_i.clamp(0.0, 1.0) * self.f_c.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        Self::prob_to_hazard_per_gyr(p_ic, self.evolution_timescale_gyr)
    }

    /// Civilization communicative / donor longevity `L` converted to discrete simulation ticks.
    #[inline]
    pub fn longevity_ticks(&self, tick_myr: f32) -> u16 {
        (self.civilization_longevity_myr / tick_myr.max(0.1))
            .round()
            .clamp(1.0, 60_000.0) as u16
    }
}

/// Deliberate panspermia propagation parameters.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PanspermiaConfig {
    /// Master toggle for deliberate panspermia propagation.
    pub enabled: bool,
    /// Maximum physical seeding radius from a donor star in light-years.
    pub max_reach_ly: f32,
    /// Expansion speed of seeding probes as a fraction of the speed of light (c).
    /// Example: 0.001 c covers ~10,000 ly per 10 Myr tick.
    pub speed_c: f32,
    /// Base seeding success probability per evaluated candidate target star per tick.
    pub seeding_probability_per_target: f32,
    /// Maximum number of candidate targets a single donor evaluates per tick (bounds O(N) cost).
    pub max_targets_per_donor_per_tick: u16,
    /// Target solvent affinity multiplier [Water, Methane, Subsurface].
    pub target_solvent_affinity: [f32; 3],
    /// Extra affinity bonus when donor and target share at least one solvent medium.
    pub shared_solvent_bonus: f32,
    /// If true, deliberate panspermia can displace non-spacefaring natural biospheres.
    pub allow_overwrite_primitive: bool,
}

impl Default for PanspermiaConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_reach_ly: 4_500.0,
            speed_c: 0.001,
            seeding_probability_per_target: 0.14,
            max_targets_per_donor_per_tick: 12,
            target_solvent_affinity: [1.0, 0.70, 0.60],
            shared_solvent_bonus: 1.5,
            allow_overwrite_primitive: false,
        }
    }
}

/// Astrophysical hazard & sterilization settings (nearby supernovae / high-density inner bulge).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HazardConfig {
    /// Per-supernova sterilization hazard coefficient inside the same sector.
    pub supernova_sterilization_rate: f32,
    /// Additional radiation multiplier in the dense central bulge.
    pub bulge_hazard_multiplier: f32,
    /// Whether a sterilized system can later be re-seeded (abiogenesis or panspermia).
    pub allow_recolonization: bool,
}

impl Default for HazardConfig {
    fn default() -> Self {
        Self {
            supernova_sterilization_rate: 0.008,
            bulge_hazard_multiplier: 1.6,
            allow_recolonization: true,
        }
    }
}
