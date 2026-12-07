//! `sim_core` — Headless deterministic galaxy, astrophysics, and astrobiology
//! simulation engine for **Aeon & Seed**.
//!
//! Zero Bevy rendering dependencies; designed to run deterministically across
//! millions of compact 16-byte `StarRecord`s with zero stored per-star coordinates.

pub mod astro;
pub mod config;
pub mod expand;
pub mod glossary;
pub mod ids;
pub mod planets;
pub mod record;
pub mod rng;
pub mod simulation;

pub use astro::{
    AU_IN_KM, EARTH_RADIUS_KM, ElementalComposition, SOLAR_RADIUS_KM, StarPhysics,
    derive_star_physics,
};
pub use config::{
    DrakeConfig, GalaxyConfig, HazardConfig, MetallicityConfig, PanspermiaConfig, SavedRunConfig,
    SimConfig, SolventConfig, StarFormationConfig,
};
pub use expand::{
    DetailedStar, DetailedSystem, LifecycleStage, PanspermiaDonorInfo, expand_system,
    expand_system_by_id, expand_system_from_sim, format_star_designation,
};
pub use glossary::{
    GalacticMapMarker, GlossaryEntry, GlossaryQuery, GlossaryResult, GlossarySort, LifeFilter,
    filter_glossary, sample_map_markers,
};
pub use ids::{
    GRID_X, GRID_Y, GRID_Z, GalacticRegion, GalaxySeed, SectorCoord, SectorId, StarId,
    TOTAL_SECTORS,
};
pub use planets::{
    DetailedMoon, DetailedPlanet, HabitableZoneBands, MoonClass, PlanetClass, PlanetarySummary,
};
pub use record::{OriginType, RemnantKind, SolventFlags, SpectralClass, StarRecord};
pub use rng::{DetRng, derive_star_position, derive_star_position_by_id, sector_center_ly};
pub use simulation::{
    DonorWavefront, DrakeSnapshot, EpochSummary, PanspermiaLink, SectorState, SimulationState,
    SupernovaEvent,
};
