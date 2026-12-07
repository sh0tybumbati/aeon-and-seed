# Game Design Document (GDD): Aeon & Seed (Working Title)

**Engine & Stack:** Rust + Bevy (0.20), `sim_core` headless simulation crate + `bevy_client` rendering/UI crate, `rand` / `rand_distr` / `rayon`
**Core Premise:** A forward-stepping, backward-scrubbable statistical galaxy and astrobiology simulation that models stellar birth, evolution, death, elemental enrichment, multi-medium Goldilocks zones, and Drake-chain life propagation—testing whether natural abiogenesis or deliberate panspermia dominates across cosmic aeons—while rendering individual star systems in both a representative lineup and a true-scale floating-origin view only when singled out.

## 1. High Concept & Core Loop

### 1.1 Vision
Rather than simulating every planet mesh across an entire galaxy in real time, the simulation treats galactic history as a deterministic, seed-driven statistical timeline. You generate epochs forward in aeon steps, scrub backward through any generated past epoch without losing history, filter a glossary of living stars by astrophysical and biological criteria, locate matches on a galactic map, and expand/render a single star system on demand in two distinct scales:

- **Representative Lineup View:** Side-by-side compressed spacing and normalized/logarithmic visual radii with solvent Goldilocks zone indicators for rapid comparative inspection.
- **True-Scale Floating-Origin View:** Real astronomical distances (AU) and true physical radii (km) with a floating-origin camera to preserve `f32` precision across outer orbits and vast interplanetary voids.

### 1.2 Core Gameplay / Investigation Loop
- **Configure Parameters:** Set initial galaxy size, star formation rate curve, metallicity growth, solvent Goldilocks parameters, Drake-chain probabilities (`f_p`, `n_e`, `f_l`, `f_i`, `f_c`), and panspermia spread rules (range, speed, donor longevity, target solvent affinity).
- **Step Aeons Forward:** Advance the timeline in discrete geological/cosmic ticks (e.g., 10 Myr or 25 Myr per tick). Each tick births new stars, ages living stars, triggers stellar deaths/remnants/enrichment, rolls abiogenesis on eligible worlds, and propagates panspermia across spatial sectors.
- **Scrub & Filter the Glossary:** Drag the timeline scrubber to any previously generated tick `T`. Query the glossary of stars alive at tick `T` using filters (spectral class, metallicity tier, solvent life type, origin type: Abiogenesis vs. Panspermia, spacefaring status, galactic sector/arm).
- **Locate & Single Out:** View filtered stars as markers over a static galactic map; select one star to spawn its full planetary system and toggle between Representative and True-Scale views.
- **Analyze Macro Outcomes:** Compare time-series curves of natural abiogenesis vs. deliberate panspermia across aeons to see when and why one overtakes the other.

## 2. System Architecture & Memory Budget

### 2.1 Crate Topology
- `sim_core` (Pure Rust library, zero Bevy rendering dependencies):
  - Deterministic seeding and coordinate derivation (`GalaxySeed`, `StarId`, `SectorId`)
  - Statistical distributions for IMF, star formation, metallicity, planet counts, orbital spacing, and equilibrium temperatures
  - Aeon stepping engine (`step_aeon`), spatial grid panspermia propagation, and `EpochSummary` time-series recorder
  - Glossary query & filtering engine (`filter_glossary(tick, query)`) over living stars
  - On-demand system materializer (`expand_system(seed, star_id, tick) -> DetailedSystem`)
- `bevy_client` (Bevy 0.20 application, Native Bevy UI + 3D system renderer):
  - Simulation runner resource (`SimulationState`, `EpochClock`, `ScrubCursor`) with pause, 1x, fast-step, and batch-advance controls
  - Timeline scrubber bar and time-series chart comparing abiogenesis vs. panspermia
  - Star glossary filter panel + static galactic background map with filtered star markers
  - On-demand 3D system renderer (`Camera3d` + `Mesh3d`) supporting `ViewMode::Representative` and `ViewMode::TrueScale` with floating-origin camera math

### 2.2 Zero-Stored-Coordinate Hashing & Compact Star Records
- **No Stored Coordinates per Star:** Galactic 3D coordinates `(x, y, z)` and full planetary rosters are not stored in the primary star array. Every star's `StarId(u64)` packs a `SectorCoord` and a `local_index: u32`. Deriving `(x, y, z)` from `(galaxy_seed, sector_coord, local_index)` via a deterministic hash/PRNG costs 0 bytes of per-star memory.
- **Compact `StarRecord` (16 bytes per star):**
  - `star_id: u64` (8 bytes)
  - `birth_tick: u16` (2 bytes — in 10 Myr units; `u16` max 65,535 ticks = 655.35 Gyr)
  - `death_tick: u16` (2 bytes — `u16::MAX` if still on main sequence/remnant past horizon)
  - `packed_state: u32` (4 bytes — bitfields for spectral class, metallicity bucket, planet count bucket, solvent biosphere flags `[Water, Methane, Subsurface]`, `OriginType [None, Abiogenesis, Panspermia]`, `is_spacefaring`, sterilization flag, and `origin_tick_offset: u16`)
- **Memory Footprint at Scale:**
  - `10,000,000 stars × 16 bytes ≈ 160 MB`
  - `100,000,000 stars × 16 bytes ≈ 1.6 GB`

## 3. Astrophysics & Statistical Generation Rules

### 3.1 Galactic Structure & Star Genesis
- **Spatial Distribution:** Exponential disk + vertical scale height + spiral arms + central bulge across a `64 × 64 × 16 = 65,536` sector grid.
- **Initial Mass Function (IMF):** Kroupa/Salpeter-style power-law over `0.08 M☉..100 M☉`.
- **Luminosity & Lifespan:** Piecewise mass-luminosity law and main-sequence lifetime mapped into ticks.
- **SFR & Metallicity Evolution:** Per-sector gas reservoir and monotonic metallicity enrichment from supernovae and AGB winds.

### 3.2 Star Death & Hazards
- End-of-life transitions to White Dwarf, Neutron Star, or Black Hole with sector enrichment and supernova sterilization rolls.

### 3.3 Planetary Systems & Multi-Medium Goldilocks Zones
- Metallicity- and mass-conditioned planet counts and stability-guarded log orbital spacing.
- Three solvent regimes: Liquid Water (`H2O`), Liquid Methane/Ethane (`CH4/C2H6`), and Subsurface/Cryogenic Brines.

## 4. Drake Chain, Abiogenesis & Deliberate Panspermia
- Sequential filtering (`f_p`, `n_e`, `f_l`, `f_i`, `f_c`), natural abiogenesis origin tracking, spacefaring donor emergence, and sub-light spatial sector panspermia propagation.

## 5. Timeline, Glossary, Galactic Map & Dual-Scale Renderer
- Forward-only generation + non-destructive backward scrubbing to any tick `0..=generated_max_tick`.
- Living-star glossary filtering + static galactic density map with filtered markers.
- On-demand `expand_system()` feeding `ViewMode::Representative` and `ViewMode::TrueScale` (floating-origin camera).

## 6. Phased Implementation Roadmap
- **Phase 1 — `sim_core` Statistical & Aeon Engine**
- **Phase 2 — Timeline, Time-Series & Glossary UI**
- **Phase 3 — On-Demand System Expander & Dual-Scale View**
- **Phase 4 — Tuning & Scale Profiling**
