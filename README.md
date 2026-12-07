# Aeon & Seed

A deterministic statistical galaxy and astrobiology simulation built in **Rust** + **Bevy 0.20**.

**Play live in your browser:** https://sh0tybumbati.github.io/aeon-and-seed/

## Highlights

- **Zero-Coordinate Deterministic Galaxy Engine (`crates/sim_core`)**: 16-byte `StarRecord`s, hash-derived 3D positions across bulge/spiral-arms/inter-arm/halo sectors, Kroupa IMF, Madau-Dickinson star formation history, and chemical metallicity enrichment.
- **Multi-Medium Astrobiology & 7-Factor Drake Equation**: Liquid Water (`H2O`), Hydrocarbon (`CH4`), and Subsurface Brine Goldilocks zones (including tidal/methane exomoons), exact probability-to-hazard conversion for all 7 Drake factors (`R*`, `f_p`, `n_e`, `f_l`, `f_i`, `f_c`, `L`), civilization longevity expiration, Red Giant outward habitable-zone migration, supernova sterilization hazards, and spatial deliberate panspermia wavefronts with full ancestor lineage tracking.
- **Exact Non-Destructive Timeline Scrubbing**: Scrub forward and backward across cosmic aeons without future-state leakage.
- **Interactive 3D Observatory (`crates/bevy_client`)**:
  - **System 3D** (`Representative Lineup` + `True-Scale` double-precision floating-origin mode with Keplerian orbital motion, procedural seamless 3D planet/star/moon textures, and floating 2D projected labels).
  - **Galaxy 3D** (orbit the 3D bulge/disk star cloud, translucent 3D panspermia wavefronts, arched 3D seeding/lineage chains, and 3D supernova starbursts).
  - **A/B Ghost Curve Comparison** (`Pin A/B`), 4-mode adaptive time-series chart, composable star filters & sorting, 2-tab Astrobiology & Astrophysics Lab, CSV export, and JSON Save/Load snapshots.

## Controls

| Input | Action |
|---|---|
| `LMB Drag` | Orbit 3D camera |
| `Scroll` | Zoom in / out |
| `LMB Click` (3D viewport) | Focus planet/moon/star (`System 3D`) or select / inspect star (`Galaxy 3D`) |
| `G` | Toggle `System 3D` ↔ `Galaxy 3D` |
| `Tab` | Toggle `Representative Lineup` ↔ `True-Scale` |
| `O` | Toggle Keplerian orbital motion |
| `L` | Toggle floating 3D body labels |
| `Space` | Play / Pause cosmic clock |
| `[` / `]` | Scrub timeline backward / forward |

## Running Locally

### Desktop (Native)
```bash
cargo run -p bevy_client
```

### Browser (WebAssembly via Trunk)
```bash
rustup target add wasm32-unknown-unknown
cargo install trunk
trunk serve --open
```

### Tests
```bash
cargo test --workspace
```
