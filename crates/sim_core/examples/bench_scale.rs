//! Scale & regime benchmark for `sim_core`:
//! - Runs a ~1,000,000-star galaxy over 200 ticks (2.0 Gyr) to measure stepping throughput,
//!   16-byte `StarRecord` footprint, and backward-scrubbed glossary query latency.
//! - Compares abiogenesis-dominant vs. panspermia-dominant presets.

use std::time::Instant;

use sim_core::{
    GalaxySeed, GlossaryQuery, OriginType, SimConfig, SimulationState, SolventFlags, StarRecord,
    expand_system_from_sim, filter_glossary,
};

fn main() {
    println!("=== Aeon & Seed — sim_core Scale & Regime Benchmark ===");
    println!("StarRecord size: {} bytes\n", std::mem::size_of::<StarRecord>());

    // 1. Scale benchmark (~1M stars)
    let mut cfg = SimConfig::default();
    cfg.sfr.peak_stars_per_tick = 20_000;
    cfg.sfr.initial_burst_stars = 100_000;
    cfg.metallicity.initial_metallicity = 0.15;

    let t0 = Instant::now();
    let mut sim = SimulationState::new(GalaxySeed::new(42), cfg);
    sim.advance_ticks(200);
    let sim_elapsed = t0.elapsed();

    let total_stars = sim.stars().len();
    let star_bytes = total_stars * std::mem::size_of::<StarRecord>();
    let last = sim.history().last().unwrap();

    println!(
        "[1M-Scale Run] 200 ticks ({:.2} Gyr): {} stars born ({} living) in {:.2?}",
        last.time_gyr, total_stars, last.living_stars, sim_elapsed
    );
    println!(
        "  StarRecord array: {:.2} MB | Mean Z: {:.3} Z_sun | Supernovae (tick 200): {}",
        star_bytes as f64 / (1024.0 * 1024.0),
        last.mean_metallicity,
        last.supernovae_this_tick
    );
    println!(
        "  Life @ {:.2} Gyr: Abiogenesis={} (cum {}) | Panspermia={} (cum {}) | Spacefaring={}",
        last.time_gyr,
        last.active_abiogenesis_stars,
        last.cumulative_abiogenesis_stars,
        last.active_panspermia_stars,
        last.cumulative_panspermia_stars,
        last.active_spacefaring_stars
    );

    // Measure backward-scrubbed parallel glossary query on the full star array
    let scrub_tick = 100u16;
    let q = GlossaryQuery {
        solvent_mask: SolventFlags::WATER,
        origin: Some(OriginType::Abiogenesis),
        limit: 50,
        ..Default::default()
    };
    let q0 = Instant::now();
    let res = filter_glossary(&sim, scrub_tick, &q);
    let q_elapsed = q0.elapsed();
    println!(
        "  Glossary scrub @ tick {}: {} water-abiogenesis matches scanned across {} stars in {:.2?}",
        scrub_tick, res.total_matches, total_stars, q_elapsed
    );

    if let Some(first) = res.entries.first() {
        let e0 = Instant::now();
        let detailed = expand_system_from_sim(&sim, first.star_index as usize, scrub_tick).unwrap();
        let e_elapsed = e0.elapsed();
        println!(
            "  expand_system({}): {} | {} planets | HZ water {:.2}..{:.2} AU (materialized in {:.2?})\n",
            detailed.star.designation,
            detailed.star.spectral_label,
            detailed.planets.len(),
            detailed.habitable_zones.water_inner_au,
            detailed.habitable_zones.water_outer_au,
            e_elapsed
        );
    }

    // 2. Preset comparison (Abiogenesis-dominant vs. Panspermia-dominant)
    for (label, mut preset) in [
        ("Abiogenesis-Dominant Preset", SimConfig::abiogenesis_dominant_preset()),
        ("Panspermia-Dominant Preset ", SimConfig::panspermia_dominant_preset()),
    ] {
        preset.sfr.peak_stars_per_tick = 500;
        preset.sfr.initial_burst_stars = 1_000;
        preset.metallicity.initial_metallicity = 0.20;
        let mut s = SimulationState::new(GalaxySeed::new(2026), preset);
        s.advance_ticks(300);
        let end = s.history().last().unwrap();
        println!(
            "[{label}] 3.0 Gyr | Stars={} | Cum Abiogenesis={} | Cum Panspermia={} | Spacefaring={}",
            end.total_stars_born,
            end.cumulative_abiogenesis_stars,
            end.cumulative_panspermia_stars,
            end.cumulative_spacefaring_stars
        );
    }
}
