//! Phase 4 — Scale Profiler (10M-star galaxy) & 2D Abiogenesis-vs.-Panspermia Parameter Sweep.
//!
//! Run with:
//!   cargo run --offline --release -p sim_core --example sweep_and_profile

use std::time::Instant;

use sim_core::{
    GalaxySeed, GlossaryQuery, OriginType, SimConfig, SimulationState, SolventFlags, StarRecord,
    expand_system_from_sim, filter_glossary,
};

fn main() {
    println!("==========================================================================");
    println!("  AEON & SEED — Phase 4: Parameter Sweep & 10M-Star Scale Profiler");
    println!("==========================================================================\n");

    run_parameter_sweep();
    run_10m_scale_profile();
}

/// Sweeps spontaneous abiogenesis rate `f_l` against panspermia reach `max_reach_ly`
/// over 3.0 Gyr (300 ticks) to map the phase boundary between Abiogenesis-dominant
/// and Panspermia-dominant galaxies.
fn run_parameter_sweep() {
    println!("[1] 2D Parameter Sweep: Natural Abiogenesis vs. Deliberate Panspermia (3.0 Gyr)");
    println!("    Columns = Panspermia Reach (ly) | Rows = Abiogenesis f_l (/Gyr)");
    println!("    Cell format:  Abio / Pansp  [DOMINANT]\n");

    let fl_values = [0.008f32, 0.04, 0.16, 0.50];
    let reach_values = [800.0f32, 1_800.0, 3_500.0, 7_500.0];

    print!("{:<12}", "f_l \\ Reach");
    for r in &reach_values {
        print!(" | {:<21}", format!("{:.0} ly", r));
    }
    println!();
    println!("{}", "-".repeat(106));

    let sweep_t0 = Instant::now();
    for &fl in &fl_values {
        print!("{:<12}", format!("f_l={fl:.3}"));
        for &reach in &reach_values {
            let mut cfg = SimConfig::default();
            cfg.sfr.peak_stars_per_tick = 300;
            cfg.sfr.initial_burst_stars = 600;
            cfg.metallicity.initial_metallicity = 0.22;
            cfg.drake.f_l = fl;
            cfg.drake.f_i = 0.45;
            cfg.drake.f_c = 0.55;
            cfg.drake.min_evolution_ticks = 30;
            cfg.drake.civilization_longevity_myr = 250.0;
            cfg.panspermia.max_reach_ly = reach;
            cfg.panspermia.speed_c = 0.002;
            cfg.panspermia.seeding_probability_per_target = 0.16;
            cfg.panspermia.max_targets_per_donor_per_tick = 10;

            let mut sim = SimulationState::new(GalaxySeed::new(42), cfg);
            sim.advance_ticks(300);
            let end = sim.history().last().unwrap();

            let abio = end.cumulative_abiogenesis_stars;
            let pans = end.cumulative_panspermia_stars;
            let winner = if pans > abio {
                "PANSP"
            } else if abio > pans {
                "ABIO"
            } else {
                "TIE"
            };
            print!(" | {:<21}", format!("{abio:>5}/{pans:<5} [{winner}]"));
        }
        println!();
    }
    println!(
        "\n    Sweep completed (16 galaxy runs x 300 ticks) in {:.2?}\n",
        sweep_t0.elapsed()
    );
}

/// Benchmarks a 10,000,000-star galaxy run to verify the 16-byte StarRecord budget (~160 MB),
/// multi-core aeon stepping throughput, backward-scrubbed glossary query latency, and
/// on-demand system expansion at full scale.
fn run_10m_scale_profile() {
    println!("[2] 10,000,000-Star Scale Profile (100 ticks = 1.00 Gyr)");

    let mut cfg = SimConfig::default();
    cfg.sfr.peak_stars_per_tick = 185_000;
    cfg.sfr.initial_burst_stars = 500_000;
    cfg.sfr.peak_time_gyr = 0.8;
    cfg.metallicity.initial_metallicity = 0.18;
    // Keep donor count moderate so panspermia tests real neighbor queries without saturating 100% of sectors
    cfg.drake.f_l = 0.08;
    cfg.drake.f_i = 0.35;
    cfg.drake.f_c = 0.45;
    cfg.drake.min_evolution_ticks = 25;

    let t0 = Instant::now();
    let mut sim = SimulationState::new(GalaxySeed::new(2026), cfg);
    let init_dt = t0.elapsed();

    let step_t0 = Instant::now();
    sim.advance_ticks(100);
    let step_dt = step_t0.elapsed();

    let n_stars = sim.stars().len();
    let star_bytes_mb = (n_stars * std::mem::size_of::<StarRecord>()) as f64 / (1024.0 * 1024.0);
    let last = sim.history().last().unwrap();

    println!(
        "    Init: {:.2?} | 100 aeon ticks: {:.2?} ({:.2} ms/tick)",
        init_dt,
        step_dt,
        step_dt.as_secs_f64() * 1000.0 / 100.0
    );
    println!(
        "    Total stars: {} ({} living) | StarRecord array: {:.2} MB (16 B/star)",
        n_stars, last.living_stars, star_bytes_mb
    );
    println!(
        "    Throughput: {:.2}M stars/sec | Mean Z: {:.3} Z_sun | Active Life: Abio={} Pansp={} SF={}",
        (n_stars as f64 / step_dt.as_secs_f64()) / 1_000_000.0,
        last.mean_metallicity,
        last.active_abiogenesis_stars,
        last.active_panspermia_stars,
        last.active_spacefaring_stars
    );

    // Parallel backward-scrubbed glossary query at tick 50
    let scrub_tick = 50u16;
    let q = GlossaryQuery {
        solvent_mask: SolventFlags::WATER,
        origin: Some(OriginType::Abiogenesis),
        min_planet_bucket: Some(3),
        limit: 25,
        ..Default::default()
    };
    let q_t0 = Instant::now();
    let res = filter_glossary(&sim, scrub_tick, &q);
    let q_dt = q_t0.elapsed();

    println!(
        "    Scrub query @ tick {} across {} stars: {} matches in {:.2?}",
        scrub_tick, n_stars, res.total_matches, q_dt
    );

    if let Some(first) = res.entries.first() {
        let e_t0 = Instant::now();
        let sys = expand_system_from_sim(&sim, first.star_index as usize, scrub_tick).unwrap();
        let e_dt = e_t0.elapsed();
        println!(
            "    expand_system({}): {} | {} planets | materialized in {:.2?}",
            sys.star.designation,
            sys.star.spectral_label,
            sys.planets.len(),
            e_dt
        );
    }
}
