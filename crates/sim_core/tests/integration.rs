use sim_core::{
    GalacticRegion, GalaxySeed, GlossaryQuery, GlossarySort, LifeFilter, LifecycleStage,
    OriginType, SavedRunConfig, SimConfig, SimulationState, SolventFlags, SpectralClass, StarId,
    StarRecord, expand_system, expand_system_from_sim, filter_glossary, sample_map_markers,
};

#[test]
fn star_record_and_id_memory_budget() {
    assert_eq!(std::mem::size_of::<StarId>(), 8);
    assert_eq!(std::mem::size_of::<StarRecord>(), 16);
}

#[test]
fn deterministic_across_identical_seeds() {
    let mut cfg = SimConfig::default();
    cfg.sfr.peak_stars_per_tick = 150;
    cfg.sfr.initial_burst_stars = 200;

    let mut a = SimulationState::new(GalaxySeed::new(42_007), cfg.clone());
    let mut b = SimulationState::new(GalaxySeed::new(42_007), cfg);

    a.advance_ticks(120);
    b.advance_ticks(120);

    assert_eq!(a.stars(), b.stars());
    assert_eq!(a.history().len(), b.history().len());

    let last_a = a.history().last().unwrap();
    let last_b = b.history().last().unwrap();
    assert_eq!(last_a.total_stars_born, last_b.total_stars_born);
    assert_eq!(last_a.living_stars, last_b.living_stars);
    assert_eq!(
        last_a.cumulative_abiogenesis_stars,
        last_b.cumulative_abiogenesis_stars
    );
    assert_eq!(
        last_a.cumulative_panspermia_stars,
        last_b.cumulative_panspermia_stars
    );
    assert_eq!(
        last_a.cumulative_spacefaring_stars,
        last_b.cumulative_spacefaring_stars
    );
}

#[test]
fn different_seeds_diverge() {
    let mut cfg = SimConfig::default();
    cfg.sfr.peak_stars_per_tick = 100;
    cfg.sfr.initial_burst_stars = 100;

    let mut a = SimulationState::new(GalaxySeed::new(1), cfg.clone());
    let mut b = SimulationState::new(GalaxySeed::new(2), cfg);
    a.advance_ticks(40);
    b.advance_ticks(40);

    assert_ne!(a.stars(), b.stars());
}

#[test]
fn metallicity_enrichment_rises_over_aeons() {
    let mut cfg = SimConfig::default();
    cfg.sfr.peak_stars_per_tick = 400;
    cfg.sfr.initial_burst_stars = 500;
    let initial_z = cfg.metallicity.initial_metallicity;

    let mut sim = SimulationState::new(GalaxySeed::new(9001), cfg);
    sim.advance_ticks(80);

    let total_sn: u64 = sim.history().iter().map(|h| h.supernovae_this_tick).sum();
    let final_z = sim.history().last().unwrap().mean_metallicity;

    assert!(total_sn > 0, "expected supernovae across 80 ticks");
    assert!(
        final_z > initial_z,
        "expected metallicity ({final_z}) to rise above initial ({initial_z})"
    );
}

#[test]
fn backward_scrubbing_is_exact_and_non_destructive() {
    let mut cfg = SimConfig::default();
    cfg.sfr.peak_stars_per_tick = 180;
    cfg.sfr.initial_burst_stars = 250;
    // Disable sterilization recolonization overwrite so StarRecord matches EpochSummary 1:1
    cfg.hazards.supernova_sterilization_rate = 0.0;
    cfg.drake.f_l = 0.40;
    cfg.drake.f_i = 0.70;
    cfg.drake.f_c = 0.75;
    cfg.drake.civilization_longevity_myr = 80.0; // Short L = 8 ticks so expirations happen during test!
    cfg.drake.min_evolution_ticks = 15;

    let mut sim = SimulationState::new(GalaxySeed::new(777), cfg);
    sim.advance_ticks(120);
    let max_tick = sim.generated_max_tick();
    assert_eq!(max_tick, 120);

    // Scrub backward to multiple historical ticks and verify exact agreement with EpochSummary
    for view_tick in [0u16, 15, 50, 90, 120] {
        let summary = sim.summary_at(view_tick).unwrap();

        let living = filter_glossary(&sim, view_tick, &GlossaryQuery { limit: 10, ..Default::default() });
        assert_eq!(
            living.total_matches as u64, summary.living_stars,
            "living star mismatch at tick {view_tick}"
        );

        let abio = filter_glossary(
            &sim,
            view_tick,
            &GlossaryQuery {
                origin: Some(OriginType::Abiogenesis),
                limit: 10,
                ..Default::default()
            },
        );
        assert_eq!(
            abio.total_matches as u64, summary.active_abiogenesis_stars,
            "abiogenesis mismatch at tick {view_tick}"
        );

        let pans = filter_glossary(
            &sim,
            view_tick,
            &GlossaryQuery {
                origin: Some(OriginType::Panspermia),
                limit: 10,
                ..Default::default()
            },
        );
        assert_eq!(
            pans.total_matches as u64, summary.active_panspermia_stars,
            "panspermia mismatch at tick {view_tick}"
        );

        let sf = filter_glossary(
            &sim,
            view_tick,
            &GlossaryQuery {
                spacefaring: Some(true),
                limit: 10,
                ..Default::default()
            },
        );
        assert_eq!(
            sf.total_matches as u64, summary.active_spacefaring_stars,
            "spacefaring mismatch at tick {view_tick}"
        );
    }

    // Scrubbing past generated_max_tick yields empty safely
    let future = filter_glossary(&sim, max_tick + 1, &GlossaryQuery::default());
    assert_eq!(future.total_matches, 0);
    assert!(future.entries.is_empty());

    // Continuing forward does not lose earlier history
    let snap_50_before = sim.summary_at(50).unwrap().living_stars;
    sim.advance_ticks(20);
    assert_eq!(sim.generated_max_tick(), 140);
    assert_eq!(sim.summary_at(50).unwrap().living_stars, snap_50_before);
}

#[test]
fn abiogenesis_dominant_vs_panspermia_dominant_regimes() {
    // 1. Abiogenesis-dominant regime
    let mut abio_cfg = SimConfig::abiogenesis_dominant_preset();
    abio_cfg.sfr.peak_stars_per_tick = 400;
    abio_cfg.sfr.initial_burst_stars = 600;
    let mut abio_sim = SimulationState::new(GalaxySeed::new(10101), abio_cfg);
    abio_sim.advance_ticks(260);
    let abio_end = abio_sim.history().last().unwrap();

    assert!(
        abio_end.cumulative_abiogenesis_stars > 50,
        "expected abundant abiogenesis, got {} (panspermia={})",
        abio_end.cumulative_abiogenesis_stars,
        abio_end.cumulative_panspermia_stars
    );
    assert!(
        abio_end.cumulative_abiogenesis_stars > abio_end.cumulative_panspermia_stars * 3,
        "expected abiogenesis ({}) to dominate panspermia ({})",
        abio_end.cumulative_abiogenesis_stars,
        abio_end.cumulative_panspermia_stars
    );

    // 2. Panspermia-dominant regime
    let mut pans_cfg = SimConfig::panspermia_dominant_preset();
    pans_cfg.sfr.peak_stars_per_tick = 350;
    pans_cfg.sfr.initial_burst_stars = 800;
    // Slightly higher early metallicity so early planets form quickly for the test window
    pans_cfg.metallicity.initial_metallicity = 0.25;
    let mut pans_sim = SimulationState::new(GalaxySeed::new(20202), pans_cfg);
    pans_sim.advance_ticks(260);
    let pans_end = pans_sim.history().last().unwrap();

    assert!(
        pans_end.cumulative_abiogenesis_stars > 0,
        "need at least one initial abiogenesis spark to seed panspermia"
    );
    assert!(
        pans_end.cumulative_panspermia_stars > pans_end.cumulative_abiogenesis_stars,
        "expected panspermia ({}) to overtake natural abiogenesis ({}) in panspermia preset",
        pans_end.cumulative_panspermia_stars,
        pans_end.cumulative_abiogenesis_stars
    );
}

#[test]
fn multi_medium_solvents_all_emerge() {
    let mut cfg = SimConfig::default();
    cfg.sfr.peak_stars_per_tick = 300;
    cfg.sfr.initial_burst_stars = 500;
    cfg.metallicity.initial_metallicity = 0.3;

    let mut sim = SimulationState::new(GalaxySeed::new(5555), cfg);
    sim.advance_ticks(30);
    let t = sim.current_tick();

    let water = filter_glossary(
        &sim,
        t,
        &GlossaryQuery {
            solvent_mask: SolventFlags::WATER,
            limit: 5,
            ..Default::default()
        },
    );
    let methane = filter_glossary(
        &sim,
        t,
        &GlossaryQuery {
            solvent_mask: SolventFlags::METHANE,
            limit: 5,
            ..Default::default()
        },
    );
    let subsurface = filter_glossary(
        &sim,
        t,
        &GlossaryQuery {
            solvent_mask: SolventFlags::SUBSURFACE,
            limit: 5,
            ..Default::default()
        },
    );

    assert!(water.total_matches > 0, "expected water Goldilocks systems");
    assert!(methane.total_matches > 0, "expected methane Goldilocks systems");
    assert!(
        subsurface.total_matches > 0,
        "expected subsurface brine systems"
    );
}

#[test]
fn expand_system_matches_record_and_scrubs_biosphere() {
    let mut cfg = SimConfig::default();
    cfg.sfr.peak_stars_per_tick = 200;
    cfg.sfr.initial_burst_stars = 400;
    cfg.metallicity.initial_metallicity = 0.35;
    cfg.drake.f_l = 0.60;
    cfg.drake.f_i = 0.75;
    cfg.drake.f_c = 0.80;
    cfg.drake.min_evolution_ticks = 10;

    let mut sim = SimulationState::new(GalaxySeed::new(8888), cfg);
    sim.advance_ticks(100);
    let t = sim.current_tick();

    // Find a living spacefaring star
    let sf_res = filter_glossary(
        &sim,
        t,
        &GlossaryQuery {
            spacefaring: Some(true),
            limit: 5,
            ..Default::default()
        },
    );
    assert!(
        !sf_res.entries.is_empty(),
        "expected at least one spacefaring star"
    );

    let entry = &sf_res.entries[0];
    let rec = sim.stars()[entry.star_index as usize];
    let sys_now = expand_system_from_sim(&sim, entry.star_index as usize, t).unwrap();

    assert_eq!(sys_now.star.spectral_class, rec.spectral_class());
    assert_eq!(sys_now.star.lifecycle, LifecycleStage::MainSequence);
    assert_eq!(sys_now.origin_at_tick, entry.origin_at_tick);
    assert!(sys_now.is_spacefaring_at_tick);
    assert_eq!(
        StarRecord::bucket_planet_count(sys_now.planets.len() as u8),
        rec.planet_count_bucket()
    );
    assert!(
        sys_now.planets.iter().any(|p| p.is_spacefaring_home),
        "expected a planet hosting the spacefaring biosphere"
    );

    // Pure stateless expand_system produces identical planet count & orbits
    let stateless = expand_system(sim.seed(), entry.star_id, t, sim.config());
    assert_eq!(stateless.planets.len(), sys_now.planets.len());
    for (a, b) in stateless.planets.iter().zip(sys_now.planets.iter()) {
        assert!((a.semi_major_axis_au - b.semi_major_axis_au).abs() < 1e-9);
        assert_eq!(a.solvent_flags, b.solvent_flags);
    }

    // Scrub to birth tick (before origin_tick if origin occurred after birth)
    if let Some(orig_t) = rec.origin_tick() {
        if orig_t > rec.birth_tick {
            let earlier = orig_t - 1;
            let sys_early = expand_system_from_sim(&sim, entry.star_index as usize, earlier).unwrap();
            assert_eq!(sys_early.origin_at_tick, OriginType::None);
            assert!(!sys_early.is_spacefaring_at_tick);
            assert!(
                sys_early
                    .planets
                    .iter()
                    .all(|p| matches!(p.biosphere_origin, OriginType::None))
            );
        }
    }

    // Verify dead star expands into a Remnant
    if let Some((dead_idx, _)) = sim
        .stars()
        .iter()
        .enumerate()
        .find(|(_, r)| r.death_tick <= t)
    {
        let dead_sys = expand_system_from_sim(&sim, dead_idx, t).unwrap();
        assert!(matches!(dead_sys.star.lifecycle, LifecycleStage::Remnant(_)));
    }
}

#[test]
fn glossary_filters_pagination_and_map_markers() {
    let mut cfg = SimConfig::default();
    cfg.sfr.peak_stars_per_tick = 250;
    cfg.sfr.initial_burst_stars = 300;
    let mut sim = SimulationState::new(GalaxySeed::new(31415), cfg);
    sim.advance_ticks(40);
    let t = sim.current_tick();

    // Filter only G and K stars in the bulge without life
    let q = GlossaryQuery {
        spectral_mask: SpectralClass::G.bit() | SpectralClass::K.bit(),
        life_status: LifeFilter::NoLife,
        region: Some(GalacticRegion::Bulge),
        offset: 0,
        limit: 25,
        ..Default::default()
    };

    let page1 = filter_glossary(&sim, t, &q);
    assert!(page1.total_matches > 0);
    for e in &page1.entries {
        assert!(matches!(e.spectral_class, SpectralClass::G | SpectralClass::K));
        assert_eq!(e.origin_at_tick, OriginType::None);
        assert_eq!(e.region, GalacticRegion::Bulge);
    }

    if page1.total_matches > 25 {
        let mut q2 = q.clone();
        q2.offset = 25;
        let page2 = filter_glossary(&sim, t, &q2);
        assert_eq!(page2.total_matches, page1.total_matches);
        assert_ne!(page1.entries[0].star_id, page2.entries[0].star_id);
    }

    let (total, markers) = sample_map_markers(&sim, t, &q, 50);
    assert_eq!(total, page1.total_matches);
    assert!(markers.len() <= 50);
    assert!(!markers.is_empty());

    // Verify new intuitive filter fields: min_planet_bucket and any_spiral_arm
    let arms_q = GlossaryQuery {
        any_spiral_arm: true,
        min_planet_bucket: Some(3), // 4+ planets
        limit: 20,
        ..Default::default()
    };
    assert!(arms_q.has_active_filters());
    let arms_res = filter_glossary(&sim, t, &arms_q);
    assert!(arms_res.total_matches > 0);
    for e in &arms_res.entries {
        assert!(matches!(e.region, GalacticRegion::SpiralArm(_)));
        assert!(e.planet_count_bucket >= 3);
    }
}

#[test]
fn panspermia_lineage_and_wavefronts_scrub_accurately() {
    let mut cfg = SimConfig::panspermia_dominant_preset();
    cfg.sfr.peak_stars_per_tick = 350;
    cfg.sfr.initial_burst_stars = 800;
    cfg.metallicity.initial_metallicity = 0.25;
    let max_reach = cfg.panspermia.max_reach_ly;

    let mut sim = SimulationState::new(GalaxySeed::new(20202), cfg);
    sim.advance_ticks(260);
    let t = sim.current_tick();

    let links = sim.panspermia_links();
    assert!(!links.is_empty(), "expected recorded panspermia links");
    // Links must be sorted non-decreasingly by tick
    assert!(links.windows(2).all(|w| w[0].tick <= w[1].tick));

    // Pick a panspermia world and verify donor provenance & ancestor chain
    let link = *links.last().unwrap();
    let sys = expand_system_from_sim(&sim, link.target_index as usize, t).unwrap();
    let donor_info = sys.panspermia_donor.expect("expected donor info on panspermia target");
    assert_eq!(donor_info.donor_index, link.donor_index);
    assert!(donor_info.distance_ly <= max_reach + 1.0);

    // Scrubbing strictly before link.tick hides the donor link
    if link.tick > 0 {
        let earlier = link.tick - 1;
        assert!(sim.donor_of(link.target_index as usize, earlier).is_none());
        assert!(sim.panspermia_links_up_to(earlier).len() < links.len());
    }

    let chain = sim.lineage_chain(link.target_index as usize, t);
    assert!(!chain.is_empty());

    // Active donor wavefronts exist at tick t and are empty at tick 0
    assert!(sim.active_donor_wavefronts(0).is_empty());
    assert!(!sim.active_donor_wavefronts(t).is_empty());
}

#[test]
fn glossary_sorting_csv_export_and_exomoons_work() {
    let mut cfg = SimConfig::default();
    cfg.sfr.peak_stars_per_tick = 250;
    cfg.sfr.initial_burst_stars = 500;
    cfg.metallicity.initial_metallicity = 0.35;
    cfg.drake.f_l = 0.50;

    let mut sim = SimulationState::new(GalaxySeed::new(4242), cfg);
    sim.advance_ticks(90);
    let t = sim.current_tick();

    // EarliestLife puts living biospheres first sorted by ascending origin_tick
    let earliest = filter_glossary(
        &sim,
        t,
        &GlossaryQuery {
            sort: GlossarySort::EarliestLife,
            limit: 15,
            ..Default::default()
        },
    );
    assert!(!earliest.entries.is_empty());
    let living_ticks: Vec<u16> = earliest
        .entries
        .iter()
        .filter_map(|e| e.origin_tick)
        .collect();
    assert!(!living_ticks.is_empty());
    assert!(living_ticks.windows(2).all(|w| w[0] <= w[1]));

    // MostPlanets sorts descending
    let most_pl = filter_glossary(
        &sim,
        t,
        &GlossaryQuery {
            sort: GlossarySort::MostPlanets,
            limit: 20,
            ..Default::default()
        },
    );
    assert!(most_pl
        .entries
        .windows(2)
        .all(|w| w[0].planet_count_bucket >= w[1].planet_count_bucket));

    // CSV export has header + (t + 1) rows
    let csv = sim.export_history_csv();
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines.len(), (t as usize) + 2);
    assert!(lines[0].starts_with("tick,time_gyr,"));

    // Exomoons emerge on expanded systems, including habitable subsurface/methane exomoons
    let mut total_moons = 0usize;
    let mut habitable_moons = 0usize;
    for idx in 0..sim.stars().len().min(300) {
        let sys = expand_system_from_sim(&sim, idx, t).unwrap();
        for p in &sys.planets {
            total_moons += p.moons.len();
            habitable_moons += p.moons.iter().filter(|m| !m.solvent_flags.is_empty()).count();
        }
    }
    assert!(total_moons > 20, "expected generated moons, got {total_moons}");
    assert!(
        habitable_moons > 0,
        "expected at least one habitable exomoon across 300 systems"
    );
}

#[test]
fn drake_factors_and_longevity_expiration_are_accurate() {
    // 1. f_p = 0 -> zero planetary systems
    let mut no_planets = SimConfig::default();
    no_planets.sfr.peak_stars_per_tick = 80;
    no_planets.sfr.initial_burst_stars = 100;
    no_planets.drake.f_p = 0.0;
    let mut sim_np = SimulationState::new(GalaxySeed::new(10), no_planets);
    sim_np.advance_ticks(15);
    assert_eq!(sim_np.history().last().unwrap().planetary_living_stars, 0);
    assert_eq!(sim_np.history().last().unwrap().habitable_living_stars, 0);

    // 2. f_c = 0 -> abiogenesis arises, but zero spacefaring civilizations
    let mut no_comm = SimConfig::default();
    no_comm.sfr.peak_stars_per_tick = 150;
    no_comm.sfr.initial_burst_stars = 300;
    no_comm.metallicity.initial_metallicity = 0.35;
    no_comm.drake.f_l = 0.50;
    no_comm.drake.f_i = 0.80;
    no_comm.drake.f_c = 0.0;
    no_comm.drake.min_evolution_ticks = 10;
    let mut sim_nc = SimulationState::new(GalaxySeed::new(11), no_comm);
    sim_nc.advance_ticks(80);
    let end_nc = sim_nc.history().last().unwrap();
    assert!(end_nc.cumulative_abiogenesis_stars > 20);
    assert_eq!(end_nc.cumulative_spacefaring_stars, 0);

    // 3. Short L (30 Myr = 3 ticks) causes civilizations to expire cleanly + exact DrakeSnapshot
    let mut short_l = SimConfig::default();
    short_l.sfr.peak_stars_per_tick = 200;
    short_l.sfr.initial_burst_stars = 400;
    short_l.metallicity.initial_metallicity = 0.35;
    short_l.drake.f_l = 0.65;
    short_l.drake.f_i = 0.80;
    short_l.drake.f_c = 0.85;
    short_l.drake.min_evolution_ticks = 10;
    short_l.drake.civilization_longevity_myr = 30.0; // L = 3 ticks
    short_l.hazards.supernova_sterilization_rate = 0.0;
    let mut sim_l = SimulationState::new(GalaxySeed::new(12), short_l);
    sim_l.advance_ticks(100);
    let end_l = sim_l.history().last().unwrap();
    assert!(
        end_l.cumulative_spacefaring_stars > 20,
        "expected many civs born"
    );
    assert!(
        end_l.active_spacefaring_stars < end_l.cumulative_spacefaring_stars,
        "expected early civilizations to expire after L=30 Myr (active={}, cum={})",
        end_l.active_spacefaring_stars,
        end_l.cumulative_spacefaring_stars
    );

    let snap = sim_l.drake_snapshot(100);
    assert!(snap.r_star_per_gyr > 0.0);
    assert!(snap.f_p_realized > 0.1 && snap.f_p_realized <= 1.0);
    assert!(snap.n_e_realized > 0.0 && snap.n_e_realized <= 1.0);
    assert!(snap.n_drake_analytical > 0.0);
    assert_eq!(snap.n_simulated_active, end_l.active_spacefaring_stars);
}

#[test]
fn red_giant_migration_supernova_events_and_saved_config_work() {
    let mut cfg = SimConfig::default();
    cfg.sfr.peak_stars_per_tick = 350;
    cfg.sfr.initial_burst_stars = 600;
    cfg.metallicity.initial_metallicity = 0.35;
    cfg.drake.f_l = 0.60;
    cfg.hazards.supernova_sterilization_rate = 0.25; // high enough to trigger observable sterilizations

    // SavedRunConfig JSON round-trip
    let saved = SavedRunConfig {
        seed: 777,
        target_ticks: 150,
        config: cfg.clone(),
    };
    let json = saved.to_json_pretty().expect("serialize saved config");
    let loaded = SavedRunConfig::from_json(&json).expect("deserialize saved config");
    assert_eq!(loaded.seed, 777);
    assert_eq!(loaded.target_ticks, 150);
    assert!((loaded.config.drake.f_l - 0.60).abs() < 1e-6);

    let mut sim = SimulationState::new(GalaxySeed::new(777), cfg);
    sim.advance_ticks(150);
    let t = sim.current_tick();

    // Supernova events recorded and scrubbable
    let sn_recent = sim.recent_supernovae_at(t, 20);
    assert!(!sn_recent.is_empty(), "expected recent core-collapse supernovae");
    assert!(sn_recent.iter().all(|e| e.tick <= t && e.tick >= t.saturating_sub(20)));

    // Find an A/F/B star entering its Red Giant phase (age >= 90% of lifetime, M < 8 M_sun)
    let mut found_rgb = false;
    for (idx, rec) in sim.stars().iter().enumerate() {
        if rec.death_tick < u16::MAX && rec.death_tick > rec.birth_tick + 20 {
            let rgb_tick = rec.birth_tick + ((rec.death_tick - rec.birth_tick) as f32 * 0.96) as u16;
            if rgb_tick <= t && rgb_tick < rec.death_tick {
                let sys_early = expand_system_from_sim(&sim, idx, rec.birth_tick + 1).unwrap();
                let sys_rgb = expand_system_from_sim(&sim, idx, rgb_tick).unwrap();
                if matches!(sys_rgb.star.lifecycle, LifecycleStage::RedGiant) {
                    assert!(
                        sys_rgb.star.luminosity_solar > sys_early.star.luminosity_solar * 5.0,
                        "expected Red Giant luminosity expansion"
                    );
                    assert!(
                        sys_rgb.habitable_zones.water_outer_au
                            > sys_early.habitable_zones.water_outer_au * 2.0,
                        "expected outward HZ migration during Red Giant phase"
                    );
                    found_rgb = true;
                    break;
                }
            }
        }
    }
    assert!(found_rgb, "expected at least one star passing through RedGiant phase");

    // Sterilized filter returns only stars sterilized on or before tick t
    let ster = filter_glossary(
        &sim,
        t,
        &GlossaryQuery {
            sterilized_only: true,
            limit: 10,
            ..Default::default()
        },
    );
    for e in &ster.entries {
        assert!(sim.star_was_sterilized_at(e.star_index as usize, t));
    }
}
