//! Stellar astrophysics: Kroupa IMF, mass-luminosity-lifetime laws, SFR curves,
//! elemental enrichment, blackbody color, and remnant classification.

use rand::RngCore;
use serde::{Deserialize, Serialize};

use crate::config::{MetallicityConfig, StarFormationConfig};
use crate::ids::{GalaxySeed, StarId};
use crate::record::{RemnantKind, SpectralClass};
use crate::rng::DetRng;

/// Solar physical constants for unit conversions.
pub const SOLAR_RADIUS_KM: f64 = 695_700.0;
pub const AU_IN_KM: f64 = 149_597_870.7;
pub const EARTH_RADIUS_KM: f64 = 6_371.0;

/// Derived physical properties of a main-sequence star.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct StarPhysics {
    pub mass_solar: f32,
    pub luminosity_solar: f32,
    pub radius_solar: f32,
    pub effective_temp_k: f32,
    pub spectral_class: SpectralClass,
    pub spectral_subtype: u8,
    pub lifetime_gyr: f32,
    pub lifetime_ticks: u16,
    pub remnant_kind: RemnantKind,
    pub rgb_color: [f32; 3],
}

/// Bulk mass-fraction elemental composition of a star's birth cloud.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ElementalComposition {
    /// Metallicity in solar units (`Z / Z_sun`).
    pub metallicity_solar: f32,
    /// Logarithmic iron-to-hydrogen abundance `[Fe/H]`.
    pub fe_h: f32,
    /// Hydrogen mass fraction `X`.
    pub hydrogen: f32,
    /// Helium mass fraction `Y`.
    pub helium: f32,
    /// Oxygen mass fraction.
    pub oxygen: f32,
    /// Carbon mass fraction.
    pub carbon: f32,
    /// Neon mass fraction.
    pub neon: f32,
    /// Iron-peak mass fraction.
    pub iron: f32,
    /// Remaining heavy elements (Si, Mg, N, S, etc.).
    pub other_metals: f32,
}

impl ElementalComposition {
    pub fn from_metallicity_solar(z_solar: f32) -> Self {
        let z_solar = z_solar.max(1e-4);
        let z_mass = (z_solar * 0.0134).clamp(1e-6, 0.12);
        let y_mass = (0.248 + 1.5 * z_mass).clamp(0.24, 0.42);
        let x_mass = (1.0 - y_mass - z_mass).max(0.45);
        let fe_h = z_solar.log10();

        Self {
            metallicity_solar: z_solar,
            fe_h,
            hydrogen: x_mass,
            helium: y_mass,
            oxygen: z_mass * 0.45,
            carbon: z_mass * 0.20,
            neon: z_mass * 0.10,
            iron: z_mass * 0.10,
            other_metals: z_mass * 0.15,
        }
    }
}

/// Exact inverse-CDF Kroupa (2001) broken power-law IMF over `[0.08, 100.0] M_sun`.
///
/// - `0.08 <= M < 0.50`: `dN/dM ∝ M^-1.3`
/// - `0.50 <= M <= 100.0`: `dN/dM ∝ M^-2.3`
#[inline]
pub fn sample_kroupa_imf(rng: &mut impl RngCore) -> f32 {
    const M_MIN: f64 = 0.08;
    const M_BREAK: f64 = 0.50;
    const M_MAX: f64 = 100.0;

    // Precomputed segment integrals:
    // I1 = (M_BREAK^(-0.3) - M_MIN^(-0.3)) / (-0.3)
    // I2 = M_BREAK * (M_MAX^(-1.3) - M_BREAK^(-1.3)) / (-1.3)
    const POW1_MIN: f64 = 2.133_845_026_180_801; // 0.08^-0.3
    const POW1_BRK: f64 = 1.231_144_413_344_916_3; // 0.50^-0.3
    const I1: f64 = (POW1_MIN - POW1_BRK) / 0.3;

    const POW2_BRK: f64 = 2.462_288_826_689_832_6; // 0.50^-1.3
    const POW2_MAX: f64 = 0.002_511_886_431_509_58; // 100.0^-1.3
    const I2: f64 = M_BREAK * (POW2_BRK - POW2_MAX) / 1.3;

    const P1: f64 = I1 / (I1 + I2);

    let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let m = if u < P1 {
        let t = u / P1;
        let val = POW1_MIN + t * (POW1_BRK - POW1_MIN);
        val.powf(-1.0 / 0.3)
    } else {
        let t = (u - P1) / (1.0 - P1);
        let val = POW2_BRK + t * (POW2_MAX - POW2_BRK);
        val.powf(-1.0 / 1.3)
    };

    m.clamp(M_MIN, M_MAX) as f32
}

/// Piecewise main-sequence luminosity `L / L_sun` from stellar mass `M / M_sun`.
#[inline]
pub fn main_sequence_luminosity(mass_solar: f32) -> f32 {
    let m = mass_solar as f64;
    let l = if m < 0.43 {
        0.23 * m.powf(2.3)
    } else if m < 2.0 {
        m.powf(4.0)
    } else if m < 55.0 {
        1.4 * m.powf(3.5)
    } else {
        32_000.0 * m
    };
    l as f32
}

/// Main-sequence radius `R / R_sun` from stellar mass `M / M_sun`.
#[inline]
pub fn main_sequence_radius(mass_solar: f32) -> f32 {
    let m = mass_solar as f64;
    let r = if m < 1.0 {
        m.powf(0.8)
    } else {
        m.powf(0.57)
    };
    r as f32
}

/// Main-sequence lifetime in Gyr (`~10 Gyr * M / L`, aligned with `M^-2.5` for solar-type stars).
#[inline]
pub fn main_sequence_lifetime_gyr(mass_solar: f32, luminosity_solar: f32) -> f32 {
    let life = 10.0 * (mass_solar as f64) / (luminosity_solar as f64).max(1e-8);
    life.clamp(0.002, 10_000.0) as f32
}

/// Classifies a star's spectral class and numeric subtype (`0..=9`) from stellar mass.
#[inline]
pub fn classify_spectral(mass_solar: f32) -> (SpectralClass, u8) {
    let (class, lo, hi) = if mass_solar >= 16.0 {
        (SpectralClass::O, 16.0, 100.0)
    } else if mass_solar >= 2.1 {
        (SpectralClass::B, 2.1, 16.0)
    } else if mass_solar >= 1.4 {
        (SpectralClass::A, 1.4, 2.1)
    } else if mass_solar >= 1.04 {
        (SpectralClass::F, 1.04, 1.4)
    } else if mass_solar >= 0.80 {
        (SpectralClass::G, 0.80, 1.04)
    } else if mass_solar >= 0.45 {
        (SpectralClass::K, 0.45, 0.80)
    } else {
        (SpectralClass::M, 0.08, 0.45)
    };

    // Higher mass within a class = hotter = lower subtype digit (0 is hottest, 9 is coolest).
    let frac = ((mass_solar - lo) / (hi - lo).max(1e-5)).clamp(0.0, 0.999);
    let subtype = ((1.0 - frac) * 10.0).floor().clamp(0.0, 9.0) as u8;
    (class, subtype)
}

/// Remnant end-state determined by initial stellar mass.
#[inline]
pub const fn classify_remnant(mass_solar: f32) -> RemnantKind {
    if mass_solar >= 20.0 {
        RemnantKind::BlackHole
    } else if mass_solar >= 8.0 {
        RemnantKind::NeutronStar
    } else {
        RemnantKind::WhiteDwarf
    }
}

/// Approximate linear-sRGB star color from effective temperature (Tanner Helland curve).
pub fn blackbody_rgb(temp_k: f32) -> [f32; 3] {
    let t = (temp_k.clamp(1_800.0, 40_000.0)) / 100.0;

    let r = if t <= 66.0 {
        255.0
    } else {
        (329.698_73 * (t - 60.0).powf(-0.133_204_76)).clamp(0.0, 255.0)
    };

    let g = if t <= 66.0 {
        (99.470_8 * t.ln() - 161.119_57).clamp(0.0, 255.0)
    } else {
        (288.122_16 * (t - 60.0).powf(-0.075_514_85)).clamp(0.0, 255.0)
    };

    let b = if t >= 66.0 {
        255.0
    } else if t <= 19.0 {
        0.0
    } else {
        (138.517_73 * (t - 10.0).ln() - 305.044_8).clamp(0.0, 255.0)
    };

    [r / 255.0, g / 255.0, b / 255.0]
}

/// Deterministically derives a star's complete main-sequence physics from `(seed, star_id)`.
pub fn derive_star_physics(seed: GalaxySeed, star_id: StarId, tick_myr: f32) -> StarPhysics {
    let mut rng = DetRng::for_star(seed, star_id);
    let mass_solar = sample_kroupa_imf(&mut rng);
    let luminosity_solar = main_sequence_luminosity(mass_solar);
    let radius_solar = main_sequence_radius(mass_solar);
    let effective_temp_k =
        (5772.0 * ((luminosity_solar as f64) / ((radius_solar as f64).powi(2))).powf(0.25)) as f32;
    let (spectral_class, spectral_subtype) = classify_spectral(mass_solar);
    let lifetime_gyr = main_sequence_lifetime_gyr(mass_solar, luminosity_solar);
    let lifetime_ticks = ((lifetime_gyr as f64) * 1000.0 / (tick_myr as f64).max(0.1))
        .round()
        .clamp(1.0, u16::MAX as f64) as u16;
    let remnant_kind = classify_remnant(mass_solar);
    let rgb_color = blackbody_rgb(effective_temp_k);

    StarPhysics {
        mass_solar,
        luminosity_solar,
        radius_solar,
        effective_temp_k,
        spectral_class,
        spectral_subtype,
        lifetime_gyr,
        lifetime_ticks,
        remnant_kind,
        rgb_color,
    }
}

/// Normalized global cosmic Star Formation Rate curve in `[0.0, 1.0]`, peaking at `peak_time_gyr`.
pub fn sfr_curve_factor(time_gyr: f32, cfg: &StarFormationConfig) -> f32 {
    let t = time_gyr.max(0.05);
    let t_peak = cfg.peak_time_gyr.max(0.1);
    let p = cfg.rise_exponent.max(0.1);
    let tau = cfg.decay_timescale_gyr.max(0.2);

    // Smooth Madau-Dickinson-like rise-and-decay curve normalized so peak value ≈ 1.0.
    let raw = (t / t_peak).powf(p) * (-(t - t_peak).max(0.0) / tau).exp();
    if t <= t_peak {
        raw.clamp(0.05, 1.0)
    } else {
        // Blend smoothly past peak so there's no derivative kink at t_peak
        let decay = (-(t - t_peak) / tau).exp();
        let boost = (t / t_peak).powf(p * 0.25);
        (decay * boost).clamp(0.01, 1.0)
    }
}

/// Computes metallicity enrichment yield and supernova flag when a star of `mass_solar` dies.
#[inline]
pub fn death_enrichment(mass_solar: f32, cfg: &MetallicityConfig) -> (f32, bool) {
    if mass_solar >= 8.0 {
        let mass_scale = (mass_solar / 12.0).clamp(0.6, 3.5);
        (cfg.supernova_yield * mass_scale, true)
    } else if mass_solar >= 0.8 {
        let mass_scale = (mass_solar / 2.0).clamp(0.3, 2.0);
        (cfg.agb_yield * mass_scale, false)
    } else {
        (0.0, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kroupa_imf_produces_realistic_spectral_fractions() {
        let mut rng = DetRng::from_seed(12345);
        let n = 50_000;
        let mut counts = [0usize; 7];
        for _ in 0..n {
            let m = sample_kroupa_imf(&mut rng);
            let (cls, _) = classify_spectral(m);
            counts[cls.index()] += 1;
        }
        let m_frac = counts[SpectralClass::M.index()] as f64 / n as f64;
        let g_frac = counts[SpectralClass::G.index()] as f64 / n as f64;
        let ob_frac = (counts[SpectralClass::O.index()] + counts[SpectralClass::B.index()]) as f64
            / n as f64;
        let o_frac = counts[SpectralClass::O.index()] as f64 / n as f64;

        // Kroupa (2001) birth IMF fractions: M dwarfs ~72%, G stars ~4-5%, B+O ~3.7% at birth, O ~0.24%
        assert!(m_frac > 0.65 && m_frac < 0.80, "m_frac={m_frac}");
        assert!(g_frac > 0.02 && g_frac < 0.08, "g_frac={g_frac}");
        assert!(ob_frac > 0.02 && ob_frac < 0.05, "ob_frac={ob_frac}");
        assert!(o_frac < 0.005, "o_frac={o_frac}");
    }

    #[test]
    fn solar_mass_star_matches_sun_benchmarks() {
        let l = main_sequence_luminosity(1.0);
        let r = main_sequence_radius(1.0);
        let life = main_sequence_lifetime_gyr(1.0, l);
        assert!((l - 1.0).abs() < 0.01);
        assert!((r - 1.0).abs() < 0.01);
        assert!((life - 10.0).abs() < 0.1);
    }
}
