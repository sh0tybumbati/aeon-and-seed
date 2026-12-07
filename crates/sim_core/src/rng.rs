//! Portable deterministic hashing, fast Xoshiro256++ PRNG, and zero-stored-coordinate derivation.

use rand::RngCore;

use crate::config::GalaxyConfig;
use crate::ids::{GRID_X, GRID_Y, GRID_Z, GalacticRegion, GalaxySeed, SectorCoord, SectorId, StarId};

/// SplitMix64 mixing function (public domain by Sebastiano Vigna).
/// Used for domain-separated seed derivation and coordinate hashing.
#[inline]
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Mixes a sequence of `u64` domain components into a single high-entropy 64-bit hash.
#[inline]
pub const fn hash_u64_pair(a: u64, b: u64) -> u64 {
    splitmix64(a ^ splitmix64(b))
}

#[inline]
pub const fn hash_u64_triple(a: u64, b: u64, c: u64) -> u64 {
    splitmix64(hash_u64_pair(a, b) ^ splitmix64(c))
}

/// Converts a 64-bit hash into a uniform `f32` in `[0.0, 1.0)`.
#[inline]
pub fn hash_to_unit_f32(h: u64) -> f32 {
    // 24 bits of mantissa precision
    ((h >> 40) as u32) as f32 * (1.0 / ((1u32 << 24) as f32))
}

/// Converts a 64-bit hash into a uniform `f64` in `[0.0, 1.0)`.
#[inline]
pub fn hash_to_unit_f64(h: u64) -> f64 {
    // 53 bits of mantissa precision
    ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Portable, bit-exact Xoshiro256++ PRNG implementing `rand::RngCore`.
///
/// Unlike `SmallRng`, this generator is guaranteed identical across platforms,
/// architectures, and crate updates, while remaining fast enough for 100M+ star runs.
#[derive(Clone, Debug)]
pub struct DetRng {
    s: [u64; 4],
}

impl DetRng {
    pub fn from_seed(seed: u64) -> Self {
        let s0 = splitmix64(seed);
        let s1 = splitmix64(s0);
        let s2 = splitmix64(s1);
        let s3 = splitmix64(s2);
        Self { s: [s0, s1, s2, s3] }
    }

    /// Creates a domain-separated RNG stream from a `GalaxySeed`, a domain tag, and an entity key.
    #[inline]
    pub fn for_domain(galaxy_seed: GalaxySeed, domain: u64, key: u64) -> Self {
        Self::from_seed(hash_u64_triple(galaxy_seed.0, domain, key))
    }

    /// Creates the canonical star-generation RNG stream for a given `StarId`.
    /// Note: uses `coordinate_key()` so stellar properties depend only on `(seed, sector, local_index)`.
    #[inline]
    pub fn for_star(galaxy_seed: GalaxySeed, star_id: StarId) -> Self {
        Self::for_domain(galaxy_seed, DOMAIN_STAR_GEN, star_id.coordinate_key())
    }

    /// Creates the canonical planetary-system RNG stream for a given `StarId`.
    #[inline]
    pub fn for_planets(galaxy_seed: GalaxySeed, star_id: StarId) -> Self {
        Self::for_domain(galaxy_seed, DOMAIN_PLANET_GEN, star_id.coordinate_key())
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        hash_to_unit_f32(self.next_u64())
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        hash_to_unit_f64(self.next_u64())
    }
}

impl RngCore for DetRng {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        let mut chunks = dst.chunks_exact_mut(8);
        for chunk in &mut chunks {
            chunk.copy_from_slice(&self.next_u64().to_le_bytes());
        }
        let rem = chunks.into_remainder();
        if !rem.is_empty() {
            let tail = self.next_u64().to_le_bytes();
            rem.copy_from_slice(&tail[..rem.len()]);
        }
    }
}

/// Domain separation constants.
pub const DOMAIN_STAR_COORD: u64 = 0x5354_4152_434F_4F52; // "STARCOOR"
pub const DOMAIN_STAR_GEN: u64 = 0x5354_4152_4745_4E31; // "STARGEN1"
pub const DOMAIN_PLANET_GEN: u64 = 0x504C_414E_4554_4731; // "PLANETG1"
pub const DOMAIN_SECTOR_BIRTH: u64 = 0x5345_4354_4249_5254; // "SECTBIRT"
pub const DOMAIN_BIO_TICK: u64 = 0x4249_4F54_4943_4B31; // "BIOTICK1"
pub const DOMAIN_PANSPERMIA: u64 = 0x5041_4E53_5045_524D; // "PANSPERM"
pub const DOMAIN_HAZARD: u64 = 0x4841_5A41_5244_3031; // "HAZARD01"

/// Derives a star's deterministic 3D galactic coordinates `(x, y, z)` in light-years
/// directly from `(galaxy_seed, sector_coord, local_index)` with **0 bytes** of stored
/// per-star coordinate memory.
#[inline]
pub fn derive_star_position(
    seed: GalaxySeed,
    sector: SectorCoord,
    local_index: u32,
    galaxy: &GalaxyConfig,
) -> [f32; 3] {
    let key = ((sector.to_id().0 as u64) << 32) | (local_index as u64);
    let h0 = hash_u64_triple(seed.0, DOMAIN_STAR_COORD, key);
    let h1 = splitmix64(h0);
    let h2 = splitmix64(h1);

    let ux = hash_to_unit_f32(h0);
    let uy = hash_to_unit_f32(h1);
    let uz = hash_to_unit_f32(h2);

    let cell_x = (2.0 * galaxy.disk_radius_ly) / (GRID_X as f32);
    let cell_y = (2.0 * galaxy.disk_radius_ly) / (GRID_Y as f32);
    let cell_z = (2.0 * galaxy.vertical_half_height_ly) / (GRID_Z as f32);

    let x = -galaxy.disk_radius_ly + (sector.x as f32 + ux) * cell_x;
    let y = -galaxy.disk_radius_ly + (sector.y as f32 + uy) * cell_y;
    let z = -galaxy.vertical_half_height_ly + (sector.z as f32 + uz) * cell_z;

    [x, y, z]
}

/// Convenience helper deriving coordinates directly from a `StarId`.
#[inline]
pub fn derive_star_position_by_id(
    seed: GalaxySeed,
    star_id: StarId,
    galaxy: &GalaxyConfig,
) -> [f32; 3] {
    derive_star_position(seed, star_id.sector_coord(), star_id.local_index(), galaxy)
}

/// Center coordinates `(x, y, z)` in light-years of a coarse sector cell.
#[inline]
pub fn sector_center_ly(sector: SectorCoord, galaxy: &GalaxyConfig) -> [f32; 3] {
    let cell_x = (2.0 * galaxy.disk_radius_ly) / (GRID_X as f32);
    let cell_y = (2.0 * galaxy.disk_radius_ly) / (GRID_Y as f32);
    let cell_z = (2.0 * galaxy.vertical_half_height_ly) / (GRID_Z as f32);
    [
        -galaxy.disk_radius_ly + (sector.x as f32 + 0.5) * cell_x,
        -galaxy.disk_radius_ly + (sector.y as f32 + 0.5) * cell_y,
        -galaxy.vertical_half_height_ly + (sector.z as f32 + 0.5) * cell_z,
    ]
}

/// Evaluates the astrophysical stellar density weight and structural region of a sector.
///
/// Combines:
/// - Central spheroidal bulge (with optional bar elongation along the X-axis)
/// - Exponential thin/thick galactic disk
/// - Logarithmic spiral density waves
pub fn sector_density_and_region(
    sector_id: SectorId,
    galaxy: &GalaxyConfig,
) -> (f32, GalacticRegion) {
    let [x, y, z] = sector_center_ly(sector_id.coord(), galaxy);
    let r_xy = (x * x + y * y).sqrt();
    let r_3d = (x * x + y * y + (z * 1.6) * (z * 1.6)).sqrt();

    if r_xy > galaxy.disk_radius_ly * 1.05 {
        return (0.0, GalacticRegion::Halo);
    }

    // 1. Bulge + optional bar perturbation
    let bar_x = x / (1.0 + galaxy.bar_strength * 0.6);
    let bar_y = y * (1.0 + galaxy.bar_strength * 0.4);
    let r_bulge = (bar_x * bar_x + bar_y * bar_y + (z * 1.8) * (z * 1.8)).sqrt();
    let bulge = galaxy.bulge_weight * (-(r_bulge / galaxy.bulge_radius_ly.max(1.0)).powf(1.5)).exp();

    // 2. Exponential disk with sech^2 vertical profile
    let radial_disk = (-r_xy / galaxy.disk_scale_length_ly.max(1.0)).exp();
    let z_ratio = z / (2.0 * galaxy.disk_scale_height_ly.max(1.0));
    let sech = 1.0 / z_ratio.cosh();
    let vertical_disk = sech * sech;

    // 3. Logarithmic spiral arm density wave
    let mut spiral_boost = 1.0f32;
    let mut best_arm = 0u8;
    let mut max_arm_phase = -1.0f32;

    if galaxy.spiral_arms > 0 && r_xy > galaxy.bulge_radius_ly * 0.45 {
        let theta = y.atan2(x); // [-pi, pi]
        let pitch_rad = galaxy.spiral_pitch_deg.to_radians().max(0.05);
        let k = 1.0 / pitch_rad.tan();
        let ln_r = (r_xy / galaxy.bulge_radius_ly.max(1.0)).max(0.1).ln();
        let arms = galaxy.spiral_arms as f32;

        // Find nearest spiral arm ridge
        let mut strongest = -1.0f32;
        for arm in 0..galaxy.spiral_arms {
            let arm_offset = (arm as f32) * (std::f32::consts::TAU / arms);
            let phase = (theta - k * ln_r - arm_offset).cos();
            if phase > strongest {
                strongest = phase;
                best_arm = arm;
            }
        }
        max_arm_phase = strongest;
        // Map [-1, 1] -> [1 - s*0.35, 1 + s]
        let ridge = ((strongest + 1.0) * 0.5).powf(2.2);
        spiral_boost = (1.0 - galaxy.spiral_arm_strength * 0.35)
            + galaxy.spiral_arm_strength * 1.35 * ridge;
    }

    // Smooth outer radial cutoff near disk edge
    let edge_t = ((r_xy - galaxy.disk_radius_ly * 0.85) / (galaxy.disk_radius_ly * 0.18))
        .clamp(0.0, 1.0);
    let edge_fade = 1.0 - edge_t * edge_t * (3.0 - 2.0 * edge_t);

    let disk = radial_disk * vertical_disk * spiral_boost * edge_fade;
    let total = (bulge + disk).max(0.0);

    // Structural classification for glossary filtering
    let region = if r_3d < galaxy.bulge_radius_ly {
        GalacticRegion::Bulge
    } else if z.abs() > galaxy.disk_scale_height_ly * 2.2 || r_xy > galaxy.disk_radius_ly * 0.96 {
        GalacticRegion::Halo
    } else if galaxy.spiral_arms > 0 && max_arm_phase > 0.35 {
        GalacticRegion::SpiralArm(best_arm)
    } else {
        GalacticRegion::InterArm
    };

    (total, region)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_coord_hashing_is_deterministic_and_in_bounds() {
        let cfg = GalaxyConfig::default();
        let seed = GalaxySeed::new(1337);
        let sector = SectorCoord::new(10, 50, 8);

        let p1 = derive_star_position(seed, sector, 77, &cfg);
        let p2 = derive_star_position(seed, sector, 77, &cfg);
        assert_eq!(p1, p2);

        let p3 = derive_star_position(seed, sector, 78, &cfg);
        assert_ne!(p1, p3);

        assert!(p1[0].abs() <= cfg.disk_radius_ly);
        assert!(p1[1].abs() <= cfg.disk_radius_ly);
        assert!(p1[2].abs() <= cfg.vertical_half_height_ly);
    }

    #[test]
    fn det_rng_is_repeatable() {
        let mut a = DetRng::from_seed(9999);
        let mut b = DetRng::from_seed(9999);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }
}
