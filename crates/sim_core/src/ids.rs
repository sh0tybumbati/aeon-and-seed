//! Spatial sector coordinates, compact packed identifiers, and galactic region labels.

use serde::{Deserialize, Serialize};

/// Coarse 3D galactic grid dimensions: 64 x 64 x 16 = 65,536 sectors (exact `u16` address space).
pub const GRID_X: usize = 64;
pub const GRID_Y: usize = 64;
pub const GRID_Z: usize = 16;
pub const TOTAL_SECTORS: usize = GRID_X * GRID_Y * GRID_Z;

/// Root deterministic seed for an entire galaxy run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GalaxySeed(pub u64);

impl GalaxySeed {
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }
}

/// 3D sector coordinate on the 64 x 64 x 16 coarse galactic grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SectorCoord {
    pub x: u8,
    pub y: u8,
    pub z: u8,
}

impl SectorCoord {
    #[inline]
    pub const fn new(x: u8, y: u8, z: u8) -> Self {
        debug_assert!((x as usize) < GRID_X);
        debug_assert!((y as usize) < GRID_Y);
        debug_assert!((z as usize) < GRID_Z);
        Self { x, y, z }
    }

    #[inline]
    pub const fn to_id(self) -> SectorId {
        let bits = ((self.z as u16 & 0x0F) << 12)
            | ((self.y as u16 & 0x3F) << 6)
            | (self.x as u16 & 0x3F);
        SectorId(bits)
    }

    #[inline]
    pub const fn from_id(id: SectorId) -> Self {
        let v = id.0;
        Self {
            x: (v & 0x3F) as u8,
            y: ((v >> 6) & 0x3F) as u8,
            z: ((v >> 12) & 0x0F) as u8,
        }
    }
}

/// Dense 16-bit sector index covering all 65,536 cells (`0..65536`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(transparent)]
pub struct SectorId(pub u16);

impl SectorId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn coord(self) -> SectorCoord {
        SectorCoord::from_id(self)
    }
}

/// Compact 64-bit star identifier that embeds its spatial sector, per-sector local index,
/// and quantized birth metallicity so coordinates and planetary systems can be
/// reconstructed deterministically with zero extra per-star storage.
///
/// Bit layout:
/// - Bits `0..32`  (32 bits): `local_index: u32` (birth sequence index inside the sector)
/// - Bits `32..48` (16 bits): `sector_id: SectorId` (`(z << 12) | (y << 6) | x`)
/// - Bits `48..56`  (8 bits): `birth_metallicity_q8` (quantized `Z / Z_sun` in `[0.0, 3.0]`)
/// - Bits `56..64`  (8 bits): reserved (`0`)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(transparent)]
pub struct StarId(pub u64);

const MAX_QUANTIZED_METALLICITY: f32 = 3.0;

impl StarId {
    #[inline]
    pub fn pack(sector: SectorCoord, local_index: u32, birth_metallicity: f32) -> Self {
        let sector_bits = sector.to_id().0 as u64;
        let z_q8 = Self::quantize_metallicity(birth_metallicity) as u64;
        Self((z_q8 << 48) | (sector_bits << 32) | (local_index as u64))
    }

    #[inline]
    pub const fn local_index(self) -> u32 {
        (self.0 & 0xFFFF_FFFF) as u32
    }

    #[inline]
    pub const fn sector_id(self) -> SectorId {
        SectorId(((self.0 >> 32) & 0xFFFF) as u16)
    }

    #[inline]
    pub const fn sector_coord(self) -> SectorCoord {
        self.sector_id().coord()
    }

    #[inline]
    pub const fn birth_metallicity_q8(self) -> u8 {
        ((self.0 >> 48) & 0xFF) as u8
    }

    /// Reconstructs the quantized birth metallicity in solar units (`Z / Z_sun`).
    #[inline]
    pub fn birth_metallicity(self) -> f32 {
        (self.birth_metallicity_q8() as f32 / 255.0) * MAX_QUANTIZED_METALLICITY
    }

    /// Pure coordinate identity key `(sector_id, local_index)` ignoring birth-metadata bits.
    #[inline]
    pub const fn coordinate_key(self) -> u64 {
        self.0 & 0x0000_FFFF_FFFF_FFFF
    }

    #[inline]
    pub fn quantize_metallicity(z: f32) -> u8 {
        let norm = (z / MAX_QUANTIZED_METALLICITY).clamp(0.0, 1.0);
        (norm * 255.0).round() as u8
    }
}

/// High-level structural region of a sector for galactic glossary filtering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GalacticRegion {
    Bulge,
    SpiralArm(u8),
    InterArm,
    Halo,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sector_coord_round_trip() {
        for z in [0u8, 7, 15] {
            for y in [0u8, 31, 63] {
                for x in [0u8, 12, 63] {
                    let c = SectorCoord::new(x, y, z);
                    assert_eq!(SectorCoord::from_id(c.to_id()), c);
                }
            }
        }
    }

    #[test]
    fn star_id_packing_round_trip() {
        let sector = SectorCoord::new(42, 19, 9);
        let id = StarId::pack(sector, 123_456_789, 1.25);
        assert_eq!(id.sector_coord(), sector);
        assert_eq!(id.local_index(), 123_456_789);
        assert!((id.birth_metallicity() - 1.25).abs() < 0.02);
    }
}
