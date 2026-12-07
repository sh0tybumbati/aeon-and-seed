//! Compact 16-byte `StarRecord` and its bitfield-encoded state types.

use serde::{Deserialize, Serialize};

use crate::ids::StarId;

/// Main-sequence spectral classes (3 bits: 0..=6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum SpectralClass {
    O = 0,
    B = 1,
    A = 2,
    F = 3,
    G = 4,
    K = 5,
    M = 6,
}

impl SpectralClass {
    pub const ALL: [SpectralClass; 7] = [
        Self::O,
        Self::B,
        Self::A,
        Self::F,
        Self::G,
        Self::K,
        Self::M,
    ];

    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v & 0x07 {
            0 => Self::O,
            1 => Self::B,
            2 => Self::A,
            3 => Self::F,
            4 => Self::G,
            5 => Self::K,
            _ => Self::M,
        }
    }

    #[inline]
    pub const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn letter(self) -> char {
        match self {
            Self::O => 'O',
            Self::B => 'B',
            Self::A => 'A',
            Self::F => 'F',
            Self::G => 'G',
            Self::K => 'K',
            Self::M => 'M',
        }
    }
}

/// End-of-life stellar remnant type determined by initial stellar mass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RemnantKind {
    WhiteDwarf,
    NeutronStar,
    BlackHole,
}

/// 3-bit bitmask representing multi-medium Goldilocks solvent regimes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct SolventFlags(pub u8);

impl SolventFlags {
    pub const NONE: Self = Self(0);
    pub const WATER: Self = Self(0b001);
    pub const METHANE: Self = Self(0b010);
    pub const SUBSURFACE: Self = Self(0b100);
    pub const ALL: Self = Self(0b111);

    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits & 0b111)
    }

    #[inline]
    pub const fn bits(self) -> u8 {
        self.0 & 0b111
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        (self.0 & 0b111) == 0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self((self.0 | other.0) & 0b111)
    }

    #[inline]
    pub const fn has_water(self) -> bool {
        (self.0 & Self::WATER.0) != 0
    }

    #[inline]
    pub const fn has_methane(self) -> bool {
        (self.0 & Self::METHANE.0) != 0
    }

    #[inline]
    pub const fn has_subsurface(self) -> bool {
        (self.0 & Self::SUBSURFACE.0) != 0
    }
}

/// Biosphere origin provenance tracked per star.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum OriginType {
    None = 0,
    Abiogenesis = 1,
    Panspermia = 2,
}

impl OriginType {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v & 0x03 {
            1 => Self::Abiogenesis,
            2 => Self::Panspermia,
            _ => Self::None,
        }
    }
}

// Bitfield layout inside `StarRecord::packed_state: u32`:
// - bits  0..3  (3b): spectral_class (0..=6)
// - bits  3..6  (3b): metallicity_bucket (0..=7)
// - bits  6..9  (3b): planet_count_bucket (0..=7)
// - bits  9..12 (3b): solvent_flags (Water | Methane | Subsurface)
// - bits 12..14 (2b): origin_type (None=0, Abiogenesis=1, Panspermia=2)
// - bit  14     (1b): is_spacefaring
// - bit  15     (1b): was_sterilized
// - bits 16..32 (16b): origin_tick_offset (offset from birth_tick)
const SHIFT_SPECTRAL: u32 = 0;
const SHIFT_METALLICITY: u32 = 3;
const SHIFT_PLANET_BUCKET: u32 = 6;
const SHIFT_SOLVENTS: u32 = 9;
const SHIFT_ORIGIN_TYPE: u32 = 12;
const BIT_SPACEFARING: u32 = 1 << 14;
const BIT_STERILIZED: u32 = 1 << 15;
const SHIFT_ORIGIN_OFFSET: u32 = 16;

const MASK_3BIT: u32 = 0b111;
const MASK_2BIT: u32 = 0b11;

/// Compact 16-byte record per star, enabling 10M stars in ~160 MB and 100M stars in ~1.6 GB.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StarRecord {
    pub star_id: StarId,
    pub birth_tick: u16,
    pub death_tick: u16,
    pub packed_state: u32,
}

// Compile-time guarantee of the 16-byte memory budget specified in the GDD.
const _: () = assert!(std::mem::size_of::<StarRecord>() == 16);

impl StarRecord {
    #[inline]
    pub fn new(
        star_id: StarId,
        birth_tick: u16,
        death_tick: u16,
        spectral_class: SpectralClass,
        metallicity_bucket: u8,
        planet_count_bucket: u8,
        solvent_flags: SolventFlags,
    ) -> Self {
        let packed = ((spectral_class as u32 & MASK_3BIT) << SHIFT_SPECTRAL)
            | ((metallicity_bucket as u32 & MASK_3BIT) << SHIFT_METALLICITY)
            | ((planet_count_bucket as u32 & MASK_3BIT) << SHIFT_PLANET_BUCKET)
            | ((solvent_flags.bits() as u32 & MASK_3BIT) << SHIFT_SOLVENTS);
        Self {
            star_id,
            birth_tick,
            death_tick,
            packed_state: packed,
        }
    }

    /// True if the star is on the main sequence / alive at `tick`.
    #[inline]
    pub const fn is_alive_at(&self, tick: u16) -> bool {
        self.birth_tick <= tick && tick < self.death_tick
    }

    #[inline]
    pub const fn spectral_class(&self) -> SpectralClass {
        SpectralClass::from_u8(((self.packed_state >> SHIFT_SPECTRAL) & MASK_3BIT) as u8)
    }

    #[inline]
    pub const fn metallicity_bucket(&self) -> u8 {
        ((self.packed_state >> SHIFT_METALLICITY) & MASK_3BIT) as u8
    }

    #[inline]
    pub const fn planet_count_bucket(&self) -> u8 {
        ((self.packed_state >> SHIFT_PLANET_BUCKET) & MASK_3BIT) as u8
    }

    #[inline]
    pub const fn solvent_flags(&self) -> SolventFlags {
        SolventFlags::from_bits(((self.packed_state >> SHIFT_SOLVENTS) & MASK_3BIT) as u8)
    }

    #[inline]
    pub const fn origin_type(&self) -> OriginType {
        OriginType::from_u8(((self.packed_state >> SHIFT_ORIGIN_TYPE) & MASK_2BIT) as u8)
    }

    #[inline]
    pub const fn origin_tick_offset(&self) -> u16 {
        (self.packed_state >> SHIFT_ORIGIN_OFFSET) as u16
    }

    /// Absolute tick when the current biosphere originated, if any.
    #[inline]
    pub const fn origin_tick(&self) -> Option<u16> {
        match self.origin_type() {
            OriginType::None => None,
            OriginType::Abiogenesis | OriginType::Panspermia => {
                Some(self.birth_tick.saturating_add(self.origin_tick_offset()))
            }
        }
    }

    /// Evaluates this star's biosphere origin at an arbitrary past or present `view_tick`
    /// (zero future leakage when scrubbing backward).
    #[inline]
    pub const fn origin_at(&self, view_tick: u16) -> OriginType {
        if !self.is_alive_at(view_tick) {
            return OriginType::None;
        }
        let ot = self.origin_type();
        if matches!(ot, OriginType::None) {
            return OriginType::None;
        }
        let orig = self.birth_tick.saturating_add(self.origin_tick_offset());
        if view_tick >= orig {
            ot
        } else {
            OriginType::None
        }
    }

    #[inline]
    pub const fn is_spacefaring(&self) -> bool {
        (self.packed_state & BIT_SPACEFARING) != 0
    }

    #[inline]
    pub const fn was_sterilized(&self) -> bool {
        (self.packed_state & BIT_STERILIZED) != 0
    }

    #[inline]
    pub fn set_origin(&mut self, origin: OriginType, current_tick: u16) {
        let offset = current_tick.saturating_sub(self.birth_tick);
        let clear_mask = (MASK_2BIT << SHIFT_ORIGIN_TYPE) | (0xFFFFu32 << SHIFT_ORIGIN_OFFSET);
        self.packed_state = (self.packed_state & !clear_mask)
            | (((origin as u32) & MASK_2BIT) << SHIFT_ORIGIN_TYPE)
            | ((offset as u32) << SHIFT_ORIGIN_OFFSET);
        if matches!(origin, OriginType::None) {
            self.packed_state &= !BIT_SPACEFARING;
        }
    }

    #[inline]
    pub fn set_spacefaring(&mut self, value: bool) {
        if value {
            self.packed_state |= BIT_SPACEFARING;
        } else {
            self.packed_state &= !BIT_SPACEFARING;
        }
    }

    #[inline]
    pub fn set_sterilized(&mut self, value: bool) {
        if value {
            self.packed_state |= BIT_STERILIZED;
        } else {
            self.packed_state &= !BIT_STERILIZED;
        }
    }

    /// Maps a solar-unit metallicity (`Z / Z_sun`) into a 3-bit tier `0..=7`.
    #[inline]
    pub fn bucket_metallicity(z: f32) -> u8 {
        if z < 0.05 {
            0
        } else if z < 0.15 {
            1
        } else if z < 0.35 {
            2
        } else if z < 0.70 {
            3
        } else if z < 1.15 {
            4
        } else if z < 1.70 {
            5
        } else if z < 2.30 {
            6
        } else {
            7
        }
    }

    /// Maps an integer planet count into a 3-bit bucket `0..=7`.
    #[inline]
    pub const fn bucket_planet_count(count: u8) -> u8 {
        match count {
            0 => 0,
            1 => 1,
            2..=3 => 2,
            4..=5 => 3,
            6..=7 => 4,
            8..=9 => 5,
            10..=12 => 6,
            _ => 7,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::SectorCoord;

    #[test]
    fn star_record_size_and_bitfields() {
        assert_eq!(std::mem::size_of::<StarRecord>(), 16);

        let id = StarId::pack(SectorCoord::new(5, 6, 7), 42, 0.9);
        let mut rec = StarRecord::new(
            id,
            100,
            600,
            SpectralClass::G,
            StarRecord::bucket_metallicity(0.9),
            StarRecord::bucket_planet_count(8),
            SolventFlags::WATER.union(SolventFlags::SUBSURFACE),
        );

        assert_eq!(rec.spectral_class(), SpectralClass::G);
        assert_eq!(rec.metallicity_bucket(), 4);
        assert_eq!(rec.planet_count_bucket(), 5);
        assert!(rec.solvent_flags().has_water());
        assert!(!rec.solvent_flags().has_methane());
        assert!(rec.solvent_flags().has_subsurface());
        assert_eq!(rec.origin_type(), OriginType::None);
        assert!(!rec.is_spacefaring());

        // Set Abiogenesis at tick 250
        rec.set_origin(OriginType::Abiogenesis, 250);
        assert_eq!(rec.origin_type(), OriginType::Abiogenesis);
        assert_eq!(rec.origin_tick(), Some(250));
        assert_eq!(rec.origin_at(249), OriginType::None);
        assert_eq!(rec.origin_at(250), OriginType::Abiogenesis);
        assert_eq!(rec.origin_at(599), OriginType::Abiogenesis);
        assert_eq!(rec.origin_at(600), OriginType::None); // dead at death_tick

        rec.set_spacefaring(true);
        assert!(rec.is_spacefaring());
        rec.set_sterilized(true);
        assert!(rec.was_sterilized());
        // Verify earlier fields were untouched
        assert_eq!(rec.spectral_class(), SpectralClass::G);
        assert_eq!(rec.origin_tick(), Some(250));
    }
}
