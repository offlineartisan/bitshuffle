//! Pure-Rust GEDK port of `kiyo-masui/bitshuffle` core transpose routines.
//!
//! Covers:
//! - Byte-level element transposition (`bshuf_trans_byte_elem`).
//! - Bit-level 8x8 matrix transposition (`trans_bit_8x8`, `bshuf_trans_bit_byte`).
//! - Bit-row regrouping and inverse byte-bitrow transposition
//!   (`bshuf_trans_bitrow_eight`, `bshuf_trans_byte_bitrow`,
//!   `bshuf_shuffle_bit_eightelem`).
//! - Single-block forward and inverse kernels (`bshuf_trans_bit_elem`,
//!   `bshuf_untrans_bit_elem`, plus caller-scratch variants).
//! - Blocked whole-buffer drivers with tail copy (`bshuf_bitshuffle`,
//!   `bshuf_bitunshuffle`, `bshuf_default_block_size`).

pub mod dsp;
pub mod rattle_bridge;
pub mod ui;

pub use dsp::*;
pub use ui::BitshuffleView;

/// Touch the pinned `gedk` dependency so the headless workspace verifies linkage.
pub fn gedk_app_anchor() -> gedk::Size {
    gedk::Size::new(gedk::Pixels(0.0), gedk::Pixels(0.0))
}
