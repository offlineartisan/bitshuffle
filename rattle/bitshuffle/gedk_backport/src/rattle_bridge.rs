//! C ABI bridge to proved `kiyo-masui/bitshuffle` Rattle kernels (`libbitshuffle_rattle.so`).

#[cfg(feature = "rattle")]
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RattleMode {
    Rust,
    Base,
    Opt,
    All,
}

#[cfg(feature = "rattle")]
#[inline]
pub fn mode() -> RattleMode {
    static MODE: OnceLock<RattleMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("BITSHUFFLE_RATTLE").as_deref() {
        Ok("rust") => RattleMode::Rust,
        Ok("base") => RattleMode::Base,
        Ok("opt") => RattleMode::Opt,
        Ok("all") | Err(_) => RattleMode::All,
        _ => RattleMode::All,
    })
}

#[cfg(not(feature = "rattle"))]
#[inline(always)]
pub fn mode() -> RattleMode {
    RattleMode::Rust
}

#[cfg(feature = "rattle")]
unsafe extern "C" {
    fn bitshuffle_rattle_trans_e2_base(
        in_ptr: *const u8,
        in_len: usize,
        out_ptr: *mut u8,
        out_len: usize,
        scr_ptr: *mut u8,
        scr_len: usize,
        size: usize,
    ) -> usize;
    fn bitshuffle_rattle_trans_e4_base(
        in_ptr: *const u8,
        in_len: usize,
        out_ptr: *mut u8,
        out_len: usize,
        scr_ptr: *mut u8,
        scr_len: usize,
        size: usize,
    ) -> usize;
    fn bitshuffle_rattle_trans_e8_base(
        in_ptr: *const u8,
        in_len: usize,
        out_ptr: *mut u8,
        out_len: usize,
        scr_ptr: *mut u8,
        scr_len: usize,
        size: usize,
    ) -> usize;
    fn bitshuffle_rattle_untrans_e2_base(
        in_ptr: *const u8,
        in_len: usize,
        out_ptr: *mut u8,
        out_len: usize,
        scr_ptr: *mut u8,
        scr_len: usize,
        size: usize,
    ) -> usize;
    fn bitshuffle_rattle_untrans_e4_base(
        in_ptr: *const u8,
        in_len: usize,
        out_ptr: *mut u8,
        out_len: usize,
        scr_ptr: *mut u8,
        scr_len: usize,
        size: usize,
    ) -> usize;
    fn bitshuffle_rattle_untrans_e8_base(
        in_ptr: *const u8,
        in_len: usize,
        out_ptr: *mut u8,
        out_len: usize,
        scr_ptr: *mut u8,
        scr_len: usize,
        size: usize,
    ) -> usize;

    fn bitshuffle_rattle_trans_e2_opt(
        in_ptr: *const u8,
        in_len: usize,
        out_ptr: *mut u8,
        out_len: usize,
        size: usize,
    ) -> usize;
    fn bitshuffle_rattle_trans_e4_opt(
        in_ptr: *const u8,
        in_len: usize,
        out_ptr: *mut u8,
        out_len: usize,
        size: usize,
    ) -> usize;
    fn bitshuffle_rattle_trans_e8_opt(
        in_ptr: *const u8,
        in_len: usize,
        out_ptr: *mut u8,
        out_len: usize,
        size: usize,
    ) -> usize;
    fn bitshuffle_rattle_untrans_e2_opt(
        in_ptr: *const u8,
        in_len: usize,
        out_ptr: *mut u8,
        out_len: usize,
        size: usize,
    ) -> usize;
    fn bitshuffle_rattle_untrans_e4_opt(
        in_ptr: *const u8,
        in_len: usize,
        out_ptr: *mut u8,
        out_len: usize,
        size: usize,
    ) -> usize;
    fn bitshuffle_rattle_untrans_e8_opt(
        in_ptr: *const u8,
        in_len: usize,
        out_ptr: *mut u8,
        out_len: usize,
        size: usize,
    ) -> usize;
}

#[cfg(feature = "rattle")]
#[inline]
pub fn try_trans_bit_elem(
    input: &[u8],
    output: &mut [u8],
    scratch: &mut [u8],
    size: usize,
    elem_size: usize,
) -> Option<usize> {
    if size % 8 != 0 {
        return None;
    }
    let nbytes = size.checked_mul(elem_size)?;
    if input.len() < nbytes || output.len() < nbytes || scratch.len() < nbytes {
        return None;
    }
    match mode() {
        RattleMode::Rust => None,
        RattleMode::Base => match elem_size {
            2 => Some(unsafe {
                bitshuffle_rattle_trans_e2_base(
                    input.as_ptr(),
                    input.len(),
                    output.as_mut_ptr(),
                    output.len(),
                    scratch.as_mut_ptr(),
                    scratch.len(),
                    size,
                )
            }),
            4 => Some(unsafe {
                bitshuffle_rattle_trans_e4_base(
                    input.as_ptr(),
                    input.len(),
                    output.as_mut_ptr(),
                    output.len(),
                    scratch.as_mut_ptr(),
                    scratch.len(),
                    size,
                )
            }),
            8 => Some(unsafe {
                bitshuffle_rattle_trans_e8_base(
                    input.as_ptr(),
                    input.len(),
                    output.as_mut_ptr(),
                    output.len(),
                    scratch.as_mut_ptr(),
                    scratch.len(),
                    size,
                )
            }),
            _ => None,
        },
        RattleMode::Opt | RattleMode::All => match elem_size {
            2 => Some(unsafe {
                bitshuffle_rattle_trans_e2_opt(
                    input.as_ptr(),
                    input.len(),
                    output.as_mut_ptr(),
                    output.len(),
                    size,
                )
            }),
            4 => Some(unsafe {
                bitshuffle_rattle_trans_e4_opt(
                    input.as_ptr(),
                    input.len(),
                    output.as_mut_ptr(),
                    output.len(),
                    size,
                )
            }),
            8 => Some(unsafe {
                bitshuffle_rattle_trans_e8_opt(
                    input.as_ptr(),
                    input.len(),
                    output.as_mut_ptr(),
                    output.len(),
                    size,
                )
            }),
            _ => None,
        },
    }
}

#[cfg(feature = "rattle")]
#[inline]
pub fn try_untrans_bit_elem(
    input: &[u8],
    output: &mut [u8],
    scratch: &mut [u8],
    size: usize,
    elem_size: usize,
) -> Option<usize> {
    if size % 8 != 0 {
        return None;
    }
    let nbytes = size.checked_mul(elem_size)?;
    if input.len() < nbytes || output.len() < nbytes || scratch.len() < nbytes {
        return None;
    }
    match mode() {
        RattleMode::Rust => None,
        RattleMode::Base => match elem_size {
            2 => Some(unsafe {
                bitshuffle_rattle_untrans_e2_base(
                    input.as_ptr(),
                    input.len(),
                    output.as_mut_ptr(),
                    output.len(),
                    scratch.as_mut_ptr(),
                    scratch.len(),
                    size,
                )
            }),
            4 => Some(unsafe {
                bitshuffle_rattle_untrans_e4_base(
                    input.as_ptr(),
                    input.len(),
                    output.as_mut_ptr(),
                    output.len(),
                    scratch.as_mut_ptr(),
                    scratch.len(),
                    size,
                )
            }),
            8 => Some(unsafe {
                bitshuffle_rattle_untrans_e8_base(
                    input.as_ptr(),
                    input.len(),
                    output.as_mut_ptr(),
                    output.len(),
                    scratch.as_mut_ptr(),
                    scratch.len(),
                    size,
                )
            }),
            _ => None,
        },
        RattleMode::Opt | RattleMode::All => match elem_size {
            2 => Some(unsafe {
                bitshuffle_rattle_untrans_e2_opt(
                    input.as_ptr(),
                    input.len(),
                    output.as_mut_ptr(),
                    output.len(),
                    size,
                )
            }),
            4 => Some(unsafe {
                bitshuffle_rattle_untrans_e4_opt(
                    input.as_ptr(),
                    input.len(),
                    output.as_mut_ptr(),
                    output.len(),
                    size,
                )
            }),
            8 => Some(unsafe {
                bitshuffle_rattle_untrans_e8_opt(
                    input.as_ptr(),
                    input.len(),
                    output.as_mut_ptr(),
                    output.len(),
                    size,
                )
            }),
            _ => None,
        },
    }
}
