//! C ABI staticlib wrapper exposing the pure-Rust Bucket-A backport in
//! `bitshuffle_gedk` (zero Rattle dependency, runtime AVX2 dispatch with
//! portable safe-Rust fallback).

use std::cell::RefCell;
use std::slice;

thread_local! {
    static SCRATCH: RefCell<Vec<u8>> = RefCell::new(vec![0u8; 8192]);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bitshuffle_backport_trans_bit_elem(
    in_ptr: *const u8,
    out_ptr: *mut u8,
    size: usize,
    elem_size: usize,
) -> i64 {
    if size % 8 != 0 {
        return -80;
    }
    let Some(nbytes) = size.checked_mul(elem_size) else {
        return -1;
    };
    if nbytes == 0 {
        return 0;
    }
    let input = unsafe { slice::from_raw_parts(in_ptr, nbytes) };
    let output = unsafe { slice::from_raw_parts_mut(out_ptr, nbytes) };

    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < nbytes {
            scratch.resize(nbytes, 0);
        }
        match bitshuffle_gedk::dsp::bshuf_trans_bit_elem_with_scratch(
            input,
            output,
            &mut scratch[..nbytes],
            size,
            elem_size,
        ) {
            Ok(done) => done as i64,
            Err(_) => -1,
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bitshuffle_backport_untrans_bit_elem(
    in_ptr: *const u8,
    out_ptr: *mut u8,
    size: usize,
    elem_size: usize,
) -> i64 {
    if size % 8 != 0 {
        return -80;
    }
    let Some(nbytes) = size.checked_mul(elem_size) else {
        return -1;
    };
    if nbytes == 0 {
        return 0;
    }
    let input = unsafe { slice::from_raw_parts(in_ptr, nbytes) };
    let output = unsafe { slice::from_raw_parts_mut(out_ptr, nbytes) };

    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < nbytes {
            scratch.resize(nbytes, 0);
        }
        match bitshuffle_gedk::dsp::bshuf_untrans_bit_elem_with_scratch(
            input,
            output,
            &mut scratch[..nbytes],
            size,
            elem_size,
        ) {
            Ok(done) => done as i64,
            Err(_) => -1,
        }
    })
}
