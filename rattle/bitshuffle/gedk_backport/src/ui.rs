//! Minimal headless-compatible GEDK inspection view for `bitshuffle_gedk`.

use gedk::prelude::*;

use crate::dsp::bshuf_default_block_size;

/// Display snapshot for bitshuffle block-transpose inspection.
#[derive(Clone, Debug, PartialEq)]
pub struct BitshuffleView {
    pub backend: &'static str,
    pub elem_size: usize,
    pub elements: usize,
    pub block_size: usize,
    pub shuffle_mbs: f64,
    pub unshuffle_mbs: f64,
    pub diff_bytes: usize,
}

impl Default for BitshuffleView {
    fn default() -> Self {
        Self::new(4, 65536, 0)
    }
}

impl BitshuffleView {
    /// Create a new inspection view for the given element size, element count,
    /// and block size (`0` resolves via [`bshuf_default_block_size`]).
    pub fn new(elem_size: usize, elements: usize, block_size: usize) -> Self {
        let resolved_block = if block_size == 0 {
            bshuf_default_block_size(elem_size)
        } else {
            block_size
        };
        Self {
            backend: "rust",
            elem_size,
            elements,
            block_size: resolved_block,
            shuffle_mbs: 0.0,
            unshuffle_mbs: 0.0,
            diff_bytes: 0,
        }
    }

    /// Format a compact one-line status summary used in both UI and tests.
    pub fn summary_line(&self) -> String {
        format!(
            "bitshuffle [{}] elem={}B N={} block={} | shuf {:.1} MB/s | unshuf {:.1} MB/s | diff={}B",
            self.backend,
            self.elem_size,
            self.elements,
            self.block_size,
            self.shuffle_mbs,
            self.unshuffle_mbs,
            self.diff_bytes,
        )
    }
}

impl Render for BitshuffleView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        let total_bytes = self.elements.saturating_mul(self.elem_size);
        div()
            .flex()
            .flex_col()
            .size_full()
            .p(px(16.0))
            .gap(px(8.0))
            .bg(rgb(0x14161a))
            .text_color(white())
            .child(self.summary_line())
            .child(format!(
                "payload: {} bytes ({} full blocks, {} tail elems)",
                total_bytes,
                if self.block_size > 0 {
                    self.elements / self.block_size
                } else {
                    0
                },
                self.elements % 8,
            ))
    }
}
