//! Verbatim copies of the private launch-parameter code of
//! `infire/src/cuda/kernels/attention.rs`. The launchers are not exported, so
//! the curated launch tuples evaluate these copies; `kernel_launch::curated`
//! compares the text between the copy markers with the reference on every run.

/// The copies, compiled unchanged. `prefill_tiling` is private in the
/// reference, so it is reached through a wrapper.
mod copy {
    use std::mem::size_of;

    use crate::TOKENS_PER_PAGE;

    // COPY BEGIN: attention.rs prefill_tiling
    fn prefill_tiling(head_ratio: usize) -> (usize, usize) {
        const MAX_PREFILL_BN: usize = 80;

        fn gcd(mut a: usize, mut b: usize) -> usize {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        }

        let lcm16 = 16 / gcd(16, head_ratio) * head_ratio;

        let mut chosen = None;
        let mut bn = lcm16;
        while bn <= MAX_PREFILL_BN {
            if TOKENS_PER_PAGE.is_multiple_of(bn / head_ratio) {
                chosen = Some(bn);
            }
            bn += lcm16;
        }

        match chosen {
            Some(bn) => (bn, bn),
            None => {
                let bn = 64;
                let query_rows = bn / head_ratio.next_power_of_two() * head_ratio;
                (bn, query_rows)
            }
        }
    }
    // COPY END: attention.rs prefill_tiling

    /// `(bn, query_rows)` of the prefill flash-attention tile.
    pub fn tiling(head_ratio: usize) -> (usize, usize) {
        prefill_tiling(head_ratio)
    }

    /// Shared-memory bytes of the flash-attention kernel for element type
    /// `C`. `prefill`, `bn`, `head_ratio`, `head_dim` and `q_size` are the
    /// constructor locals of `AttentionKernelLauncher::new`.
    // COPY BEGIN: attention.rs smem
    pub fn attention_smem<C>(
        prefill: bool,
        bn: usize,
        head_ratio: usize,
        head_dim: usize,
        q_size: usize,
    ) -> usize {
        let smem = {
        let max_head_ratio = 8;

        let max_batch_size = if prefill { bn.div_ceil(head_ratio) } else { 1 };

        assert!(max_head_ratio >= head_ratio);

        let head_tiles = head_dim.div_ceil(64);
        let k = 64;
        let pos_per_iter = 64;

        let q_tile_size = head_tiles * bn * k;
        let k_tile_size = head_tiles * pos_per_iter * k;
        let v_tile_size = head_dim * pos_per_iter;
        let s_tile_size = bn * pos_per_iter;

        let aux_size = 3 * max_batch_size * head_ratio * size_of::<f32>();

        let padded_k_tile_size = if k_tile_size > s_tile_size {
            k_tile_size
        } else {
            s_tile_size
        };

        (q_tile_size + q_size * (padded_k_tile_size + v_tile_size)) * size_of::<C>() + aux_size
    };
    smem
}
    // COPY END: attention.rs smem
}

pub use copy::{attention_smem, tiling as prefill_tiling};
