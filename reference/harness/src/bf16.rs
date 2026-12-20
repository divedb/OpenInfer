//! Golden vectors for `half::bf16`, the host bfloat16 type of the reference
//! (`infire/src/cuda/transforms/cpu_output.rs` quantizes CPU logits with
//! `bf16::from_f32(v).to_f32()` and reads device buffers with `to_f32`).

use std::cmp::Ordering;

use half::bf16;
use rand::{Rng, RngCore};

use crate::json::J;
use crate::util::{Result, corpus_rng};
use crate::{Context, ensure, obj};

const PATH: &str = "bf16/half_bf16.json";

/// Random f32 bit patterns (every exponent, NaNs included).
const RANDOM_BITS: usize = 16_384;
/// Random f32 values in [-8, 8), the range CPU logits live in.
const RANDOM_VALUES: usize = 4_096;

/// Hand-picked f32 inputs: signed zeros, infinities, NaN payloads (quiet,
/// signalling, payload only in the discarded half), subnormals, the overflow
/// boundary and ties to even in both directions.
const SPECIAL_F32: [u32; 32] = [
    0x0000_0000, 0x8000_0000, 0x7f80_0000, 0xff80_0000,
    0x7fc0_0000, 0xffc0_0000, 0x7f80_0001, 0xff80_0001,
    0x7fbf_ffff, 0x7fff_ffff, 0xffff_ffff, 0x7f80_ffff,
    0x7f81_0000, 0x0000_0001, 0x0000_8000, 0x0000_8001,
    0x0001_8000, 0x007f_ffff, 0x0080_0000, 0x7f7f_ffff,
    0x7f7f_8000, 0x7f7f_7fff, 0xff7f_ffff, 0x3f80_0000,
    0x3f80_8000, 0x3f81_8000, 0x3f80_8001, 0x3f80_7fff,
    0xbf80_8000, 0xbf81_8000, 0x4049_0fdb, 0xc049_0fdb,
];

/// bf16 values whose f32 neighbourhood is probed with `BOUNDARY_LOW`: the
/// smallest subnormals, the subnormal/normal edge, 1.0, the largest finites.
const BOUNDARY_BASES: [u16; 16] = [
    0x0000, 0x0001, 0x007f, 0x0080, 0x00ff, 0x0100, 0x3f80, 0x3f81,
    0x4049, 0x7f7e, 0x7f7f, 0x8000, 0x8001, 0xbf80, 0xbf81, 0xff7f,
];
/// Discarded low halves: exact, just above, just below a tie, the tie, just
/// past it, the largest.
const BOUNDARY_LOW: [u32; 6] = [0x0000, 0x0001, 0x7fff, 0x8000, 0x8001, 0xffff];

/// bf16 values for the comparison matrix.
const COMPARE_BITS: [u16; 20] = [
    0x0000, 0x8000, 0x0001, 0x8001, 0x3f80, 0xbf80, 0x3f81, 0x4000,
    0xc000, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc0, 0xffc0, 0x7f81,
    0x0080, 0x007f, 0x4049, 0xc049,
];

pub fn generate(ctx: &mut Context) -> Result<()> {
    let mut inputs: Vec<u32> = SPECIAL_F32.to_vec();
    for &base in &BOUNDARY_BASES {
        for &low in &BOUNDARY_LOW {
            inputs.push((u32::from(base) << 16) | low);
        }
    }
    let mut rng = corpus_rng(0xbf16);
    inputs.extend((0..RANDOM_BITS).map(|_| rng.next_u32()));
    inputs.extend((0..RANDOM_VALUES).map(|_| rng.random_range(-8.0f32..8.0f32).to_bits()));
    let outputs: Vec<u16> = inputs
        .iter()
        .map(|&bits| bf16::from_f32(f32::from_bits(bits)).to_bits())
        .collect();

    // bf16 -> f32 and the round trip, for every bf16 bit pattern.
    let all: Vec<bf16> = (0..=u16::MAX).map(bf16::from_bits).collect();
    let widened: Vec<u32> = all.iter().map(|v| v.to_f32().to_bits()).collect();
    let round_trip: Vec<u16> = all.iter().map(|v| bf16::from_f32(v.to_f32()).to_bits()).collect();
    for (bits, (&wide, &back)) in (0..=u16::MAX).zip(widened.iter().zip(round_trip.iter())) {
        let nan = bits & 0x7fff > 0x7f80;
        let quiet = if nan { bits | 0x0040 } else { bits };
        ensure!(
            wide == u32::from(quiet) << 16 && back == quiet,
            "bf16 {bits:04x}: to_f32 {wide:08x}, round trip {back:04x}; the documented semantics are wrong"
        );
    }

    let mut matrix = Vec::new();
    for &a in &COMPARE_BITS {
        let (a, mut row) = (bf16::from_bits(a), String::new());
        for &b in &COMPARE_BITS {
            let b = bf16::from_bits(b);
            let ordering = a.partial_cmp(&b);
            ensure!(
                (a == b) == (ordering == Some(Ordering::Equal))
                    && (a < b) == (ordering == Some(Ordering::Less))
                    && (a > b) == (ordering == Some(Ordering::Greater))
                    && (a <= b) == matches!(ordering, Some(Ordering::Less | Ordering::Equal))
                    && (a >= b) == matches!(ordering, Some(Ordering::Greater | Ordering::Equal)),
                "bf16 comparison operators disagree with partial_cmp for {a:?} and {b:?}"
            );
            row.push(match ordering {
                Some(Ordering::Less) => '<',
                Some(Ordering::Equal) => '=',
                Some(Ordering::Greater) => '>',
                None => '?',
            });
        }
        matrix.push(J::str(row));
    }

    let notes = obj! {
        "from_f32" => "`bf16::from_f32(f32::from_bits(f32_bits)).to_bits()`. Inputs: 32 hand-picked values, 16 bf16 bases x 6 discarded low halves, 16384 random bit patterns, 4096 random values in [-8, 8). `f32_bits` and `bf16_bits` are parallel: 8 values per string, fixed width (8 and 4 hex digits).",
        "to_f32_all" => "`bf16::from_bits(b).to_f32().to_bits()` for b = 0..=0xffff in order, 16 values per string. The harness asserted: b << 16, except NaN inputs, which gain the quiet bit 0x0040 first.",
        "round_trip_all" => "`bf16::from_f32(bf16::from_bits(b).to_f32()).to_bits()` for every b, 32 values per string. The harness asserted: b itself, except NaN inputs, which return b | 0x0040.",
        "compare" => "`partial_cmp` of `values[row]` against `values[column]`: '<', '=', '>' or '?' (None, a NaN is involved). The harness asserted that ==, <, >, <= and >= agree with it.",
        "reference_usage" => "cpu_output.rs: `quantize` is `bf16::from_f32(v).to_f32()` for bf16 models; `to_f32` widens bf16 logits read from the device.",
    };

    ctx.fixtures.add(
        PATH,
        &J::obj(vec![
            ("schema", J::str("infire.golden.bf16/1")),
            ("source", J::str("half 2.6.0 (bf16), as used by infire/infire/src/cuda/transforms/cpu_output.rs")),
            ("provenance", J::str("public_api")),
            ("semantics", notes),
            (
                "from_f32",
                J::obj(vec![
                    ("f32_bits", J::hex_u32_chunked(&inputs, 8)),
                    ("bf16_bits", hex_u16_chunked(&outputs, 8)),
                ]),
            ),
            ("to_f32_all", J::hex_u32_chunked(&widened, 16)),
            ("round_trip_all", hex_u16_chunked(&round_trip, 32)),
            (
                "compare",
                J::obj(vec![
                    ("values", hex_u16_chunked(&COMPARE_BITS, COMPARE_BITS.len())),
                    ("matrix", J::Arr(matrix)),
                ]),
            ),
        ]),
    )?;
    ctx.fixtures.note(PATH, "from_f32_cases", inputs.len());
    ctx.fixtures.note(PATH, "exhaustive_bf16_values", all.len());
    ctx.fixtures.note(PATH, "compare_values", COMPARE_BITS.len());
    Ok(())
}

/// `values` as lowercase hex, 4 digits per value, `per_chunk` values per string.
fn hex_u16_chunked(values: &[u16], per_chunk: usize) -> J {
    J::Arr(
        values
            .chunks(per_chunk)
            .map(|chunk| J::str(chunk.iter().map(|v| format!("{v:04x}")).collect::<String>()))
            .collect(),
    )
}
