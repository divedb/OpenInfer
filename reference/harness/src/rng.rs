//! Golden vectors for `ChaCha20Rng` exactly as the reference scheduler uses it
//! (`infire-server/src/batcher.rs`: `ChaCha20Rng::seed_from_u64(seed)` and one
//! `random_range(0.0..=1.)` per token row).

use rand::{Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;

use crate::Context;
use crate::json::J;
use crate::util::{hex, hex_u32s, Result};
use crate::{ensure, obj};

const PATH: &str = "rng/chacha20.json";

/// Draws of `random_range(0.0..=1.)` per seed (roadmap M00-T02 asks for ≥ 10k).
const DRAWS: usize = 10_000;
/// Raw words per seed: four 64-word refills, so every code path of the
/// four-block buffer is exercised.
const RAW_WORDS: usize = 256;

/// Seeds with low Hamming weight, power-of-two and "random-looking" values, as
/// `rand_core`'s PCG seed expansion is designed for those. `100` is the seed of
/// the reference end-to-end tests.
const SEEDS: [u64; 16] = [
    0,
    1,
    2,
    3,
    42,
    100,
    12_345,
    65_535,
    1 << 16,
    1 << 31,
    (1 << 32) - 1,
    1 << 32,
    (1 << 63) - 1,
    1 << 63,
    u64::MAX,
    0x9E37_79B9_7F4A_7C15,
];

/// The reference's disagg path resumes with `set_word_pos(prompt_tokens)`
/// (`infire-server/src/disaggregated/kv_transfer.rs::rng_after_prefill`), so the
/// C++ port must implement word-position seeking.
const SKIP_SEEDS: [u64; 3] = [0, 100, u64::MAX];
const SKIP_POSITIONS: [u64; 16] = [
    0, 1, 15, 16, 17, 31, 63, 64, 65, 127, 128, 255, 256, 1000, 4096, 65_536,
];

const FILL_LENGTHS: [usize; 14] = [1, 2, 3, 4, 5, 7, 8, 12, 13, 63, 64, 65, 100, 255];

/// `BlockRng::next_u64` consumes two words per value.
const U64_VALUES: usize = 128;

pub fn generate(ctx: &mut Context) -> Result<()> {
    let fs = &mut ctx.fixtures;
    let mut vectors = Vec::new();
    for &seed in &SEEDS {
        vectors.push(seed_vector(seed)?);
    }

    let skip_ahead = SKIP_SEEDS
        .iter()
        .flat_map(|&seed| SKIP_POSITIONS.iter().map(move |&pos| (seed, pos)))
        .map(|(seed, pos)| skip_vector(seed, pos))
        .collect::<Result<Vec<_>>>()?;

    let fill_bytes: Vec<J> = FILL_LENGTHS
        .iter()
        .map(|&len| {
            let mut rng = ChaCha20Rng::seed_from_u64(7);
            let mut bytes = vec![0u8; len];
            rng.fill_bytes(&mut bytes);
            J::obj(vec![
                ("len".into(), len.into()),
                ("bytes_hex".into(), J::str(hex(&bytes))),
                ("word_pos_after".into(), J::str(rng.get_word_pos().to_string())),
            ])
        })
        .collect();

    let mut from_seed = Vec::new();
    for (name, seed) in from_seed_seeds() {
        let mut rng = ChaCha20Rng::from_seed(seed);
        let words: Vec<u32> = (0..16).map(|_| rng.next_u32()).collect();
        let mut float_rng = ChaCha20Rng::from_seed(seed);
        let floats: Vec<u32> = (0..8)
            .map(|_| float_rng.random_range(0.0f32..=1.0f32).to_bits())
            .collect();
        ensure!(
            rng.get_seed() == seed,
            "get_seed must return the seed given to from_seed"
        );
        from_seed.push(J::obj(vec![
            ("name".into(), J::str(name)),
            ("seed_hex".into(), J::str(hex(&seed))),
            ("next_u32".into(), J::hex_u32_chunked(&words, 16)),
            ("random_range_0_1_inclusive_f32_bits".into(), J::hex_u32_chunked(&floats, 8)),
        ]));
    }

    let notes = obj! {
        "stream" => "One vector uses three fresh generators seeded from the same u64: raw u32 words, raw u64 values and f32 draws each start at word position 0.",
        "random_range_0_1_inclusive_f32" => "rand 0.9.1 UniformFloat<f32>::sample_single_inclusive(low=0, high=1): value = f32::from_bits((next_u32() >> 9) | 0x3f800000) - 1.0, i.e. one ChaCha word per draw and 23 random mantissa bits. `bits_hex` holds the f32 bit patterns (8 hex digits each, most significant digit first).",
        "raw_u32" => "`RngCore::next_u32` output words in stream order.",
        "raw_u64" => "`RngCore::next_u64` output values; rand_core BlockRng composes each value from two consecutive words (first word = low 32 bits).",
        "seed_from_u64.chacha_seed" => "`ChaCha20Rng::get_seed()` after `seed_from_u64`: the 32 bytes produced by rand_core 0.9.3 SeedableRng::seed_from_u64 (PCG32 expansion of the u64) and passed to from_seed.",
        "initial_state_words" => "Documentation only, derived from public accessors: the four ChaCha constants, the eight key words (chacha_seed, little-endian), the 64-bit block counter and the 64-bit stream id. rand_chacha 0.9.0 layout: [constant x4, seed x8, counter x2, stream_id x2]; the counter counts 16-word blocks and the stream id is zero unless set_stream is called.",
        "word_pos" => "`ChaCha20Rng::get_word_pos()`: number of 32-bit words consumed, as a decimal string (the value is a u128).",
        "skip_ahead" => "`seed_from_u64(seed)` then `set_word_pos(pos)` then eight next_u32 words and eight f32 draws, from fresh generators. `matches_unbroken_stream` was asserted by the harness: the words equal words [pos, pos+8) of the unbroken stream.",
        "fill_bytes" => "`RngCore::fill_bytes` into a buffer of `len` bytes from a fresh seed_from_u64(7). rand_core BlockRng::fill_bytes discards the unused tail of the last word, which is why word_pos_after is a multiple of 4.",
        "from_seed" => "`ChaCha20Rng::from_seed([u8; 32])`. `ChaCha20Rng::from_os_rng()` is the same construction seeded with 32 bytes of OS entropy, so it has no reproducible golden values.",
        "reference_usage" => "batcher.rs draws `random_range(0.0..=1.)` once per token row, prefill rows included: task.params.rng.random_range(0.0..=1.) at the Token and Continue instructions. Tasks without a seed use from_os_rng().",
    };

    fs.add(
        PATH,
        &J::obj(vec![
            ("schema".into(), J::str("infire.golden.rng.chacha20/1")),
            ("source".into(), J::str("infire/infire-server/src/batcher.rs, infire/infire-server/src/disaggregated/kv_transfer.rs")),
            ("semantics".into(), notes),
            ("vectors".into(), J::Arr(vectors)),
            ("skip_ahead".into(), J::Arr(skip_ahead)),
            ("fill_bytes".into(), J::Arr(fill_bytes)),
            ("from_seed".into(), J::Arr(from_seed)),
        ]),
    )?;
    fs.note(PATH, "seeds", SEEDS.len());
    fs.note(PATH, "f32_draws_per_seed", DRAWS);
    fs.note(PATH, "raw_u32_words_per_seed", RAW_WORDS);
    fs.note(PATH, "skip_ahead_cases", SKIP_SEEDS.len() * SKIP_POSITIONS.len());
    Ok(())
}

fn seed_vector(seed: u64) -> Result<J> {
    // The scheduler's usage: seed, then f32 draws only.
    let mut float_rng = ChaCha20Rng::seed_from_u64(seed);
    let chacha_seed = float_rng.get_seed();
    let stream = float_rng.get_stream();
    let word_pos = float_rng.get_word_pos();
    ensure!(
        stream == 0 && word_pos == 0,
        "a freshly seeded ChaCha20Rng starts at stream 0, word 0"
    );
    let mut floats = Vec::with_capacity(DRAWS);
    for _ in 0..DRAWS {
        floats.push(float_rng.random_range(0.0f32..=1.0f32).to_bits());
    }
    let float_pos = float_rng.get_word_pos();

    // Raw words from a fresh generator.
    let mut raw = ChaCha20Rng::seed_from_u64(seed);
    let words: Vec<u32> = (0..RAW_WORDS).map(|_| raw.next_u32()).collect();
    let raw_pos = raw.get_word_pos();

    // u64 values from a fresh generator.
    let mut wide = ChaCha20Rng::seed_from_u64(seed);
    let wide_values: Vec<u64> = (0..U64_VALUES).map(|_| wide.next_u64()).collect();
    let wide_pos = wide.get_word_pos();

    // The harness's reading of `rand` must hold, or the documentation in this
    // fixture would be wrong: every f32 draw is the top 23 bits of one word.
    for (draw, word) in floats.iter().zip(words.iter()) {
        let expected = f32::from_bits((word >> 9) | 0x3f80_0000) - 1.0;
        ensure!(
            *draw == expected.to_bits(),
            "f32 draw {:08x} does not match raw word {word:08x} for seed {seed}",
            *draw
        );
    }
    for (i, value) in wide_values.iter().enumerate() {
        let lo = words[2 * i] as u64;
        let hi = words[2 * i + 1] as u64;
        ensure!(*value == (hi << 32) | lo, "next_u64 word order changed");
    }
    ensure!(
        float_pos == DRAWS as u128 && raw_pos == RAW_WORDS as u128,
        "one word is consumed per draw"
    );
    ensure!(wide_pos == (2 * U64_VALUES) as u128, "two words per u64");

    let key_words: Vec<u32> = chacha_seed
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut state_words = vec![0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574];
    state_words.extend(key_words.iter().copied());
    state_words.extend([0, 0, 0, 0]);

    Ok(J::obj(vec![
        ("name".into(), J::str(format!("seed_{seed}"))),
        ("seed_u64".into(), seed.into()),
        ("seed_hex".into(), J::str(format!("{seed:016x}"))),
        (
            "seed_from_u64".into(),
            J::obj(vec![
                ("chacha_seed_hex".into(), J::str(hex(&chacha_seed))),
                ("chacha_seed_words_le".into(), J::hex_u32_chunked(&key_words, 8)),
                ("stream".into(), stream.into()),
                ("word_pos".into(), J::str(word_pos.to_string())),
            ]),
        ),
        (
            "initial_state_words".into(),
            J::Arr(
                state_words
                    .iter()
                    .map(|w| J::str(format!("{w:08x}")))
                    .collect(),
            ),
        ),
        (
            "random_range_0_1_inclusive_f32".into(),
            J::obj(vec![
                ("draws".into(), DRAWS.into()),
                ("bits_hex".into(), J::hex_u32_chunked(&floats, 64)),
                ("word_pos_after".into(), J::str(float_pos.to_string())),
            ]),
        ),
        (
            "raw_u32".into(),
            J::obj(vec![
                ("count".into(), RAW_WORDS.into()),
                ("words_hex".into(), J::hex_u32_chunked(&words, 64)),
                ("word_pos_after".into(), J::str(raw_pos.to_string())),
            ]),
        ),
        (
            "raw_u64".into(),
            J::obj(vec![
                ("count".into(), U64_VALUES.into()),
                ("values_hex".into(), J::hex_u64_chunked(&wide_values, 32)),
                ("word_pos_after".into(), J::str(wide_pos.to_string())),
            ]),
        ),
    ]))
}

fn skip_vector(seed: u64, pos: u64) -> Result<J> {
    // The unbroken stream, long enough for the largest skip position.
    let mut unbroken = ChaCha20Rng::seed_from_u64(seed);
    let unbroken: Vec<u32> = (0..SKIP_POSITIONS[SKIP_POSITIONS.len() - 1] + 8)
        .map(|_| unbroken.next_u32())
        .collect();

    let mut skipped = ChaCha20Rng::seed_from_u64(seed);
    skipped.set_word_pos(pos as u128);
    ensure!(
        skipped.get_word_pos() == pos as u128,
        "set_word_pos must be reflected by get_word_pos"
    );
    let words: Vec<u32> = (0..8).map(|_| skipped.next_u32()).collect();

    let mut float_rng = ChaCha20Rng::seed_from_u64(seed);
    float_rng.set_word_pos(pos as u128);
    let floats: Vec<u32> = (0..8)
        .map(|_| float_rng.random_range(0.0f32..=1.0f32).to_bits())
        .collect();

    let expected = &unbroken[pos as usize..pos as usize + 8];
    ensure!(
        words == expected,
        "set_word_pos({pos}) does not resume the unbroken stream"
    );
    Ok(J::obj(vec![
        ("seed_u64".into(), seed.into()),
        ("set_word_pos".into(), pos.into()),
        ("next_u32".into(), J::str(hex_u32s(&words))),
        (
            "random_range_0_1_inclusive_f32_bits".into(),
            J::str(hex_u32s(&floats)),
        ),
        ("word_pos_after".into(), J::str(skipped.get_word_pos().to_string())),
        ("matches_unbroken_stream".into(), true.into()),
    ]))
}

fn from_seed_seeds() -> Vec<(&'static str, [u8; 32])> {
    let mut counted = [0u8; 32];
    for (i, b) in counted.iter_mut().enumerate() {
        *b = i as u8;
    }
    // The first 32 bytes of SHA-256("infire") stand in for OS entropy.
    let entropy: [u8; 32] = crate::util::sha256_hex(b"infire")
        .as_bytes()
        .chunks(2)
        .map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap())
        .collect::<Vec<u8>>()
        .try_into()
        .expect("32 bytes");
    vec![
        ("all_zero", [0u8; 32]),
        ("all_ff", [0xff; 32]),
        ("counting", counted),
        ("entropy", entropy),
    ]
}
