//! Verbatim copies of crate-private reference code (roadmap question Q-14).
//!
//! `infire::rope` and `infire::arch` are private modules of the `infire` crate,
//! so the RoPE tables and the KV-cache geometry cannot be produced through the
//! public API. `rope.rs` and `arch.rs` are byte-identical copies of
//! `infire/infire/src/rope.rs` and of `infire/infire/src/arch.rs` without its
//! unit-test module. `attention.rs` holds verbatim copies of two
//! launch-parameter blocks of the private `infire/infire/src/cuda/kernels/
//! attention.rs`; the kernel launch table compares them with their lines. They are compiled into the harness unchanged, and
//! [`verify`] compares them with the reference on every generation and in the
//! unit tests, so a copy can never drift from the frozen reference silently.
//!
//! Fixtures produced from these copies carry `"provenance": "verbatim_copy"`.
//! They are reference values (same source, same compiler and `libm`), but they
//! were not obtained by calling into the reference crate.

use std::path::Path;

use crate::util::{HarnessError, Result};

pub mod attention;
pub mod arch;
pub mod rope;

/// Fails unless both copies are byte-identical to the reference sources.
pub fn verify(reference_dir: &Path) -> Result<()> {
    let rope = crate::util::read_reference(reference_dir, "infire/src/rope.rs")?;
    if rope != include_bytes!("rope.rs") {
        return Err(HarnessError(
            "reference/rope.rs differs from infire/infire/src/rope.rs".to_string(),
        ));
    }
    let arch = crate::util::read_reference(reference_dir, "infire/src/arch.rs")?;
    let copy = include_bytes!("arch.rs");
    // The copy must end exactly where the reference's unit-test module starts.
    let is_test_module = |rest: &[u8]| {
        let rest = String::from_utf8_lossy(rest);
        rest.lines()
            .skip_while(|line| line.trim().is_empty())
            .next()
            == Some("#[cfg(test)]")
    };
    let rest = arch.strip_prefix(copy.as_slice());
    match rest {
        Some(rest) if is_test_module(rest) => Ok(()),
        _ => Err(HarnessError(
            "reference/arch.rs differs from infire/infire/src/arch.rs".to_string(),
        )),
    }
}
