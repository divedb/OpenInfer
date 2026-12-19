//! Verbatim copies of reference code blocks used as extraction anchors.
//!
//! `attention.rs` holds verbatim copies of two launch-parameter blocks of the
//! private `infire/infire/src/cuda/kernels/attention.rs`; the kernel launch
//! table compares them with their lines, so the curated tuples are checked
//! against the exact source they were derived from.
//!
//! The RoPE and KV-geometry copies are gone: the reference fork made
//! `infire::rope` and `infire::arch` public (roadmap Q-14), the generators
//! call the reference crate directly, and those fixtures carry `public_api`
//! provenance.

pub mod attention;
