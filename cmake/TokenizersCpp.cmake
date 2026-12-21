# third_party/tokenizers-cpp — the HF Rust `tokenizers` crate behind the
# patched C ABI (ADR-006; the fork is documented in third_party/VERSIONS.md).
#
# Only two artifacts of the submodule are consumed: the C header
# include/tokenizers_c.h and the static library libtokenizers_c.a that cargo
# builds from rust/. The upstream C++ layer and its nested sentencepiece and
# msgpack submodules are never built or initialised.
#
# cargo builds with --locked (the committed Cargo.lock pins the exact crate
# tree, tokenizers 0.21.2 with the `onig` feature, the reference's own pin) and
# --offline (rust/vendor is the committed crate registry, reached through
# rust/.cargo/config.toml). A repeated build is a fast cargo no-op.

find_program(OPENINFER_CARGO_EXECUTABLE NAMES cargo REQUIRED)

set(OPENINFER_TOKENIZERS_CPP_DIR "${THIRD_PARTY_DIR}/tokenizers-cpp")
set(OPENINFER_TOKENIZERS_RUST_DIR "${OPENINFER_TOKENIZERS_CPP_DIR}/rust")
# All host presets use the same native Rust release build. Cargo locks its
# target directory when two presets build concurrently.
set(OPENINFER_TOKENIZERS_TARGET_DIR "${PROJECT_SOURCE_DIR}/build/cargo")
set(OPENINFER_TOKENIZERS_C_LIBRARY
    "${OPENINFER_TOKENIZERS_TARGET_DIR}/release/libtokenizers_c.a")

# Cargo's own incremental build decides what to recompile, so the command
# runs on every build but only touches the library when the wrapper crate,
# the lockfile or the vendored registry changed.
add_custom_target(openinfer_tokenizers_c_build
  BYPRODUCTS "${OPENINFER_TOKENIZERS_C_LIBRARY}"
  COMMAND "${OPENINFER_CARGO_EXECUTABLE}" build --release --locked --offline
          --target-dir "${OPENINFER_TOKENIZERS_TARGET_DIR}"
  WORKING_DIRECTORY "${OPENINFER_TOKENIZERS_RUST_DIR}"
  COMMENT "cargo build --release --locked --offline (libtokenizers_c.a)"
  VERBATIM)

# The Rust static library links like a C library: the callers of the
# interface target provide threading and the dynamic loader.
add_library(openinfer_tokenizers_c STATIC IMPORTED GLOBAL)
set_target_properties(openinfer_tokenizers_c PROPERTIES
                       IMPORTED_LOCATION "${OPENINFER_TOKENIZERS_C_LIBRARY}"
                       LINKER_LANGUAGE C)
target_include_directories(openinfer_tokenizers_c SYSTEM INTERFACE
                           "${OPENINFER_TOKENIZERS_CPP_DIR}/include")
target_link_libraries(openinfer_tokenizers_c INTERFACE Threads::Threads
                                                  ${CMAKE_DL_LIBS})
add_dependencies(openinfer_tokenizers_c openinfer_tokenizers_c_build)
