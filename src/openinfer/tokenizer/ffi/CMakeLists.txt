# The Rust bridge and its native dependencies are common to all host presets.
# Cargo serializes concurrent builds in the shared target directory.
find_program(OPENINFER_CARGO_EXECUTABLE NAMES cargo REQUIRED)
set(cargo_dir "${PROJECT_SOURCE_DIR}/build/cargo")
set(archive "${PROJECT_SOURCE_DIR}/third_party/tokenizer-crates.tar.gz")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${archive}")
file(SHA256 "${archive}" digest)
set(vendor "${cargo_dir}/vendor-${digest}")

# Never expose a partially unpacked archive to another configure or build.
if(NOT IS_DIRECTORY "${vendor}")
  file(MAKE_DIRECTORY "${cargo_dir}")
  file(LOCK "${cargo_dir}/vendor.lock" GUARD FILE)
  if(NOT IS_DIRECTORY "${vendor}")
    file(ARCHIVE_EXTRACT INPUT "${archive}" DESTINATION "${vendor}.tmp")
    file(RENAME "${vendor}.tmp" "${vendor}")
  endif()
endif()

set(cargo_args --offline --locked --release --target-dir "${cargo_dir}"
    --config "source.crates-io.replace-with='vendored-sources'"
    --config "source.vendored-sources.directory='${vendor}'")
set(ffi_library "${cargo_dir}/release/libopeninfer_tokenizer_ffi.a")
add_custom_target(openinfer_tokenizer_ffi_build
  BYPRODUCTS "${ffi_library}"
  COMMAND "${OPENINFER_CARGO_EXECUTABLE}" build ${cargo_args}
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  COMMENT "Building the tokenizer FFI with offline Cargo"
  VERBATIM)

add_library(openinfer_tokenizer_ffi STATIC IMPORTED GLOBAL)
set_target_properties(openinfer_tokenizer_ffi PROPERTIES
                      IMPORTED_LOCATION "${ffi_library}")
target_link_libraries(openinfer_tokenizer_ffi INTERFACE Threads::Threads
                      ${CMAKE_DL_LIBS})
add_dependencies(openinfer_tokenizer_ffi openinfer_tokenizer_ffi_build)

if(OPENINFER_BUILD_TESTS)
  add_test(NAME tokenizer_ffi_test
           COMMAND "${OPENINFER_CARGO_EXECUTABLE}" test --lib ${cargo_args}
           WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(tokenizer_ffi_test PROPERTIES LABELS "unit" TIMEOUT 120)
endif()
