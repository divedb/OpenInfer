//! Private ABI for HfTokenizer. See tokenizer_ffi.h for ownership rules.
//!
//! Safety contract for every entry point: HfTokenizer owns a live handle,
//! serializes access (including mutation), and supplies valid input slices
//! and non-null writable output pointers. No Rust references escape a call.
#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::{ptr, slice, str};
use tokenizers::Tokenizer;

// A null pointer means absent. An empty boxed slice is still non-null.
#[repr(C)]
struct Buffer<T> {
    data: *mut T,
    len: usize,
}

impl<T> Buffer<T> {
    const NONE: Self = Self {
        data: ptr::null_mut(),
        len: 0,
    };

    fn owned(values: Box<[T]>) -> Self {
        let len = values.len();
        Self {
            data: Box::into_raw(values).cast(),
            len,
        }
    }

    unsafe fn release(self) {
        if !self.data.is_null() {
            // SAFETY: the caller returns the original slice exactly once.
            let slice = ptr::slice_from_raw_parts_mut(self.data, self.len);
            drop(unsafe { Box::from_raw(slice) });
        }
    }
}

type Bytes = Buffer<u8>;
type Ids = Buffer<u32>;

impl From<String> for Bytes {
    fn from(value: String) -> Self {
        Self::owned(value.into_bytes().into_boxed_slice())
    }
}

#[repr(C)]
struct Status {
    code: i32,
    message: Bytes,
}

// Convert crate errors and unexpected unwinding panics before crossing C.
// The closure writes its output only after the operation succeeds.
fn run(f: impl FnOnce() -> Result<(), String>) -> Status {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => Status {
            code: 0,
            message: Bytes::NONE,
        },
        Ok(Err(message)) => Status {
            code: 1,
            message: message.into(),
        },
        Err(_) => Status {
            code: 2,
            message: String::from("tokenizer backend panicked").into(),
        },
    }
}

// Rust slices require a non-null, aligned address even at length zero.
unsafe fn input<'a, T>(data: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        return &[];
    }
    // SAFETY: caller keeps the input alive and immutable for the call.
    unsafe { slice::from_raw_parts(data, len) }
}

#[no_mangle]
unsafe extern "C" fn oi_tokenizer_new(
    json: *const c_char,
    len: usize,
    out: *mut *mut Tokenizer,
) -> Status {
    run(|| {
        let bytes = unsafe { input(json.cast::<u8>(), len) };
        let tokenizer = Tokenizer::from_bytes(bytes).map_err(|e| e.to_string())?;
        unsafe { *out = Box::into_raw(Box::new(tokenizer)) };
        Ok(())
    })
}

#[no_mangle]
unsafe extern "C" fn oi_tokenizer_free(tokenizer: *mut Tokenizer) {
    // SAFETY: ownership of the box allocated in oi_tokenizer_new returns here.
    if !tokenizer.is_null() {
        let _ = catch_unwind(|| drop(unsafe { Box::from_raw(tokenizer) }));
    }
}

#[no_mangle]
unsafe extern "C" fn oi_tokenizer_encode(
    tokenizer: *const Tokenizer,
    text: *const c_char,
    len: usize,
    out: *mut Ids,
) -> Status {
    run(|| {
        let bytes = unsafe { input(text.cast::<u8>(), len) };
        let text = str::from_utf8(bytes)
            .map_err(|e| format!("encode input is not valid UTF-8: {e}"))?;
        let encoded = unsafe { &*tokenizer }
            .encode_fast(text, false)
            .map_err(|e| e.to_string())?;
        unsafe { *out = Ids::owned(encoded.get_ids().into()) };
        Ok(())
    })
}

#[no_mangle]
unsafe extern "C" fn oi_tokenizer_decode(
    tokenizer: *const Tokenizer,
    ids: *const u32,
    len: usize,
    skip_special: i32,
    out: *mut Bytes,
) -> Status {
    run(|| {
        let ids = unsafe { input(ids, len) };
        let text = unsafe { &*tokenizer }
            .decode(ids, skip_special != 0)
            .map_err(|e| e.to_string())?;
        unsafe { *out = text.into() };
        Ok(())
    })
}

#[no_mangle]
unsafe extern "C" fn oi_tokenizer_set_encode_special_tokens(
    tokenizer: *mut Tokenizer,
    enabled: i32,
) -> Status {
    run(|| {
        unsafe { &mut *tokenizer }.set_encode_special_tokens(enabled != 0);
        Ok(())
    })
}

#[no_mangle]
unsafe extern "C" fn oi_tokenizer_id_to_token(tokenizer: *const Tokenizer, id: u32) -> Bytes {
    catch_unwind(AssertUnwindSafe(|| unsafe { &*tokenizer }.id_to_token(id)))
        .ok()
        .flatten()
        .map_or(Bytes::NONE, Bytes::from)
}

#[no_mangle]
unsafe extern "C" fn oi_tokenizer_token_to_id(
    tokenizer: *const Tokenizer,
    text: *const c_char,
    len: usize,
) -> i64 {
    catch_unwind(AssertUnwindSafe(|| {
        let token = str::from_utf8(unsafe { input(text.cast::<u8>(), len) }).ok()?;
        unsafe { &*tokenizer }.token_to_id(token)
    }))
    .ok()
    .flatten()
    .map_or(-1, i64::from)
}

#[no_mangle]
unsafe extern "C" fn oi_tokenizer_vocab_size(tokenizer: *const Tokenizer) -> usize {
    catch_unwind(AssertUnwindSafe(|| unsafe { &*tokenizer }.get_vocab_size(true)))
        .unwrap_or(0)
}

#[no_mangle]
unsafe extern "C" fn oi_tokenizer_free_bytes(bytes: Bytes) {
    unsafe { bytes.release() };
}

#[no_mangle]
unsafe extern "C" fn oi_tokenizer_free_ids(ids: Ids) {
    unsafe { ids.release() };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panic_is_reported_and_later_calls_succeed() {
        let failure = run(|| panic!("test panic"));
        assert_eq!(failure.code, 2);
        unsafe { oi_tokenizer_free_bytes(failure.message) };
        assert_eq!(run(|| Ok(())).code, 0);
    }

    #[test]
    fn errors_are_independent_and_length_delimited() {
        let first = run(|| Err("one\0two".into()));
        let second = run(|| Err("next".into()));
        assert_eq!(first.code, 1);
        unsafe {
            oi_tokenizer_free_bytes(second.message);
            assert_eq!(input(first.message.data, first.message.len), b"one\0two");
            oi_tokenizer_free_bytes(first.message);
        }
    }
}
