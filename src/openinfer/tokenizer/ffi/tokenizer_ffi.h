#ifndef OPENINFER_TOKENIZER_FFI_TOKENIZER_FFI_H_
#define OPENINFER_TOKENIZER_FFI_TOKENIZER_FFI_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Private ABI. HfTokenizer owns the handle and serializes all its uses.
// Inputs are borrowed for one call. Empty inputs may have a null pointer.
// Successful calls transfer their output buffers to the caller, which must
// return them to Rust with the matching free function, including empty ones.
typedef struct OiTokenizer OiTokenizer;

typedef struct {
  const char* data;
  size_t len;
} OiBytes;

typedef struct {
  const uint32_t* data;
  size_t len;
} OiIds;

enum { OI_OK = 0, OI_ERROR = 1, OI_PANIC = 2 };

// On failure, the output is untouched. Free the owned message with
// oi_tokenizer_free_bytes. No thread-local error or shared output slots.
typedef struct {
  int32_t code;
  OiBytes message;
} OiStatus;

OiStatus oi_tokenizer_new(const char* json, size_t len, OiTokenizer** out);
void oi_tokenizer_free(OiTokenizer* tokenizer);
OiStatus oi_tokenizer_encode(const OiTokenizer* tokenizer, const char* text,
                             size_t len, OiIds* out);
OiStatus oi_tokenizer_decode(const OiTokenizer* tokenizer, const uint32_t* ids,
                             size_t len, int32_t skip_special, OiBytes* out);
OiStatus oi_tokenizer_set_encode_special_tokens(OiTokenizer* tokenizer,
                                                int32_t enabled);

// Lookup misses return a null buffer or -1. All uint32_t IDs are valid.
OiBytes oi_tokenizer_id_to_token(const OiTokenizer* tokenizer, uint32_t id);
int64_t oi_tokenizer_token_to_id(const OiTokenizer* tokenizer, const char* text,
                                 size_t len);
size_t oi_tokenizer_vocab_size(const OiTokenizer* tokenizer);

void oi_tokenizer_free_bytes(OiBytes bytes);
void oi_tokenizer_free_ids(OiIds ids);

#ifdef __cplusplus
}
#endif

#endif  // OPENINFER_TOKENIZER_FFI_TOKENIZER_FFI_H_
