#ifndef OPENINFER_CUDA_INTERNAL_ERROR_H_
#define OPENINFER_CUDA_INTERNAL_ERROR_H_

#include <cublasLt.h>
#include <cuda.h>
#include <nvrtc.h>

#include <string>
#include <string_view>

#ifdef OPENINFER_HAVE_NCCL
#include <nccl.h>
#endif

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"

namespace openinfer::cuda::internal {

/// \brief Converts a driver API result to a status.
///
/// \param result The `CUresult` code a driver API call returned.
/// \param op     The failing operation, as spelled at the call site
///               (`"cuMemAlloc"`).
///
/// \return `OkStatus`, or `Internal` carrying the driver's error name and
///         description.
[[nodiscard]] inline absl::Status CuStatus(CUresult result,
                                           std::string_view op) {
  if (result == CUDA_SUCCESS) {
    return absl::OkStatus();
  }
  const char* name = nullptr;
  const char* text = nullptr;
  const CUresult name_result = cuGetErrorName(result, &name);
  const CUresult text_result = cuGetErrorString(result, &text);
  std::string detail = absl::StrCat("CUresult(", static_cast<int>(result), ")");
  if (name_result == CUDA_SUCCESS && name != nullptr) {
    detail = name;
  }
  if (text_result == CUDA_SUCCESS && text != nullptr) {
    absl::StrAppend(&detail, ": ", text);
  }
  return absl::InternalError(absl::StrCat(op, ": ", detail));
}

/// \brief Converts an NVRTC result to a status.
///
/// \param result The `nvrtcResult` code an NVRTC call returned.
/// \param op     The failing operation (`"nvrtcCompileProgram"`).
/// \param log    The program's build log, when one exists; appended to the
///               message.
///
/// \return `OkStatus`, or `Internal` carrying NVRTC's error text and the
///         build log.
[[nodiscard]] inline absl::Status NvrtcStatus(nvrtcResult result,
                                              std::string_view op,
                                              std::string_view log = "") {
  if (result == NVRTC_SUCCESS) {
    return absl::OkStatus();
  }
  const char* text = nvrtcGetErrorString(result);
  std::string message = absl::StrCat(op, ": ", text);
  if (!log.empty()) {
    absl::StrAppend(&message, "; log: ", log);
  }
  return absl::InternalError(std::move(message));
}

/// \brief Names a cuBLASLt status code.
///
/// cuBLASLt has no error-string API; the names mirror the enum.
///
/// \param status The `cublasStatus_t` code a cuBLASLt call returned.
///
/// \return The status name, `"CUBLAS_STATUS_<name>"`.
[[nodiscard]] std::string CublasStatusName(cublasStatus_t status);

/// \brief Converts a cuBLASLt status to a status.
///
/// \param result The `cublasStatus_t` code a cuBLASLt call returned.
/// \param op     The failing operation (`"cublasLtMatmul"`).
///
/// \return `OkStatus`, or `Internal` carrying the cuBLASLt status name.
[[nodiscard]] absl::Status CublasStatus(cublasStatus_t result,
                                        std::string_view op);

#ifdef OPENINFER_HAVE_NCCL
/// \brief Converts an NCCL result to a status.
///
/// \param result The `ncclResult_t` code an NCCL call returned.
/// \param op     The failing operation (`"ncclAllReduce"`).
///
/// \return `OkStatus`, or `Internal` carrying NCCL's error text.
[[nodiscard]] inline absl::Status NcclStatus(ncclResult_t result,
                                             std::string_view op) {
  if (result == ncclSuccess) {
    return absl::OkStatus();
  }
  const char* text = ncclGetErrorString(result);
  return absl::InternalError(
      absl::StrCat(op, ": ", text == nullptr ? "nccl result" : text));
}
#endif  // OPENINFER_HAVE_NCCL

}  // namespace openinfer::cuda::internal

#endif  // OPENINFER_CUDA_INTERNAL_ERROR_H_
