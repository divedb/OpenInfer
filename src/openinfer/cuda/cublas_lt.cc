#include "openinfer/cuda/cublas_lt.h"

#include <utility>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/internal/error.h"
#include "openinfer/cuda/internal/ptr.h"

namespace openinfer::cuda {

namespace internal {

std::string CublasStatusName(cublasStatus_t status) {
  switch (status) {
    case CUBLAS_STATUS_SUCCESS:
      return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED:
      return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED:
      return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE:
      return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH:
      return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_MAPPING_ERROR:
      return "CUBLAS_STATUS_MAPPING_ERROR";
    case CUBLAS_STATUS_EXECUTION_FAILED:
      return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR:
      return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED:
      return "CUBLAS_STATUS_NOT_SUPPORTED";
    case CUBLAS_STATUS_LICENSE_ERROR:
      return "CUBLAS_STATUS_LICENSE_ERROR";
  }
  return "CUBLAS_STATUS_unknown";
}

absl::Status CublasStatus(cublasStatus_t result, std::string_view op) {
  if (result == CUBLAS_STATUS_SUCCESS) {
    return absl::OkStatus();
  }
  return absl::InternalError(absl::StrCat(op, ": ", CublasStatusName(result)));
}

namespace {

// RAII descriptors for one matmul/transform call. Movable: a moved-from
// descriptor holds a null handle.
class MatmulDesc {
 public:
  MatmulDesc(cublasComputeType_t compute, cudaDataType_t scale) {
    status_ =
        internal::CublasStatus(cublasLtMatmulDescCreate(&desc_, compute, scale),
                               "cublasLtMatmulDescCreate");
  }
  MatmulDesc(MatmulDesc&& other) noexcept
      : status_(std::move(other.status_)),
        desc_(std::exchange(other.desc_, nullptr)) {}
  MatmulDesc& operator=(MatmulDesc&& other) noexcept {
    if (this != &other) {
      Destroy();
      status_ = std::move(other.status_);
      desc_ = std::exchange(other.desc_, nullptr);
    }
    return *this;
  }
  MatmulDesc(const MatmulDesc&) = delete;
  MatmulDesc& operator=(const MatmulDesc&) = delete;
  ~MatmulDesc() { Destroy(); }

  [[nodiscard]] const absl::Status& status() const { return status_; }
  [[nodiscard]] cublasLtMatmulDesc_t handle() const { return desc_; }

 private:
  void Destroy() {
    if (desc_ != nullptr) {
      const absl::Status destroy = internal::CublasStatus(
          cublasLtMatmulDescDestroy(desc_), "cublasLtMatmulDescDestroy");
      if (!destroy.ok()) {
        LOG(ERROR) << destroy;
      }
      desc_ = nullptr;
    }
  }

  absl::Status status_;
  cublasLtMatmulDesc_t desc_ = nullptr;
};

class MatrixLayout {
 public:
  MatrixLayout(cudaDataType_t dtype, std::size_t rows, std::size_t cols,
               std::size_t ld, bool row_major) {
    status_ = internal::CublasStatus(
        cublasLtMatrixLayoutCreate(
            &layout_, dtype, static_cast<std::uint64_t>(rows),
            static_cast<std::uint64_t>(cols), static_cast<std::int64_t>(ld)),
        "cublasLtMatrixLayoutCreate");
    if (!status_.ok() || !row_major) {
      return;
    }
    // cuBLASLt is column-major by default.
    const cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
    status_ = internal::CublasStatus(
        cublasLtMatrixLayoutSetAttribute(layout_, CUBLASLT_MATRIX_LAYOUT_ORDER,
                                         &order, sizeof(order)),
        "cublasLtMatrixLayoutSetAttribute(ORDER)");
  }
  MatrixLayout(MatrixLayout&& other) noexcept
      : status_(std::move(other.status_)),
        layout_(std::exchange(other.layout_, nullptr)) {}
  MatrixLayout& operator=(MatrixLayout&& other) noexcept {
    if (this != &other) {
      Destroy();
      status_ = std::move(other.status_);
      layout_ = std::exchange(other.layout_, nullptr);
    }
    return *this;
  }
  MatrixLayout(const MatrixLayout&) = delete;
  MatrixLayout& operator=(const MatrixLayout&) = delete;
  ~MatrixLayout() { Destroy(); }

  [[nodiscard]] const absl::Status& status() const { return status_; }
  [[nodiscard]] cublasLtMatrixLayout_t handle() const { return layout_; }

  /// \brief Turns the layout strided-batched: `count` matrices, one
  /// `stride` apart in elements.
  [[nodiscard]] absl::Status SetBatched(std::size_t count, std::size_t stride) {
    const auto batch_count = static_cast<std::int32_t>(count);
    OPENINFER_RETURN_IF_ERROR(internal::CublasStatus(
        cublasLtMatrixLayoutSetAttribute(layout_,
                                         CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                         &batch_count, sizeof(batch_count)),
        "cublasLtMatrixLayoutSetAttribute(BATCH_COUNT)"));
    const auto batch_stride = static_cast<std::int64_t>(stride);
    return internal::CublasStatus(
        cublasLtMatrixLayoutSetAttribute(
            layout_, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &batch_stride,
            sizeof(batch_stride)),
        "cublasLtMatrixLayoutSetAttribute(STRIDED_BATCH_OFFSET)");
  }

 private:
  void Destroy() {
    if (layout_ != nullptr) {
      const absl::Status destroy = internal::CublasStatus(
          cublasLtMatrixLayoutDestroy(layout_), "cublasLtMatrixLayoutDestroy");
      if (!destroy.ok()) {
        LOG(ERROR) << destroy;
      }
      layout_ = nullptr;
    }
  }

  absl::Status status_;
  cublasLtMatrixLayout_t layout_ = nullptr;
};

class TransformDesc {
 public:
  explicit TransformDesc(cudaDataType_t scale) {
    status_ =
        internal::CublasStatus(cublasLtMatrixTransformDescCreate(&desc_, scale),
                               "cublasLtMatrixTransformDescCreate");
  }
  TransformDesc(TransformDesc&& other) noexcept
      : status_(std::move(other.status_)),
        desc_(std::exchange(other.desc_, nullptr)) {}
  TransformDesc& operator=(TransformDesc&& other) noexcept {
    if (this != &other) {
      Destroy();
      status_ = std::move(other.status_);
      desc_ = std::exchange(other.desc_, nullptr);
    }
    return *this;
  }
  TransformDesc(const TransformDesc&) = delete;
  TransformDesc& operator=(const TransformDesc&) = delete;
  ~TransformDesc() { Destroy(); }

  [[nodiscard]] const absl::Status& status() const { return status_; }
  [[nodiscard]] cublasLtMatrixTransformDesc_t handle() const { return desc_; }

 private:
  void Destroy() {
    if (desc_ != nullptr) {
      const absl::Status destroy =
          internal::CublasStatus(cublasLtMatrixTransformDescDestroy(desc_),
                                 "cublasLtMatrixTransformDescDestroy");
      if (!destroy.ok()) {
        LOG(ERROR) << destroy;
      }
      desc_ = nullptr;
    }
  }

  absl::Status status_;
  cublasLtMatrixTransformDesc_t desc_ = nullptr;
};

class MatmulPreference {
 public:
  MatmulPreference() {
    status_ = internal::CublasStatus(cublasLtMatmulPreferenceCreate(&pref_),
                                     "cublasLtMatmulPreferenceCreate");
    if (!status_.ok()) {
      return;
    }
    // Reject algorithms that split the reduction: they are the
    // non-deterministic ones.
    const cublasLtReductionScheme_t scheme = CUBLASLT_REDUCTION_SCHEME_NONE;
    status_ = internal::CublasStatus(
        cublasLtMatmulPreferenceSetAttribute(
            pref_, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &scheme,
            sizeof(scheme)),
        "cublasLtMatmulPreferenceSetAttribute(REDUCTION_SCHEME_MASK)");
  }
  MatmulPreference(MatmulPreference&& other) noexcept
      : status_(std::move(other.status_)),
        pref_(std::exchange(other.pref_, nullptr)) {}
  MatmulPreference& operator=(MatmulPreference&& other) noexcept {
    if (this != &other) {
      Destroy();
      status_ = std::move(other.status_);
      pref_ = std::exchange(other.pref_, nullptr);
    }
    return *this;
  }
  MatmulPreference(const MatmulPreference&) = delete;
  MatmulPreference& operator=(const MatmulPreference&) = delete;
  ~MatmulPreference() { Destroy(); }

  [[nodiscard]] const absl::Status& status() const { return status_; }
  [[nodiscard]] cublasLtMatmulPreference_t handle() const { return pref_; }

 private:
  void Destroy() {
    if (pref_ != nullptr) {
      const absl::Status destroy =
          internal::CublasStatus(cublasLtMatmulPreferenceDestroy(pref_),
                                 "cublasLtMatmulPreferenceDestroy");
      if (!destroy.ok()) {
        LOG(ERROR) << destroy;
      }
      pref_ = nullptr;
    }
  }

  absl::Status status_;
  cublasLtMatmulPreference_t pref_ = nullptr;
};

}  // namespace

/// \brief The three layouts of a matmul call: a (k x m column-major), b
/// (n x k row-major) and c (n x m column-major) — the row-major
/// convention of the public API, expressed as cuBLASLt's column-major
/// layouts with the product issued swapped (b x a).
struct MatmulLayouts {
  MatrixLayout a;
  MatrixLayout b;
  MatrixLayout c;
};

absl::StatusOr<MatmulLayouts> MakeMatmulLayouts(const MatmulArgs& args) {
  const std::size_t a_ld = args.a_ld.value_or(args.k);
  const std::size_t b_ld = args.b_ld.value_or(args.k);
  const std::size_t c_ld = args.c_ld.value_or(args.n);

  MatmulLayouts layouts{
      MatrixLayout(args.w_dtype, args.k, args.m, a_ld, false),
      MatrixLayout(args.w_dtype, args.n, args.k, b_ld, true),
      MatrixLayout(args.t_dtype, args.n, args.m, c_ld, false)};
  OPENINFER_RETURN_IF_ERROR(layouts.a.status());
  OPENINFER_RETURN_IF_ERROR(layouts.b.status());
  OPENINFER_RETURN_IF_ERROR(layouts.c.status());

  if (args.batch.has_value()) {
    const std::size_t count = (*args.batch)[0];
    OPENINFER_RETURN_IF_ERROR(layouts.a.SetBatched(count, (*args.batch)[1]));
    OPENINFER_RETURN_IF_ERROR(layouts.b.SetBatched(count, (*args.batch)[2]));
    OPENINFER_RETURN_IF_ERROR(layouts.c.SetBatched(count, (*args.batch)[3]));
  }
  return layouts;
}

absl::Status MatmulRaw(const MatmulArgs& args, const cublasLtMatmulAlgo_t* algo,
                       CUstream stream) {
  const MatmulDesc desc(CUBLAS_COMPUTE_32F, CUDA_R_32F);
  OPENINFER_RETURN_IF_ERROR(desc.status());
  OPENINFER_ASSIGN_OR_RETURN(const MatmulLayouts layouts,
                             MakeMatmulLayouts(args));

  const float beta = args.accumulate ? 1.0F : 0.0F;

  return internal::CublasStatus(
      cublasLtMatmul(args.handle, desc.handle(), &args.alpha,
                     internal::ConstVoidPtr(args.b), layouts.b.handle(),
                     internal::ConstVoidPtr(args.a), layouts.a.handle(), &beta,
                     internal::VoidPtr(args.res), layouts.c.handle(),
                     internal::VoidPtr(args.res), layouts.c.handle(), algo,
                     nullptr, 0, internal::RuntimeStream(stream)),
      "cublasLtMatmul");
}

absl::StatusOr<std::optional<cublasLtMatmulAlgo_t>> MatmulHeuristicRaw(
    const MatmulArgs& args) {
  const MatmulDesc desc(CUBLAS_COMPUTE_32F, CUDA_R_32F);
  OPENINFER_RETURN_IF_ERROR(desc.status());
  OPENINFER_ASSIGN_OR_RETURN(const MatmulLayouts layouts,
                             MakeMatmulLayouts(args));

  const MatmulPreference preference;
  OPENINFER_RETURN_IF_ERROR(preference.status());

  cublasLtMatmulHeuristicResult_t heuristic = {};
  int count = 0;
  OPENINFER_RETURN_IF_ERROR(internal::CublasStatus(
      cublasLtMatmulAlgoGetHeuristic(
          args.handle, desc.handle(), layouts.b.handle(), layouts.a.handle(),
          layouts.c.handle(), layouts.c.handle(), preference.handle(), 1,
          &heuristic, &count),
      "cublasLtMatmulAlgoGetHeuristic"));
  if (count == 0) {
    return std::optional<cublasLtMatmulAlgo_t>(std::nullopt);
  }
  return std::optional<cublasLtMatmulAlgo_t>(heuristic.algo);
}

absl::Status TransposeRaw(const TransposeArgs& args, CUstream stream) {
  const TransformDesc desc(CUDA_R_32F);
  OPENINFER_RETURN_IF_ERROR(desc.status());

  const MatrixLayout layout_mat(args.dtype, args.m, args.k, args.ld, true);
  OPENINFER_RETURN_IF_ERROR(layout_mat.status());
  const MatrixLayout layout_res(args.dtype, args.m, args.k, args.m, false);
  OPENINFER_RETURN_IF_ERROR(layout_res.status());

  const float alpha = 1.0F;
  const float beta = 0.0F;

  return internal::CublasStatus(
      cublasLtMatrixTransform(args.handle, desc.handle(), &alpha,
                              internal::ConstVoidPtr(args.mat),
                              layout_mat.handle(), &beta, nullptr, nullptr,
                              internal::VoidPtr(args.res), layout_res.handle(),
                              internal::RuntimeStream(stream)),
      "cublasLtMatrixTransform");
}

}  // namespace internal

absl::StatusOr<CublasLt> CublasLt::Create() {
  cublasLtHandle_t handle = nullptr;
  OPENINFER_RETURN_IF_ERROR(
      internal::CublasStatus(cublasLtCreate(&handle), "cublasLtCreate"));
  return CublasLt(handle);
}

CublasLt::CublasLt(CublasLt&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)) {}

CublasLt& CublasLt::operator=(CublasLt&& other) noexcept {
  if (this != &other) {
    Destroy();
    handle_ = std::exchange(other.handle_, nullptr);
  }
  return *this;
}

CublasLt::~CublasLt() { Destroy(); }

void CublasLt::Destroy() {
  if (handle_ != nullptr) {
    const absl::Status destroy =
        internal::CublasStatus(cublasLtDestroy(handle_), "cublasLtDestroy");
    if (!destroy.ok()) {
      LOG(ERROR) << destroy;
    }
    handle_ = nullptr;
  }
}

}  // namespace openinfer::cuda
