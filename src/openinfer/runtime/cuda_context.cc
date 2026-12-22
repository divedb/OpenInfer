#include "openinfer/runtime/cuda_context.h"

#include <utility>

#include "absl/status/statusor.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/event.h"
#include "openinfer/cuda/stream.h"

namespace openinfer::runtime {

absl::StatusOr<CudaContextCore> CudaContextCore::New(int ordinal) {
  OPENINFER_ASSIGN_OR_RETURN(cuda::Device device, cuda::Device::Get(ordinal));
  OPENINFER_ASSIGN_OR_RETURN(WorkStreamSet work_streams,
                             WorkStreamSet::New(device));

  // The parameter copy stream and its readiness events.
  OPENINFER_ASSIGN_OR_RETURN(cuda::Stream param_stream, device.NewStream());
  OPENINFER_ASSIGN_OR_RETURN(cuda::Event ready_for_params, device.NewEvent());
  OPENINFER_ASSIGN_OR_RETURN(cuda::Event params_ready, device.NewEvent());

  // The output copy stream and its readiness events.
  OPENINFER_ASSIGN_OR_RETURN(cuda::Stream output_stream, device.NewStream());
  OPENINFER_ASSIGN_OR_RETURN(cuda::Event ready_for_output, device.NewEvent());
  OPENINFER_ASSIGN_OR_RETURN(cuda::Event output_ready, device.NewEvent());

  // The hidden-state handoff stream and its readiness events.
  OPENINFER_ASSIGN_OR_RETURN(cuda::Stream hs_stream, device.NewStream());
  OPENINFER_ASSIGN_OR_RETURN(cuda::Event ready_for_hs_in, device.NewEvent());
  OPENINFER_ASSIGN_OR_RETURN(cuda::Event hs_in_ready, device.NewEvent());
  OPENINFER_ASSIGN_OR_RETURN(cuda::Event hs_out_ready, device.NewEvent());
  OPENINFER_ASSIGN_OR_RETURN(cuda::Event ready_for_hs_out, device.NewEvent());

  // The MoE expert routing readiness event.
  OPENINFER_ASSIGN_OR_RETURN(cuda::Event expert_route_ready, device.NewEvent());

  return CudaContextCore(std::move(device), std::move(work_streams),
                         std::move(param_stream), std::move(output_stream),
                         std::move(hs_stream), std::move(ready_for_params),
                         std::move(params_ready), std::move(ready_for_output),
                         std::move(output_ready), std::move(ready_for_hs_in),
                         std::move(hs_in_ready), std::move(hs_out_ready),
                         std::move(ready_for_hs_out),
                         std::move(expert_route_ready));
}

}  // namespace openinfer::runtime
