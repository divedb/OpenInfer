// The SM80 family entry point: the thin translation unit the NVRTC
// dispatch compiles. Every operator of the family reaches the device
// through a lowered name expression collected by the kernel compiler.
#include "sm80/defs.cuh"
#include "sm80/shared.cuh"
