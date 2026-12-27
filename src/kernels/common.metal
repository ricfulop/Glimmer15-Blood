#include <metal_stdlib>
#if defined(GLIMMER_METAL4_NAX) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define HAS_METAL4_NAX 1
#endif
using namespace metal;
constant uint FC_ROWS     [[function_constant(0)]];
constant uint FC_HEADS    [[function_constant(1)]];
constant uint FC_KV_HEADS [[function_constant(2)]];
constant uint FC_HEAD_DIM [[function_constant(3)]];
constant uint FC_CHUNK    [[function_constant(4)]];
struct MmParams   { uint n_in, n_out, n_rows, row_bytes; };
struct NaxParams  { uint n_in, n_out, n_rows, row_bytes, out_off, n_stripe, pad0, pad1; };
struct AttnParams { uint prefix_len, prefix_cap, tail_cap, agent_stride, n_prefix_parts, n_parts; float scale; uint pos0; uint swa_win; uint pad; };
struct NormParams { uint n_rows, n_embd; float eps; };
struct QkNormParams { uint n_rows, n_heads, head_dim; float eps; };
struct RopeParams { uint n_rows, n_heads, head_dim, head_stride; };
struct VecParams  { uint n, n_rows, row_bytes; };
struct ScaleCapParams { uint n; float scale; float softcap; uint pad; };
