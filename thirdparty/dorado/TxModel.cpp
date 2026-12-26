#include "TxModel.h"

#include <ATen/Functions.h>
#include <ATen/TensorIndexing.h>
#include <c10/core/ScalarType.h>
#include <torch/nn/functional/padding.h>
#include <torch/nn/options/padding.h>
#include <torch/types.h>
#include <torch/version.h>

#include <cmath>
#include <ATen/ops/scaled_dot_product_attention.h>

#include <stdexcept>
#include <unordered_map>
#include <mutex>
#include <string>
#include <cctype>
#include <cstdio>

#include <openfish/trace.h>

using namespace torch::nn;
using Slice = torch::indexing::Slice;

#ifdef OPENFISH_TRACE
// Profiler range names (make trace=1; npu-adapting/profiler-plan.md), one stable string each:
// "op:<op>" for an op call and "layer:<i>" for encoder layer i.
static const char *op_trace_name(const char *op) {
    static std::mutex mutex;
    static std::unordered_map<std::string, std::string> names;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = names.find(op);
    if (it == names.end()) it = names.emplace(op, std::string("op:") + op).first;
    return it->second.c_str();
}

static const char *layer_trace_name(size_t i) {
    static std::mutex mutex;
    static std::unordered_map<size_t, std::string> names;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = names.find(i);
    if (it == names.end()) it = names.emplace(i, "layer:" + std::to_string(i)).first;
    return it->second.c_str();
}
#endif

#ifdef OPENFISH_DUMP
// Debug-only tensor dump for validating NPU kernels against this CPU path
// (openfish/npu). Build with -DOPENFISH_DUMP; runtime-enabled by OPENFISH_DUMP_DIR.
// Dumps encoder layers [0, OPENFISH_DUMP_LAYERS) (default 1) of the first forward
// pass as .npy, keeping the leading OPENFISH_DUMP_ROWS batch rows (default 4) of
// activations, plus <dir>/manifest.tsv with full shapes. OPENFISH_DUMP_EXIT=1 exits
// the process after the last dumped layer. OPENFISH_DUMP_TAIL=1 also dumps the upsample and
// CRF linears (as layer 99) of the first forward, exiting after them instead.
// Assumes one runner (-r 1, the default).
#include <cstdio>
#include <cstdlib>

static int dump_layer = -1;
static int64_t dump_encoder_calls = 0;
static bool dump_tail_pending = true;

static int64_t dump_env_int(const char *name, int64_t dflt) {
    const char *v = std::getenv(name);
    return v ? std::atoll(v) : dflt;
}

static std::string dump_shape_str(const torch::Tensor &t, const char *sep) {
    std::string s;
    for (int64_t i = 0; i < t.dim(); ++i) {
        s += (i ? sep : "") + std::to_string(t.size(i));
    }
    return s;
}

static std::string dump_stride_str(const torch::Tensor &t) {
    std::string s;
    for (int64_t i = 0; i < t.dim(); ++i) {
        s += (i ? "," : "") + std::to_string(t.stride(i));
    }
    return s;
}

// batched: activation whose dim 0 is the batch (sliced to the leading rows);
// otherwise a parameter/buffer saved whole.
static void dump_tensor(const char *site, const torch::Tensor &t, bool batched = true) {
    const char *dir = std::getenv("OPENFISH_DUMP_DIR");
    if (!dir || dump_layer < 0 || !t.defined()) {
        return;
    }
    torch::Tensor s = t.detach();
    if (batched && s.dim() > 0) {
        s = s.narrow(0, 0, std::min<int64_t>(s.size(0), dump_env_int("OPENFISH_DUMP_ROWS", 4)));
    }
    s = s.to(torch::kCPU).contiguous();

    const char *descr = nullptr;
    switch (s.scalar_type()) {
        case torch::kFloat32: descr = "<f4"; break;
        case torch::kFloat16: descr = "<f2"; break;
        case torch::kFloat64: descr = "<f8"; break;
        case torch::kInt64: descr = "<i8"; break;
        case torch::kInt32: descr = "<i4"; break;
        case torch::kBool: descr = "|b1"; break;
        default:
            ERROR("OPENFISH_DUMP: unsupported dtype for %s", site);
            return;
    }

    const std::string name = "L" + std::to_string(dump_layer) + "_" + site + ".npy";
    const std::string path = std::string(dir) + "/" + name;
    std::string shape = "(" + dump_shape_str(s, ", ") + (s.dim() == 1 ? ",)" : ")");
    std::string header = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': " + shape + ", }";
    header.append(64 - (10 + header.size() + 1) % 64, ' ');
    header += '\n';

    FILE *fp = std::fopen(path.c_str(), "wb");
    if (!fp) {
        ERROR("OPENFISH_DUMP: cannot open %s", path.c_str());
        return;
    }
    const uint16_t header_len = header.size();
    std::fwrite("\x93NUMPY\x01\x00", 1, 8, fp);
    std::fwrite(&header_len, sizeof(header_len), 1, fp);
    std::fwrite(header.data(), 1, header.size(), fp);
    std::fwrite(s.data_ptr(), s.element_size(), s.numel(), fp);
    std::fclose(fp);

    const std::string manifest = std::string(dir) + "/manifest.tsv";
    FILE *mf = std::fopen(manifest.c_str(), "a");
    if (mf) {
        std::fprintf(mf, "%d\t%s\t%s\t%s\t%s\t%s\t%s\n", dump_layer, site,
                     dump_shape_str(t, "x").c_str(), dump_shape_str(s, "x").c_str(),
                     dump_stride_str(t).c_str(), descr, name.c_str());
        std::fclose(mf);
    }
}
#endif

void apply_rounding(torch::Tensor &t, int remove_bits) {
    // Round Float16 tensor elements such that the last `remove_bits` of the mantissa are 0s.
    // TODO: this is slightly dangerous as it will turn numbers close to +/-65304 into +/-inf
    t.view(torch::kI16).add_(1 << (remove_bits - 1));
    t.view(torch::kI16).bitwise_and_(0x10000 - (1 << remove_bits));
}

torch::Tensor scaled_dot_product_attention_naive(
    const torch::Tensor &q,
    const torch::Tensor &k,
    const torch::Tensor &v,
    const torch::Tensor &mask
) {
    auto matmul_qk = torch::matmul(q, k.transpose(-2, -1));

    auto d_k = k.size(-1);
    matmul_qk = matmul_qk / std::sqrt(d_k);

    if (mask.defined()) {
        matmul_qk = matmul_qk + (mask.logical_not() * -1e9);
    }

    auto weights = torch::softmax(matmul_qk, -1);
    return torch::matmul(weights, v);
}

RMSNormImpl::RMSNormImpl(int hidden_size_) : hidden_size(hidden_size_) {
    weight = torch::ones({hidden_size});
    register_parameter("weight", weight, false);
}

torch::Tensor RMSNormImpl::forward(torch::Tensor x) {
    torch::Tensor rstd = torch::rsqrt(x.square().mean(-1, true).add_(eps));
    x.mul_(rstd).mul_(weight);
    return x;
}

GatedMLPImpl::GatedMLPImpl(int in_features_, int hidden_features_)
    : in_features(in_features_), hidden_features(hidden_features_) {
    fc1 = register_module("fc1", Linear(LinearOptions(in_features, 2 * hidden_features).bias(false)));
    fc2 = register_module("fc2", Linear(LinearOptions(hidden_features, in_features).bias(false)));
};

#ifdef HAVE_NPU
// The openfish NPU backend takes float32 host memory. On the GPU path (fp16 on the iGPU) tensors are copied
// to the host and back around each NPU call.
static bool is_host_f32(const torch::Tensor &t) {
    return t.device().is_cpu() && t.scalar_type() == torch::kFloat32;
}

static torch::Tensor to_host_f32(const torch::Tensor &t) {
    return is_host_f32(t) ? t.contiguous() : t.to(torch::kCPU, torch::kFloat32).contiguous();
}

// iGPU path: cast to bf16 on the GPU, then copy the 2-byte values to the host (no CPU-side conversion).
static torch::Tensor to_host_bf16(const torch::Tensor &t) {
    return t.to(torch::kBFloat16).to(torch::kCPU).contiguous();
}

static const uint16_t *bf16_ptr(const torch::Tensor &t) { return reinterpret_cast<const uint16_t *>(t.data_ptr()); }
static uint16_t *bf16_ptr(torch::Tensor &t) { return reinterpret_cast<uint16_t *>(t.data_ptr()); }

// Back to the original device and dtype: copy the bf16 values over, then cast on that device.
static torch::Tensor from_host_bf16(const torch::Tensor &host, const torch::Tensor &like) {
    return host.to(like.device()).to(like.scalar_type());
}

// Host float32 copy of a weight, made once per weight tensor (the NPU caches its bf16 copy by this pointer).
static const float *host_weight_f32(const torch::Tensor &w) {
    if (is_host_f32(w) && w.is_contiguous()) {
        return w.data_ptr<float>();
    }
    static std::mutex mutex;
    static std::unordered_map<const void *, torch::Tensor> cache;
    std::lock_guard<std::mutex> guard(mutex);
    auto it = cache.find(w.data_ptr());
    if (it == cache.end()) {
        it = cache.emplace(w.data_ptr(), to_host_f32(w)).first;
    }
    return it->second.data_ptr<float>();
}

// OPENFISH_NPU_GEMM_OUT=f32: NPU GEMMs return the fp32 accumulator (needed with the f32-out GEMM ELFs,
// kernels/gemm_f32out); default bf16 (the fused-cast and bfp16w ELFs' bf16 output). OPENFISH_NPU_GEMM_OUT_<OP> (op
// upper-cased, e.g. _CONV) overrides it for one op, to match a per-op artifact folder (OPENFISH_NPU_GEMM_ARTIFACTS_<OP>).
bool npu_gemm_out_f32(const char *op) {
    static std::mutex mutex;
    static std::unordered_map<std::string, bool> cache;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = cache.find(op);
    if (it == cache.end()) {
        std::string var = "OPENFISH_NPU_GEMM_OUT_";
        for (const char *c = op; *c; ++c) var += (char)std::toupper((unsigned char)*c);
        const char *e = std::getenv(var.c_str());
        if (!e) e = std::getenv("OPENFISH_NPU_GEMM_OUT");
        it = cache.emplace(op, e && std::string(e) == "f32").first;
    }
    return it->second;
}

// Chained NPU ops, step 1 (porting target C1): an NPU result that goes straight into another NPU op stays bf16, so the
// consumer's cast to bf16 is a no-op; it is cast back to the model's dtype only where an iGPU op reads it. Zero-copy
// (iGPU) path only. OPENFISH_NPU_KEEP_BF16=0 turns it off (a cast after every NPU op, as before).
static bool npu_keep_bf16_enabled() {
    static const bool on = [] {
        const char *e = std::getenv("OPENFISH_NPU_KEEP_BF16");
        const bool v = !(e && std::string(e) == "0");
        fprintf(stderr, "[slorado] bf16 between consecutive NPU ops: %s\n", v ? "on" : "off (OPENFISH_NPU_KEEP_BF16=0)");
        return v;
    }();
    return on;
}

// True when x is in iGPU memory and both `op` and its consumer `next` run on the NPU with zero-copy.
static bool npu_keep_bf16(const torch::Tensor &x, const char *op, const char *next) {
    return !x.device().is_cpu() && npu_keep_bf16_enabled() && openfish_npu_op_enabled(op) &&
           openfish_npu_op_enabled(next) && openfish_npu_zerocopy_enabled(op) && openfish_npu_zerocopy_enabled(next);
}

// Chained NPU buffers (openfish L; OPENFISH_NPU_CHAIN=1, zero-copy path): a tensor one NPU op hands to another lives
// in NPU-visible iGPU memory (openfish_npu_shared_alloc), which the ops read / write in place instead of copying
// through their own buffers; casts the model needs in between write straight into such memory. Same values as without.
// OPENFISH_NPU_CHAIN=2 (openfish N, R66) also puts in such memory the bf16 input cast and the output of every
// linear_maybe_npu GEMM, including outputs an iGPU op reads (wqkv -> attention, crf -> decode), so they do not copy
// through their staging buffer (wqkv's rope-extended input rows still do). Not conv: its im2col and strided output
// copy are slower in uncached memory than the staging copies they save (R67).
static int npu_chain_level() {
    static const int level = [] {
        const char *e = std::getenv("OPENFISH_NPU_CHAIN");
        const int v = e && std::string(e) == "2" ? 2 : e && std::string(e) == "1" ? 1 : 0;
        fprintf(stderr, "[slorado] chained NPU buffers: %s\n",
                v == 2 ? "on, all GEMM inputs / outputs (OPENFISH_NPU_CHAIN=2)" : v ? "on (OPENFISH_NPU_CHAIN=1)" : "off");
        return v;
    }();
    return level;
}
static bool npu_chain_enabled() { return npu_chain_level() >= 1; }
static bool npu_chain_all() { return npu_chain_level() >= 2; }

// An uninitialised tensor in NPU-visible memory; rows (all but the last dim) padded to a multiple of 65536, which every
// SUP op's launch rows divide, so a last partial launch's whole range is inside the allocation.
static torch::Tensor npu_shared_empty(at::IntArrayRef sizes, torch::ScalarType dtype, const torch::Device &device) {
    constexpr int64_t kRowPad = 65536;
    int64_t numel = 1;
    for (const auto d : sizes) numel *= d;
    const int64_t row = sizes.back(), rows = row ? numel / row : 0;
    const uint64_t bytes = (uint64_t)((rows + kRowPad - 1) / kRowPad * kRowPad) * row * c10::elementSize(dtype);
    void *p = openfish_npu_shared_alloc(bytes);
    return torch::from_blob(p, sizes, [](void *q) { openfish_npu_shared_free(q); },
                            torch::TensorOptions().dtype(dtype).device(device));
}

// t cast to dtype (as t.to(dtype)) into NPU-visible memory
static torch::Tensor npu_shared_cast(const torch::Tensor &t, torch::ScalarType dtype) {
    auto out = npu_shared_empty(t.sizes(), dtype, t.device());
    out.copy_(t);
    return out;
}

// A bf16 NPU GEMM input: x.to(kBFloat16).contiguous(), cast into NPU-visible memory with OPENFISH_NPU_CHAIN=2 (same
// values). An input already bf16 and contiguous is used as it is (an NPU producer's output is already in that memory).
static torch::Tensor npu_gemm_in_bf16(const torch::Tensor &x) {
    if (npu_chain_all() && !(x.scalar_type() == torch::kBFloat16 && x.is_contiguous())) {
        return npu_shared_cast(x, torch::kBFloat16);
    }
    return x.to(torch::kBFloat16).contiguous();
}

// An uninitialised NPU GEMM output: in NPU-visible memory when chained and an NPU op reads it (to_npu), or always with
// OPENFISH_NPU_CHAIN=2; else ordinary iGPU memory.
static torch::Tensor npu_gemm_out_empty(at::IntArrayRef sizes, const torch::TensorOptions &opts, bool to_npu) {
    if ((to_npu && npu_chain_enabled()) || npu_chain_all()) {
        return npu_shared_empty(sizes, opts.dtype().toScalarType(), opts.device());
    }
    return torch::empty(sizes, opts);
}

// Deepnorm residual k = in + x * alpha in bf16: on the NPU (mlir-air axpy, op "residual") or folded on the GPU in
// fp32. on_device: returned in iGPU memory for a zero-copy consumer, else as a host tensor (same values either way);
// the NPU axpy itself runs zero-copy when "residual" is in OPENFISH_NPU_ZEROCOPY.
static torch::Tensor deepnorm_residual_bf16(const torch::Tensor &in, const torch::Tensor &x, float alpha, bool on_device) {
    TRACE_SCOPE("op:residual");
    if (openfish_npu_op_enabled("residual")) {
        if (!in.device().is_cpu() && openfish_npu_zerocopy_enabled("residual")) {
            const auto xb = x.to(torch::kBFloat16).contiguous();
            const auto ib = in.to(torch::kBFloat16).contiguous();
            auto out = torch::empty_like(ib);
            openfish_axpy_npu_dev_bf16(alpha, bf16_ptr(xb), bf16_ptr(ib), bf16_ptr(out), ib.numel());
            return on_device ? out : out.to(torch::kCPU);
        }
        const auto xb = to_host_bf16(x);
        const auto ib = to_host_bf16(in);
        auto out = torch::empty_like(ib);
        openfish_axpy_npu_bf16(alpha, bf16_ptr(xb), bf16_ptr(ib), bf16_ptr(out), ib.numel());
        return on_device ? out.to(in.device()) : out;
    }
    const auto k = (in.to(torch::kFloat32) + x.to(torch::kFloat32) * alpha).to(torch::kBFloat16);
    return on_device ? k.contiguous() : k.to(torch::kCPU).contiguous();
}

// Host fp32 RoPE table for the NPU kernels: T*H rows of [cos(D/2), sin(D/2)] in (t, h) order, from SUP's own tables.
static const torch::Tensor &rope_lut_host(const torch::Tensor &cos_buf, const torch::Tensor &sin_buf, int64_t T, int64_t H, int64_t D) {
    static std::mutex mutex;
    static std::unordered_map<int64_t, torch::Tensor> cache;  // by T * H
    std::lock_guard<std::mutex> guard(mutex);
    auto it = cache.find(T * H);
    if (it == cache.end()) {
        auto c = cos_buf.narrow(0, 0, T).narrow(1, 0, D / 2).to(torch::kCPU, torch::kFloat32);
        auto sn = sin_buf.narrow(0, 0, T).narrow(1, 0, D / 2).to(torch::kCPU, torch::kFloat32);
        auto lut = torch::cat({c, sn}, 1).unsqueeze(1).expand({T, H, D}).reshape({T * H, D}).contiguous();
        it = cache.emplace(T * H, lut).first;
    }
    return it->second;
}

// at::linear, or the openfish NPU GEMM when op is listed in OPENFISH_NPU_OPS (bias added after the NPU call).
// keep_bf16 (zero-copy path): return bf16 for an NPU consumer (npu_keep_bf16) instead of the model's dtype (the weight's).
static torch::Tensor linear_maybe_npu(const char *op, const torch::Tensor &x, const torch::Tensor &weight, const torch::Tensor &bias,
                                      bool keep_bf16 = false) {
    TRACE_SCOPE(op_trace_name(op));  // on the iGPU too, when op is not on the NPU
    if (!openfish_npu_op_enabled(op)) {
        return at::linear(x, weight, bias);
    }
    if (!x.device().is_cpu() && openfish_npu_zerocopy_enabled(op)) {
        // zero-copy (OPENFISH_NPU_ZEROCOPY): the bf16 input and the NPU result stay in iGPU memory; same casts as below
        // (x may already be bf16, from an NPU producer, which makes this cast a no-op)
        const auto out_dtype = keep_bf16 ? torch::kBFloat16 : weight.scalar_type();
        const auto in = npu_gemm_in_bf16(x);
        auto sizes = in.sizes().vec();
        const int64_t in_dim = sizes.back();
        const int64_t out_dim = weight.size(0);
        sizes.back() = out_dim;
        torch::Tensor res;
        if (npu_gemm_out_f32(op)) {
            auto out = torch::empty(sizes, in.options().dtype(torch::kFloat32));
            openfish_linear_npu_dev_bf16_f32(op, bf16_ptr(in), out.data_ptr<float>(), host_weight_f32(weight),
                                             in.numel() / in_dim, in_dim, out_dim);
            res = out.to(out_dtype);
        } else {
            // chained: an NPU consumer (keep_bf16) reads the output in place (any consumer with OPENFISH_NPU_CHAIN=2)
            auto out = npu_gemm_out_empty(sizes, in.options(), keep_bf16);
            openfish_linear_npu_dev_bf16(op, bf16_ptr(in), bf16_ptr(out), host_weight_f32(weight), in.numel() / in_dim,
                                         in_dim, out_dim);
            res = out.to(out_dtype);
        }
        if (bias.defined()) {
            res.add_(bias);
        }
        return res;
    }
    if (!is_host_f32(x)) {
        const auto in = to_host_bf16(x);
        auto sizes = in.sizes().vec();
        const int64_t in_dim = sizes.back();
        const int64_t out_dim = weight.size(0);
        sizes.back() = out_dim;
        torch::Tensor res;
        if (npu_gemm_out_f32(op)) {
            // fp32 accumulator back to the GPU, cast there (no bf16 rounding of the result)
            auto out = torch::empty(sizes, in.options().dtype(torch::kFloat32));
            openfish_linear_npu_bf16_f32(op, bf16_ptr(in), out.data_ptr<float>(), host_weight_f32(weight),
                                         in.numel() / in_dim, in_dim, out_dim);
            res = from_host_bf16(out, x);
        } else {
            auto out = torch::empty(sizes, in.options());
            openfish_linear_npu_bf16(op, bf16_ptr(in), bf16_ptr(out), host_weight_f32(weight), in.numel() / in_dim, in_dim,
                                     out_dim);
            res = from_host_bf16(out, x);
        }
        if (bias.defined()) {
            res.add_(bias);
        }
        return res;
    }
    const auto in = to_host_f32(x);
    auto sizes = in.sizes().vec();
    const int64_t in_dim = sizes.back();
    const int64_t out_dim = weight.size(0);
    sizes.back() = out_dim;
    auto out = torch::empty(sizes, in.options());
    openfish_linear_npu(op, in.data_ptr<float>(), out.data_ptr<float>(), host_weight_f32(weight),
                        in.numel() / in_dim, in_dim, out_dim);
    if (!is_host_f32(x)) {
        out = out.to(x.device(), x.scalar_type());
    }
    if (bias.defined()) {
        out.add_(bias);
    }
    return out;
}

// openfish silu_mul on the NPU: t[..., 2K] = [y ‖ gate] -> [..., K]. out_dtype (zero-copy path): bf16 for an NPU
// consumer, else the model's dtype.
static torch::Tensor silu_mul_npu_tensor(const torch::Tensor &t, torch::Dtype out_dtype) {
    if (!t.device().is_cpu() && openfish_npu_zerocopy_enabled("silu_mul")) {
        // zero-copy: cast and split [y | gate] on the iGPU; the NPU reads gate/up and writes out in iGPU memory
        const auto tb = t.to(torch::kBFloat16);
        const int64_t K = t.size(2) / 2;
        const auto up = tb.narrow(2, 0, K).contiguous();
        const auto gate = tb.narrow(2, K, K).contiguous();
        auto out = torch::empty({t.size(0), t.size(1), K}, tb.options());
        openfish_silu_mul_npu_dev_bf16(bf16_ptr(gate), bf16_ptr(up), bf16_ptr(out), (uint64_t)out.numel());
        return out.to(out_dtype);
    }
    if (!is_host_f32(t)) {
        const auto in = to_host_bf16(t);
        auto out = torch::empty({in.size(0), in.size(1), in.size(2) / 2}, in.options());
        openfish_silu_mul_npu_bf16(bf16_ptr(in), bf16_ptr(out), in.size(0) * in.size(1), in.size(2) / 2);
        return from_host_bf16(out, t);
    }
    const auto in = to_host_f32(t);
    auto M = in.size(0) * in.size(1);
    auto K = in.size(2) / 2;
    auto out = torch::empty({in.size(0), in.size(1), K}, in.options());
    openfish_silu_mul_npu(in.data_ptr<float>(), out.data_ptr<float>(), M, K);
    return is_host_f32(t) ? out : out.to(t.device(), t.scalar_type());
}

// fc1 + silu_mul fused on the NPU (npu/experimental/gemm_bfp16w_silu): when fc1's GEMM kernel has the silu_mul epilogue
// (its manifest's out_n is N / 2; chosen like any per-op kernel, OPENFISH_NPU_GEMM_ARTIFACTS_FC1=<folder>), one GEMM
// writes silu(gate) * y and the silu_mul op is skipped. Zero-copy path, bf16 output only.
static bool npu_fc1_silu_fused(const torch::Tensor &x, const torch::Tensor &w) {
    if (x.device().is_cpu() || !openfish_npu_op_enabled("fc1") || !openfish_npu_zerocopy_enabled("fc1") ||
        npu_gemm_out_f32("fc1")) {
        return false;
    }
    static const bool fused = openfish_npu_gemm_out_n("fc1", w.size(1), w.size(0)) * 2 == (uint64_t)w.size(0);
    return fused;
}

// wqkv + rope fused on the NPU (kernel epilogue rope_a, from npu/experimental/gemm_bfp16w_ropea): when wqkv's GEMM
// kernel has it (chosen like any per-op kernel, OPENFISH_NPU_GEMM_ARTIFACTS_WQKV=<folder>) and its table length is T,
// wqkv's output comes back with q and k rotated and rotary_emb is skipped. Zero-copy path, bf16 output, no bias.
static bool npu_wqkv_rope_fused(const torch::Tensor &x, const torch::Tensor &w, const torch::Tensor &bias, int64_t T) {
    if (x.device().is_cpu() || bias.defined() || !openfish_npu_op_enabled("wqkv") || !openfish_npu_zerocopy_enabled("wqkv") ||
        npu_gemm_out_f32("wqkv")) {
        return false;
    }
    static const uint64_t rows = openfish_npu_gemm_rope_rows("wqkv", w.size(1), w.size(0));
    return rows != 0 && rows == (uint64_t)T;
}

// I part 2: "addrmspack" in OPENFISH_NPU_OPS, chained zero-copy addrmsnorm (see npu_fc1_rg)
static bool npu_norm_pack_ok() {
    static const bool ok = openfish_npu_op_enabled("addrmspack") && npu_chain_enabled() &&
                           openfish_npu_zerocopy_enabled("addrmsnorm") && openfish_npu_op_enabled("addrmsnorm");
    return ok;
}

// I part 2: the next layer's wqkv reads packed A rows written by this layer's norm2 (op wqkv_rg, rope_a + a_rg kernel)
static bool npu_wqkv_rg(const torch::Tensor &x, const torch::Tensor &w, const torch::Tensor &bias, int64_t T) {
    if (!npu_norm_pack_ok() || x.device().is_cpu() || bias.defined() || !openfish_npu_op_enabled("wqkv_rg") ||
        !openfish_npu_zerocopy_enabled("wqkv_rg")) {
        return false;
    }
    static const bool ok = (openfish_npu_gemm_packed("wqkv_rg", w.size(1), w.size(0)) & 2) &&
                           openfish_npu_gemm_a_rg("wqkv_rg", w.size(1), w.size(0)) != 0;
    static const uint64_t rows = openfish_npu_gemm_rope_rows("wqkv_rg", w.size(1), w.size(0));
    return ok && rows == (uint64_t)T;
}

// fc1's weight [2H, K] = [y rows | gate rows] with its rows interleaved per 32 ([y 32g.. | gate 32g..], g = 0..H/32-1):
// each 64-column output tile of the fused kernel then holds 32 y columns and the matching 32 gate columns
// (experimental/gemm_bfp16w_silu/check.py perm_rows). Host fp32, cached per weight tensor.
static const float *fc1_swiglu_weight(const torch::Tensor &w) {
    static std::mutex mutex;
    static std::unordered_map<const void *, torch::Tensor> cache;
    std::lock_guard<std::mutex> guard(mutex);
    auto it = cache.find(w.data_ptr());
    if (it == cache.end()) {
        const int64_t h = w.size(0) / 2, group = 32;
        const auto g = torch::arange(h / group, torch::kLong).unsqueeze(1) * group + torch::arange(group, torch::kLong);
        const auto idx = torch::stack({g, g + h}, 1).reshape({-1});
        it = cache.emplace(w.data_ptr(), w.to(torch::kCPU, torch::kFloat32).index_select(0, idx).contiguous()).first;
    }
    return it->second.data_ptr<float>();
}

static torch::Tensor fc1_silu_npu(const torch::Tensor &x, const torch::Tensor &w, torch::Dtype out_dtype) {
    TRACE_SCOPE(op_trace_name("fc1"));
    const auto in = x.to(torch::kBFloat16).contiguous();
    auto sizes = in.sizes().vec();
    const int64_t K = sizes.back(), N = w.size(0);
    sizes.back() = N / 2;
    auto out = torch::empty(sizes, in.options());
    openfish_linear_npu_dev_bf16("fc1", bf16_ptr(in), bf16_ptr(out), fc1_swiglu_weight(w), in.numel() / K, K, N);
    return out.to(out_dtype);
}

// fc1 (+ silu_mul) -> fc2 with packed bfp16 activations between them (openfish I part 1, default since R59): fc1's
// kernel writes fc2's A tiles (bfp16, 9 bytes per 8 values) and fc2's reads them, instead of a bf16 tensor. Zero-copy
// only, fc2 without bias. fc2 gets the values its own kernel would have converted to, so the output is the same.
static bool npu_ff_packed(const torch::Tensor &x, const torch::Tensor &w1, const torch::Tensor &w2, const torch::Tensor &b2) {
    if (x.device().is_cpu() || b2.defined() || !openfish_npu_op_enabled("fc2") || npu_gemm_out_f32("fc2") ||
        !openfish_npu_zerocopy_enabled("fc1") || !openfish_npu_zerocopy_enabled("fc2")) {
        return false;
    }
    static const int p1 = openfish_npu_gemm_packed("fc1", w1.size(1), w1.size(0));
    static const int p2 = openfish_npu_gemm_packed("fc2", w2.size(1), w2.size(0));
    return (p1 & 1) && (p2 & 2) && w2.size(1) * 2 == w1.size(0);
}

// I part 2 (npu/experimental/norm_pack): norm1 writes fc1's A as packed bfp16 rows (row-group order) next to its bf16
// output, and fc1 (op "fc1_rg", a kernel reading them) skips its input conversion; likewise norm2 for the next
// layer's wqkv ("wqkv_rg", rope table kept in its persistent A buffer). Chained zero-copy only; "addrmspack" in
// OPENFISH_NPU_OPS plus the consumer op. The kernels read the values they would have converted: same output.
static bool npu_fc1_rg(const torch::Tensor &x, const torch::Tensor &w1, const torch::Tensor &w2, const torch::Tensor &b2) {
    if (!npu_norm_pack_ok() || !openfish_npu_op_enabled("fc1_rg") || !npu_fc1_silu_fused(x, w1) ||
        !npu_ff_packed(x, w1, w2, b2)) {
        return false;
    }
    static const bool ok = openfish_npu_gemm_packed("fc1_rg", w1.size(1), w1.size(0)) == 3 &&
                           openfish_npu_gemm_a_rg("fc1_rg", w1.size(1), w1.size(0)) != 0;
    return ok;
}

static torch::Tensor ff_packed_npu(const torch::Tensor &x, const torch::Tensor &w1, const torch::Tensor &w2,
                                   torch::Dtype out_dtype, const torch::Tensor &a_rg = torch::Tensor()) {
    // chained (npu_chain_enabled): fc1's input cast, the packed activations and (for an NPU consumer) fc2's output in
    // NPU-visible memory, read / written in place. a_rg (I part 2): fc1's A already packed by norm1 (op fc1_rg), no cast
    const bool chain = npu_chain_enabled();
    const auto in = a_rg.defined() ? x : chain ? npu_shared_cast(x.contiguous(), torch::kBFloat16)
                                               : x.to(torch::kBFloat16).contiguous();
    auto sizes = in.sizes().vec();
    const int64_t K = sizes.back(), N1 = w1.size(0), K2 = w2.size(1), N2 = w2.size(0), rows = in.numel() / K;
    auto packed = chain ? npu_shared_empty({rows, K2 * 9 / 8}, torch::kUInt8, in.device())
                        : torch::empty({rows, K2 * 9 / 8}, in.options().dtype(torch::kUInt8));
    {
        TRACE_SCOPE(op_trace_name("fc1"));
        if (a_rg.defined()) {
            TORCH_CHECK(a_rg.size(0) == rows, "fc1_rg: packed A rows != x rows");
            openfish_linear_npu_dev_packed("fc1_rg", a_rg.data_ptr<uint8_t>(), packed.data_ptr<uint8_t>(),
                                           fc1_swiglu_weight(w1), rows, K, N1);
        } else {
            openfish_linear_npu_dev_packed("fc1", bf16_ptr(in), packed.data_ptr<uint8_t>(), fc1_swiglu_weight(w1), rows, K, N1);
        }
    }
    sizes.back() = N2;
    auto out = chain && out_dtype == torch::kBFloat16 ? npu_shared_empty(sizes, torch::kBFloat16, in.device())
                                                      : torch::empty(sizes, in.options().dtype(torch::kBFloat16));
    {
        TRACE_SCOPE(op_trace_name("fc2"));
        openfish_linear_npu_dev_packed("fc2", packed.data_ptr<uint8_t>(), bf16_ptr(out), host_weight_f32(w2), rows, K2, N2);
    }
    return out.to(out_dtype);
}
#endif

torch::Tensor GatedMLPImpl::forward(const torch::Tensor &x) {
    torch::Tensor t;
    bool fused = false;  // fc1 + silu_mul in one NPU GEMM (npu_fc1_silu_fused)
#ifdef HAVE_NPU
    fused = npu_fc1_silu_fused(x, fc1->weight);
    if (fused && npu_ff_packed(x, fc1->weight, fc2->weight, fc2->bias)) {
        torch::Tensor a_rg;
        std::swap(a_rg, pending_a);
        return ff_packed_npu(x, fc1->weight, fc2->weight,
                             npu_keep_bf16(x, "fc2", "rmsnorm") ? torch::kBFloat16 : fc2->weight.scalar_type(), a_rg);
    }
    pending_a = torch::Tensor();
    if (fused) {
        t = fc1_silu_npu(x, fc1->weight, npu_keep_bf16(x, "fc1", "fc2") ? torch::kBFloat16 : fc1->weight.scalar_type());
    } else {
        // fc1 -> silu_mul -> fc2 (-> norm2) stay bf16 between NPU ops (npu_keep_bf16)
        t = linear_maybe_npu("fc1", x, fc1->weight, fc1->bias, npu_keep_bf16(x, "fc1", "silu_mul"));
    }
#else
    t = at::linear(x, fc1->weight, fc1->bias);
#endif
#ifdef OPENFISH_DUMP
    dump_tensor("ff_in", x);
    dump_tensor("ff_fc1_weight", fc1->weight, false);
    dump_tensor("ff_fc2_weight", fc2->weight, false);
    dump_tensor("ff_fc1_out", t);
#endif
    TRACE_PUSH("op:silu_mul");
    if (!fused) {
#ifdef USE_GPU
#ifdef HAVE_NPU
    if (openfish_npu_op_enabled("silu_mul")) {
        t = silu_mul_npu_tensor(t, npu_keep_bf16(t, "silu_mul", "fc2") ? torch::kBFloat16 : fc1->weight.scalar_type());
    } else
#endif
    {
        auto M = t.size(0) * t.size(1);
        auto K = t.size(2) / 2;
        auto silu_o = torch::empty({t.size(0), t.size(1), K}, t.options());
        openfish_silu_mul_gpu(t.data_ptr(), silu_o.data_ptr(), M, K);
        t = silu_o;
    }
#elif defined HAVE_NPU
    if (openfish_npu_op_enabled("silu_mul")) {
        t = silu_mul_npu_tensor(t, fc1->weight.scalar_type());
    } else {
        const auto chunks = t.chunk(2, -1);
        t = functional::silu(chunks[1]).mul_(chunks[0]);
    }
#else
    const auto chunks = t.chunk(2, -1);
    const auto &y = chunks[0];
    const auto &gate = chunks[1];
    t = functional::silu(gate).mul_(y);
#endif
    }
    TRACE_POP();
#ifdef OPENFISH_DUMP
    dump_tensor("ff_silu_mul_out", t);
#endif
#ifdef HAVE_NPU
    // norm2 consumes fc2's output on the NPU only via rmsnorm (or the fused rms_qkv_rope, which needs rmsnorm for the
    // last layer anyway)
    torch::Tensor fc2_out = linear_maybe_npu("fc2", t, fc2->weight, fc2->bias, npu_keep_bf16(t, "fc2", "rmsnorm"));
#else
    torch::Tensor fc2_out = at::linear(t, fc2->weight, fc2->bias);
#endif
#ifdef OPENFISH_DUMP
    dump_tensor("ff_fc2_out", fc2_out);
#endif
    return fc2_out;
}

RotaryEmbeddingImpl::RotaryEmbeddingImpl(
    int dim_,
    float theta_,
    int max_seq_len_,
    const torch::TensorOptions &options_,
    tx_stats_t *stats
) :
    dim(dim_),
    max_seq_len(max_seq_len_),
    theta(theta_),
    options(options_)
{
    stats_ = stats;
    auto inv_freq = torch::pow(theta, torch::arange(0, dim, 2, options) / dim).reciprocal();
    torch::Tensor freqs = torch::arange(max_seq_len, options).outer(inv_freq);

    auto cos = torch::cos(freqs).to(torch::kFloat32).contiguous();
    auto sin = torch::sin(freqs).to(torch::kFloat32).contiguous();
    cos_buf = cos;
    sin_buf = sin;
};

torch::Tensor RotaryEmbeddingImpl::forward(torch::Tensor &qkv) {
    TRACE_SCOPE("op:rope");
    assert_forward_dims(qkv);
    const int batch_size = qkv.size(0);
    const int seqlen = qkv.size(1);
    const int nheads = qkv.size(3);
    const int head_dim = qkv.size(4);
    const int rotary_dim = 32;
    const int stride_batch = qkv.stride(0);
    const int stride_seq = qkv.stride(1);
    const int stride_head = qkv.stride(3);

    auto qkv_chunks = qkv.chunk(3, 2);

#ifdef HAVE_NPU
    if (openfish_npu_op_enabled("rope")) {
        // q and k rows -> [N, 2, T, H, D] contiguous; rows of (t, h) repeat every T*H rows, so one LUT of
        // T*H rows of [cos(D/2), sin(D/2)] (SUP's own tables) serves every launch.
        const torch::Tensor &lut = rope_lut_host(cos_buf, sin_buf, seqlen, nheads, head_dim);
        auto qk = qkv.narrow(2, 0, 2).permute({0, 2, 1, 3, 4});
        if (!qkv.device().is_cpu() && openfish_npu_zerocopy_enabled("rope")) {
            // zero-copy: q and k rows stay in iGPU memory
            const auto inb = qk.to(torch::kBFloat16).contiguous();
            auto outb = torch::empty_like(inb);
            openfish_rope_npu_dev_bf16(bf16_ptr(inb), lut.data_ptr<float>(), bf16_ptr(outb), inb.numel() / head_dim, head_dim);
            qk.copy_(outb);
            return qkv;
        }
        if (!is_host_f32(qkv)) {
            const auto inb = to_host_bf16(qk);
            auto outb = torch::empty_like(inb);
            openfish_rope_npu_bf16(bf16_ptr(inb), lut.data_ptr<float>(), bf16_ptr(outb), inb.numel() / head_dim, head_dim);
            qk.copy_(outb.to(qkv.device()));
            return qkv;
        }
        const auto in = to_host_f32(qk);
        auto out = torch::empty_like(in);
        openfish_rope_npu(in.data_ptr<float>(), lut.data_ptr<float>(), out.data_ptr<float>(),
                          in.numel() / head_dim, head_dim);
        qk.copy_(is_host_f32(qkv) ? out : out.to(qkv.device(), qkv.scalar_type()));
        return qkv;
    }
#endif

#ifdef USE_GPU
    if (!qkv.device().is_cpu()) {
        openfish_rotary_emb_gpu(
            qkv_chunks[0].data_ptr(),
            sin_buf.data_ptr(),
            cos_buf.data_ptr(),
            batch_size,
            seqlen,
            nheads,
            head_dim,
            rotary_dim,
            stride_batch,
            stride_seq,
            stride_head
        );
        
        openfish_rotary_emb_gpu(
            qkv_chunks[1].data_ptr(),
            sin_buf.data_ptr(),
            cos_buf.data_ptr(),
            batch_size,
            seqlen,
            nheads,
            head_dim,
            rotary_dim,
            stride_batch,
            stride_seq,
            stride_head
        );
    } else
#endif
    {
        openfish_rotary_emb_cpu(
            qkv_chunks[0].data_ptr(),
            sin_buf.data_ptr(),
            cos_buf.data_ptr(),
            batch_size,
            seqlen,
            nheads,
            head_dim,
            rotary_dim,
            stride_batch,
            stride_seq,
            stride_head,
            stats_->nthreads
        );

        openfish_rotary_emb_cpu(
            qkv_chunks[1].data_ptr(),
            sin_buf.data_ptr(),
            cos_buf.data_ptr(),
            batch_size,
            seqlen,
            nheads,
            head_dim,
            rotary_dim,
            stride_batch,
            stride_seq,
            stride_head,
            stats_->nthreads
        );
    }
    
    return qkv;
}

void RotaryEmbeddingImpl::assert_forward_dims(const torch::Tensor &qkv) const {
    // Expected shape: N, seq_len, 3, nhead, head_dim
    const int64_t seq_len = qkv.size(1);
    const int64_t three = qkv.size(2);
    const int64_t head_dim = qkv.size(4);

    bool has_error = false;
    if (seq_len > max_seq_len) {
        has_error = true;
        ERROR("RotE - maximum sequence length exceeded - len:%ld max:%ld - Your chunksize may be too large", seq_len, max_seq_len);
    }
    if (three != 3) {
        has_error = true;
        ERROR("RotE - expected constant size:3 at dim:2 found:%ld", three);
    }
    if (head_dim != dim) {
        has_error = true;
        ERROR("RotE - expected head_dim size:%ld at dim:4 found:%ld", dim, head_dim);
    }
    if (has_error) {
        exit(EXIT_FAILURE);
    }
}

MultiHeadAttentionImpl::MultiHeadAttentionImpl(
    int d_model_,
    int nhead_,
    bool qkv_bias_,
    bool out_bias_,
    const std::pair<int, int> &attn_window_,
    const torch::TensorOptions &options_,
    tx_stats_t *_model_stats
) :
    d_model(d_model_),
    nhead(nhead_),
    head_dim(d_model_ / nhead_),
    // TODO: this may benefit from fine-tuning. 8 gives good performance at chunk size 12k
    num_splits(12),
    attn_window(attn_window_),
    options(options_)
{
    wqkv = register_module("wqkv", Linear(LinearOptions(d_model, 3 * d_model).bias(qkv_bias_)));
    out_proj = register_module("out_proj", Linear(LinearOptions(d_model, d_model).bias(out_bias_)));
    const float theta = 10000.0f;
    const int64_t max_seq_len = 2048;
    rotary_emb = register_module("rotary_emb", RotaryEmbedding(head_dim, theta, max_seq_len, options, _model_stats));
    model_stats = _model_stats;
};


torch::Tensor MultiHeadAttentionImpl::get_attn_window_mask(const int64_t size) {
    const auto key = MaskKey{size, options.device()};
    if (mask_cache.find(key) == mask_cache.end()) {
        mask_cache[key] = build_attn_window_mask(size);
    }
    return mask_cache.at(key);
}

torch::Tensor MultiHeadAttentionImpl::build_attn_window_mask(const int64_t size) const {
    const auto win_upper = std::get<0>(attn_window);
    const auto win_lower = std::get<1>(attn_window);
    torch::Tensor mask = torch::ones({size, size}, options.device());
    mask.triu_(-win_upper).tril_(win_lower);
    mask = mask.to(torch::kBool);
    return mask;
};

torch::Tensor MultiHeadAttentionImpl::forward(torch::Tensor x) {
    const int64_t N = x.size(0);
    const int64_t T = x.size(1);
    const int64_t C = x.size(2);

    double a, b;
    
    a = realtime();
    TRACE_PUSH("sub:wqkv");
    torch::Tensor qkv;
    bool qkv_rotated = false;
#ifdef HAVE_NPU
    if (pending_qkv.defined()) {
        TORCH_CHECK(pending_qkv.size(0) == N && pending_qkv.size(1) == T, "pending_qkv shape mismatch");
        qkv = pending_qkv;
        pending_qkv = torch::Tensor();
        qkv_rotated = true;
    } else if (pending_a.defined()) {
        // I part 2: A packed by the previous layer's norm2 (rope table in place); q / k come back rotated
        TRACE_SCOPE(op_trace_name("wqkv"));
        TORCH_CHECK(pending_a.size(0) == N * T, "wqkv_rg: packed A rows != N * T");
        const int64_t out_dim = wqkv->weight.size(0);
        auto out = npu_gemm_out_empty({N, T, out_dim}, x.options().dtype(torch::kBFloat16), false);
        openfish_linear_npu_dev_packed("wqkv_rg", pending_a.data_ptr<uint8_t>(), bf16_ptr(out),
                                       host_weight_f32(wqkv->weight), N * T, C, out_dim);
        pending_a = torch::Tensor();
        qkv = out.to(wqkv->weight.scalar_type()).view({N, T, 3, nhead, head_dim});
        qkv_rotated = true;
    } else {
        if (npu_wqkv_rope_fused(x, wqkv->weight, wqkv->bias, T)) {
            // the kernel takes SUP's own table as [T, head_dim] rows of [cos(D/2) | sin(D/2)]
            const torch::Tensor &lut = rope_lut_host(rotary_emb->cos_buf, rotary_emb->sin_buf, T, 1, head_dim);
            openfish_npu_gemm_set_rope_table("wqkv", lut.data_ptr<float>(), T, head_dim);
            qkv_rotated = true;
        }
        qkv = linear_maybe_npu("wqkv", x, wqkv->weight, wqkv->bias).view({N, T, 3, nhead, head_dim});
    }
#else
    qkv = at::linear(x, wqkv->weight, wqkv->bias).view({N, T, 3, nhead, head_dim});
#endif
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    TRACE_POP();
    b = realtime();
    model_stats->time_mm += b-a;
#ifdef OPENFISH_DUMP
    dump_tensor("attn_in", x);
    dump_tensor("attn_wqkv_weight", wqkv->weight, false);
    dump_tensor("attn_wqkv_bias", wqkv->bias, false);
    dump_tensor("attn_qkv_linear_out", qkv);
    dump_tensor("attn_rotary_sin", rotary_emb->sin_buf, false);
    dump_tensor("attn_rotary_cos", rotary_emb->cos_buf, false);
#endif

    a = realtime();
    TRACE_PUSH("sub:rotary_emb");
    if (!qkv_rotated) {
        qkv = rotary_emb(qkv);
    }
#ifdef OPENFISH_DUMP
    dump_tensor("attn_qkv_rotary_out", qkv);
#endif
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    TRACE_POP();
    b = realtime();
    model_stats->time_rotary_emb += b-a;

    a = realtime();
    TRACE_PUSH("sub:sdp_attn");
    const auto win_upper = std::get<0>(attn_window);
    const auto win_lower = std::get<1>(attn_window);

    torch::Tensor attn_output_ntc;
#if defined USE_GPU && ((TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 4) || TORCH_VERSION_MAJOR >= 3)
    if (model_stats->use_flash) {
        float softmax_scale = 1.0 / std::sqrt(head_dim);

        auto qkv_chunks = qkv.chunk(3, 2);
        auto q = qkv_chunks[0].squeeze(2);
        auto k = qkv_chunks[1].squeeze(2);
        auto v = qkv_chunks[2].squeeze(2);
        
        auto flash_res = at::_flash_attention_forward(
            q, k, v,
            std::nullopt, std::nullopt, // cum_seq_qk
            qkv.size(1), qkv.size(1), // size_qk
            0.0, // dropout
            false, // casual
            false, // return debug mask
            softmax_scale,
            win_lower,
            win_upper,
            std::nullopt, // seqused k
            std::nullopt // alibi slopes
        );
        attn_output_ntc = std::get<0>(flash_res).reshape({N, T, C});
    } else
#endif
    {
        qkv = qkv.permute({2, 0, 3, 1, 4}); // N T 3 H D -> 3 N H T D
        attn_output_ntc = torch::empty({N, T, C}, x.options());
        auto attn_window_mask = get_attn_window_mask(T);
        auto attn_output = attn_output_ntc.view({N, T, nhead, head_dim}).transpose(1, 2);
        // // The MPS backend refuses to work on a span of the mask that doesn't have an
        // // alignment of 4 elements, so pad the amount we process each loop to that.
        const auto elems_per_split = pad_to(div_round_up(T, int64_t{num_splits}), int64_t{4});
        for (int i = 0; i < num_splits; ++i) {
            const auto qb = i * elems_per_split;
            if (qb >= T) {
                break;
            }
            const auto qe = std::min(T, qb + elems_per_split);
            const auto kvb = std::max<int64_t>(0, qb - win_lower);
            const auto kve = std::min<int64_t>(T, qe + win_upper);
            const auto q = qkv[0].slice(-2, qb, qe);
            const auto k = qkv[1].slice(-2, kvb, kve);
            const auto v = qkv[2].slice(-2, kvb, kve);
            const auto mask = attn_window_mask.index({Slice(qb, qe), Slice(kvb, kve)});
            c10::optional<torch::Tensor> opt_mask;
            // Not using the mask gets us significantly better performance, at the cost of some
            // accuracy. Accuracy loss is minimised by larger num_splits.
            opt_mask = mask;
            attn_output.slice(-2, qb, qe) = torch::scaled_dot_product_attention(q, k, v, opt_mask);
        }
    }

    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    TRACE_POP();
    b = realtime();
    model_stats->time_sdp_attn += b-a;
#ifdef OPENFISH_DUMP
    dump_tensor("attn_window_mask", get_attn_window_mask(T), false);
    dump_tensor("attn_sdpa_out", attn_output_ntc);
    dump_tensor("attn_out_proj_weight", out_proj->weight, false);
    dump_tensor("attn_out_proj_bias", out_proj->bias, false);
#endif

    a = realtime();
    TRACE_PUSH("sub:out_proj");
#ifdef HAVE_NPU
    // out_proj -> norm1 stay bf16 between NPU ops (npu_keep_bf16); norm1's output returns to the model's dtype
    x = linear_maybe_npu("out_proj", attn_output_ntc, out_proj->weight, out_proj->bias,
                         npu_keep_bf16(attn_output_ntc, "out_proj", "rmsnorm"));
#else
    x = at::linear(attn_output_ntc, out_proj->weight, out_proj->bias);
#endif
#ifdef OPENFISH_DUMP
    dump_tensor("attn_out_proj_out", x);
#endif
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    TRACE_POP();
    b = realtime();
    model_stats->time_out_proj += b-a;

    return x;
};

TxEncoderImpl::TxEncoderImpl(const TxEncoderParams &params_, const torch::TensorOptions &options, tx_stats_t *_model_stats) : params(params_) {
    self_attn = register_module("self_attn", MultiHeadAttention(params.d_model, params.nhead, false, true, params.attn_window, options, _model_stats));
    ff = register_module("ff", GatedMLP(params.d_model, params.dim_feedforward));
    norm1 = register_module("norm1", RMSNorm(params.d_model));
    norm2 = register_module("norm2", RMSNorm(params.d_model));
    model_stats = _model_stats;

    const torch::Tensor deepnorm_alpha = torch::tensor(params.deepnorm_alpha);
    register_buffer("deepnorm_alpha", deepnorm_alpha);
};

torch::Tensor TxEncoderImpl::forward(torch::Tensor x) {
    torch::Tensor attn, f;
    const auto deepnorm_alpha = named_buffers()["deepnorm_alpha"];
    double a, b;

    auto run_norm = [&](RMSNorm &norm, const torch::Tensor &in, at::Tensor &weight, uint8_t *packed = nullptr) {
        TRACE_SCOPE("op:rmsnorm");
#ifdef HAVE_NPU
        if (openfish_npu_op_enabled("addrmsnorm") && !in.device().is_cpu() && openfish_npu_zerocopy_enabled("addrmsnorm")) {
            // deepnorm residual + RMSNorm in one NPU kernel (zero-copy): the same bf16 inputs as the residual (axpy)
            // + rmsnorm path below, so the same output
            const float alpha = deepnorm_alpha.flatten()[0].item<float>();
            if (npu_chain_enabled()) {
                // chained: x and in cast / copied straight into the kernel's [x | in] rows in NPU-visible memory, the
                // output written in place (same values as the branch below)
                const int64_t N = in.size(-1);
                auto xy_sizes = in.sizes().vec();
                xy_sizes.back() = 2 * N;
                auto xy = npu_shared_empty(xy_sizes, torch::kBFloat16, in.device());
                xy.narrow(-1, 0, N).copy_(x);   // residual stream, as x.to(bf16)
                xy.narrow(-1, N, N).copy_(in);  // sublayer output, as in.to(bf16)
                auto ob = npu_shared_empty(in.sizes(), torch::kBFloat16, in.device());
                if (packed) {  // I part 2: also the rows as the next GEMM's packed A (row-group order)
                    openfish_addrmsnorm_npu_dev_xy_pack(alpha, bf16_ptr(xy), host_weight_f32(weight), bf16_ptr(ob), packed,
                                                        in.numel() / N, N);
                } else {
                    openfish_addrmsnorm_npu_dev_xy(alpha, bf16_ptr(xy), host_weight_f32(weight), bf16_ptr(ob),
                                                   in.numel() / N, N);
                }
                x = ob.to(x.scalar_type());
                return;
            }
            const auto xb = x.to(torch::kBFloat16).contiguous();   // residual stream
            const auto ib = in.to(torch::kBFloat16).contiguous();  // sublayer output
            auto ob = torch::empty_like(ib);
            openfish_addrmsnorm_npu_dev_bf16(alpha, bf16_ptr(xb), bf16_ptr(ib), host_weight_f32(weight), bf16_ptr(ob),
                                             ib.numel() / ib.size(-1), ib.size(-1));
            x = ob.to(x.scalar_type());
            return;
        }
        if (openfish_npu_op_enabled("rmsnorm")) {
            // deepnorm: RMSNorm(in + x * alpha) * weight; residual folded here, norm on the NPU
            const float alpha = deepnorm_alpha.flatten()[0].item<float>();
            if (!is_host_f32(in)) {
                // residual folded on the GPU in fp32 (or on the NPU, op "residual"), then bf16 to the NPU
                const bool zc = !in.device().is_cpu() && openfish_npu_zerocopy_enabled("rmsnorm");
                const auto kb = deepnorm_residual_bf16(in, x, alpha, zc);
                auto ob = torch::empty_like(kb);
                if (zc) {
                    // zero-copy: kb and ob are iGPU memory
                    openfish_rmsnorm_npu_dev_bf16(bf16_ptr(kb), host_weight_f32(weight), bf16_ptr(ob),
                                                  kb.numel() / kb.size(-1), kb.size(-1));
                    x = ob.to(x.scalar_type());  // the model's dtype: x is the residual, in may be bf16 (npu_keep_bf16)
                    return;
                }
                openfish_rmsnorm_npu_bf16(bf16_ptr(kb), host_weight_f32(weight), bf16_ptr(ob), kb.numel() / kb.size(-1),
                                          kb.size(-1));
                x = from_host_bf16(ob, x);
                return;
            }
            const auto k = to_host_f32(in) + to_host_f32(x) * alpha;
            auto out = torch::empty_like(k);
            openfish_rmsnorm_npu(k.data_ptr<float>(), host_weight_f32(weight), out.data_ptr<float>(),
                                 k.numel() / k.size(-1), k.size(-1));
            x = is_host_f32(in) ? out : out.to(in.device(), in.scalar_type());
            return;
        }
#ifdef USE_GPU
        if (openfish_npu_op_enabled("residual") && !is_host_f32(in)) {
            // residual alone on the NPU (axpy); the norm stays on the GPU with a zero residual
            const float alpha = deepnorm_alpha.flatten()[0].item<float>();
            const auto k = deepnorm_residual_bf16(in, x, alpha, true).to(in.scalar_type()).contiguous();
            const auto zero = torch::zeros_like(k);
            auto output = torch::empty_like(k);
            openfish_rmsnorm_gpu(k.data_ptr(), zero.data_ptr(), weight.contiguous().data_ptr(), output.data_ptr(),
                                 k.size(0) * k.size(1), k.size(2), alpha, 1e-5f);
            x = output;
            return;
        }
#endif
#endif
#if defined USE_GPU
        auto MN = in.size(0) * in.size(1);
        auto output = torch::empty({in.size(0), in.size(1), in.size(2)}, in.options());
        auto K = in.size(2);
        auto eps = 1e-5f;
        
        openfish_rmsnorm_gpu(
            in.contiguous().data_ptr(),
            x.contiguous().data_ptr(),
            weight.contiguous().data_ptr(),
            output.contiguous().data_ptr(),
            MN,
            K,
            deepnorm_alpha.flatten()[0].item<float>(),
            eps
        );
        x = output;
#else
        auto k = in + (x * deepnorm_alpha);
        x = norm(k);
#endif
    };

#ifdef OPENFISH_DUMP
    dump_layer = dump_encoder_calls < dump_env_int("OPENFISH_DUMP_LAYERS", 1) ? (int)dump_encoder_calls : -1;
    ++dump_encoder_calls;
    dump_tensor("enc_in", x);
    dump_tensor("norm_deepnorm_alpha", deepnorm_alpha, false);
    dump_tensor("norm1_weight", norm1->weight, false);
    dump_tensor("norm2_weight", norm2->weight, false);
#endif

    a = realtime();
    TRACE_PUSH("stage:self_attn");
    attn = self_attn(x);
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    TRACE_POP();
    b = realtime();
    model_stats->time_self_attn += b-a;

#ifdef OPENFISH_DUMP
    dump_tensor("norm1_in", attn);
    dump_tensor("norm1_residual", x);
#endif
    a = realtime();
    TRACE_PUSH("stage:norm1");
#ifdef HAVE_NPU
    if (npu_fc1_rg(attn, ff->fc1->weight, ff->fc2->weight, ff->fc2->bias)) {
        const int64_t K = ff->fc1->weight.size(1), rows = attn.numel() / K;
        const int64_t rb = (int64_t)openfish_npu_gemm_a_rg("fc1_rg", K, ff->fc1->weight.size(0)) * 9;
        auto pk = npu_shared_empty({rows, rb}, torch::kUInt8, attn.device());
        run_norm(norm1, attn, norm1->weight, pk.data_ptr<uint8_t>());
        ff->pending_a = pk;
    } else
#endif
    run_norm(norm1, attn, norm1->weight);
#ifdef OPENFISH_DUMP
    dump_tensor("norm1_out", x);
#endif
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    TRACE_POP();
    b = realtime();
    model_stats->time_norm1 += b-a;

    a = realtime();
    TRACE_PUSH("stage:ff");
    f = ff(x);
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    TRACE_POP();
    b = realtime();
    model_stats->time_ff += b-a;

#ifdef OPENFISH_DUMP
    dump_tensor("norm2_in", f);
    dump_tensor("norm2_residual", x);
#endif
    a = realtime();
    TRACE_PUSH("stage:norm2");
#ifdef HAVE_NPU
    if (next_layer && openfish_npu_op_enabled("rms_qkv_rope") && !is_host_f32(f)) {
        // norm2 of this layer + wqkv and RoPE of the next layer in one NPU call (mlir-air rms_gemms_rope_multi);
        // the next layer's attention picks up pending_qkv instead of running its own wqkv + RoPE.
        TRACE_SCOPE("op:rms_qkv_rope");
        auto &nattn = next_layer->self_attn;
        TORCH_CHECK(!nattn->wqkv->bias.defined(), "rms_qkv_rope: wqkv bias not supported");
        const float alpha = deepnorm_alpha.flatten()[0].item<float>();
        const bool zc = !f.device().is_cpu() && openfish_npu_zerocopy_enabled("rms_qkv_rope");
        const auto kb = deepnorm_residual_bf16(f, x, alpha, zc);
        const int64_t N = kb.size(0), T = kb.size(1), C = kb.size(2);
        const int64_t H = nattn->nhead, D = nattn->head_dim;
        const auto &lut = rope_lut_host(nattn->rotary_emb->cos_buf, nattn->rotary_emb->sin_buf, T, H, D);
        auto normed = torch::empty_like(kb);
        if (zc) {
            // zero-copy: kb, normed and qkv are iGPU memory
            auto q = torch::empty_like(kb), k = torch::empty_like(kb), v = torch::empty_like(kb);
            openfish_rms_qkv_rope_npu_dev_bf16(bf16_ptr(kb), host_weight_f32(norm2->weight),
                                               host_weight_f32(nattn->wqkv->weight), lut.data_ptr<float>(), bf16_ptr(normed),
                                               bf16_ptr(q), bf16_ptr(k), bf16_ptr(v), N * T, T);
            const auto model_dtype = x.scalar_type();  // the residual's; f may be bf16 (npu_keep_bf16)
            x = normed.to(model_dtype);
            nattn->pending_qkv = torch::cat({q, k, v}, -1).to(model_dtype).view({N, T, 3, H, D});
        } else {
            auto qkv = torch::empty({N, T, 3 * C}, kb.options());
            openfish_rms_qkv_rope_npu_bf16(bf16_ptr(kb), host_weight_f32(norm2->weight), host_weight_f32(nattn->wqkv->weight),
                                           lut.data_ptr<float>(), bf16_ptr(normed), bf16_ptr(qkv), N * T, T);
            const torch::Tensor residual = x;  // device and dtype of the model's activations
            x = from_host_bf16(normed, residual);
            nattn->pending_qkv = from_host_bf16(qkv, residual).view({N, T, 3, H, D});
        }
    } else if (next_layer && npu_wqkv_rg(f, next_layer->self_attn->wqkv->weight, next_layer->self_attn->wqkv->bias, f.size(1))) {
        auto &nattn = next_layer->self_attn;
        const int64_t N = f.size(0), T = f.size(1), C = f.size(2), out_dim = nattn->wqkv->weight.size(0);
        const torch::Tensor &lut = rope_lut_host(nattn->rotary_emb->cos_buf, nattn->rotary_emb->sin_buf, T, 1, nattn->head_dim);
        openfish_npu_gemm_set_rope_table("wqkv_rg", lut.data_ptr<float>(), T, nattn->head_dim);
        const int64_t rb = (int64_t)openfish_npu_gemm_a_rg("wqkv_rg", C, out_dim) * 9;
        auto pk = torch::from_blob(openfish_npu_gemm_rg_buffer("wqkv_rg", N * T, C, out_dim), {N * T, rb},
                                   torch::TensorOptions().dtype(torch::kUInt8).device(f.device()));
        run_norm(norm2, f, norm2->weight, pk.data_ptr<uint8_t>());
        nattn->pending_a = pk;
    } else
#endif
    run_norm(norm2, f, norm2->weight);
#ifdef OPENFISH_DUMP
    dump_tensor("norm2_out", x);
#endif
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    TRACE_POP();
    b = realtime();
    model_stats->time_norm2 += b-a;

#ifdef OPENFISH_DUMP
    if (dump_layer >= 0) {
        dump_tensor("enc_out", x);
        if (dump_layer + 1 == dump_env_int("OPENFISH_DUMP_LAYERS", 1) && std::getenv("OPENFISH_DUMP_EXIT") &&
            !std::getenv("OPENFISH_DUMP_TAIL")) {
            std::fprintf(stderr, "[OPENFISH_DUMP] dumped %d layer(s) to %s; exiting\n", dump_layer + 1, std::getenv("OPENFISH_DUMP_DIR"));
            std::fflush(nullptr);
            std::_Exit(0);
        }
    }
    dump_layer = -1;
#endif
    return x;
}

TxEncoderStackImpl::TxEncoderStackImpl(const TxEncoderParams &params, const torch::TensorOptions &options, tx_stats_t *model_stats) {
    stack = Sequential();
#ifdef HAVE_NPU
    TxEncoderImpl *prev = nullptr;
#endif
    for (int i = 0; i < params.depth; ++i) {
        TxEncoder encoder(params, options, model_stats);
        stack->push_back(register_module("transformer_encoder" + std::to_string(i), encoder));
#ifdef HAVE_NPU
        if (prev) {
            prev->next_layer = encoder.get();
        }
        prev = encoder.get();
#endif
    }
};

torch::Tensor TxEncoderStackImpl::forward(const torch::Tensor &x) {
#ifdef OPENFISH_TRACE
    // same as stack->forward(x), one "layer:<i>" profiler range per encoder layer
    torch::Tensor h = x;
    for (size_t i = 0; i < stack->size(); ++i) {
        TRACE_SCOPE(layer_trace_name(i));
        h = stack->ptr<TxEncoderImpl>(i)->forward(h);
    }
    return h;
#else
    return stack->forward(x);
#endif
}

LinearUpsampleImpl::LinearUpsampleImpl(const EncoderUpsampleParams &params) : scale_factor(params.scale_factor) {
    linear = register_module("linear", Linear(LinearOptions(params.d_model, scale_factor * params.d_model).bias(true)));
};

torch::Tensor LinearUpsampleImpl::forward(const torch::Tensor &x) {
    const int64_t N = x.size(0);
    const int64_t T = x.size(1);
    const int64_t C = x.size(2);
#ifdef HAVE_NPU
    // upsample -> crf stay bf16 between NPU ops (npu_keep_bf16); crf's output returns to the model's dtype
    torch::Tensor out = linear_maybe_npu("upsample", x, linear->weight, linear->bias, npu_keep_bf16(x, "upsample", "crf"))
                            .reshape({N, scale_factor * T, C});
#else
    torch::Tensor out = linear(x).reshape({N, scale_factor * T, C});
#endif
    return out;
};

LinearScaledCRFImpl::LinearScaledCRFImpl(const CRFEncoderParams &params) {
    m_params = params;
    linear = register_module("linear", Linear(LinearOptions(m_params.insize, m_params.outsize()).bias(false)));
};

torch::Tensor LinearScaledCRFImpl::forward(const torch::Tensor &x) {
    if (!scale_applied) {
        linear->weight *= m_params.scale;
        scale_applied = true;
    }
#ifdef HAVE_NPU
    return linear_maybe_npu("crf", x, linear->weight, linear->bias);
#else
    return linear(x);
#endif
}

TxModelImpl::TxModelImpl(const CRFModelConfig &config, const torch::TensorOptions &options, tx_stats_t *_model_stats) : m_options(options) {
    convs = register_module("convs", ::ConvStack(config.convs));
    tx_encoder = register_module("transformer_encoder", TxEncoderStack(config.tx->tx, m_options, _model_stats));
    tx_decoder = register_module("transformer_decoder", LinearUpsample(config.tx->upsample));
    crf = register_module("crf", LinearScaledCRF(config.tx->crf));
    model_stats = _model_stats;

}

torch::Tensor TxModelImpl::forward(const torch::Tensor &x) {
    torch::Tensor h;
    double a, b;

    a = realtime();
    TRACE_PUSH("part:conv_stack");
    h = convs->forward(x);
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    TRACE_POP();
    b = realtime();
    model_stats->time_conv_stack += b-a;

    a = realtime();
    TRACE_PUSH("part:tx_encoder");
    h = tx_encoder(h);
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    TRACE_POP();
    b = realtime();
    model_stats->time_tx_encoder += b-a;

#ifdef OPENFISH_DUMP
    const bool dump_tail = dump_tail_pending && std::getenv("OPENFISH_DUMP_TAIL");
    if (dump_tail) {
        dump_layer = 99;
        dump_tensor("tail_up_in", h);
        dump_tensor("tail_up_weight", tx_decoder->linear->weight, false);
        dump_tensor("tail_up_bias", tx_decoder->linear->bias, false);
    }
#endif

    a = realtime();
    TRACE_PUSH("part:tx_decoder");
    h = tx_decoder(h);
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    TRACE_POP();
    b = realtime();
    model_stats->time_tx_decoder += b-a;

#ifdef OPENFISH_DUMP
    if (dump_tail) {
        dump_tensor("tail_up_out", h);
    }
#endif

    a = realtime();
    TRACE_PUSH("part:crf");
    h = crf(h);
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    TRACE_POP();
    b = realtime();
    model_stats->time_crf += b-a;

#ifdef OPENFISH_DUMP
    if (dump_tail) {
        dump_tensor("tail_crf_weight", crf->linear->weight, false);  // already multiplied by the CRF scale
        dump_tensor("tail_crf_out", h);
        dump_layer = -1;
        dump_tail_pending = false;
        if (std::getenv("OPENFISH_DUMP_EXIT")) {
            std::fprintf(stderr, "[OPENFISH_DUMP] dumped encoder layers + tail to %s; exiting\n", std::getenv("OPENFISH_DUMP_DIR"));
            std::fflush(nullptr);
            std::_Exit(0);
        }
    }
#endif

    // Returns: NTC
    return h;
}

std::vector<torch::Tensor> load_tx_model_weights(const std::string &dir) {
    auto tensors = std::vector<std::string>{
            // convs 0-4
            "conv.0.conv.weight.tensor",
            "conv.0.conv.bias.tensor",
            "conv.1.conv.weight.tensor",
            "conv.1.conv.bias.tensor",
            "conv.2.conv.weight.tensor",
            "conv.2.conv.bias.tensor",
            "conv.3.conv.weight.tensor",
            "conv.3.conv.bias.tensor",
            "conv.4.conv.weight.tensor",
            "conv.4.conv.bias.tensor",

            // tx encoder layer 0
            "transformer_encoder.0.self_attn.Wqkv.weight.tensor",
            "transformer_encoder.0.self_attn.out_proj.weight.tensor",
            "transformer_encoder.0.self_attn.out_proj.bias.tensor",
            "transformer_encoder.0.ff.fc1.weight.tensor",
            "transformer_encoder.0.ff.fc2.weight.tensor",
            "transformer_encoder.0.norm1.weight.tensor",
            "transformer_encoder.0.norm2.weight.tensor",

            // tx encoder layer 1
            "transformer_encoder.1.self_attn.Wqkv.weight.tensor",
            "transformer_encoder.1.self_attn.out_proj.weight.tensor",
            "transformer_encoder.1.self_attn.out_proj.bias.tensor",
            "transformer_encoder.1.ff.fc1.weight.tensor",
            "transformer_encoder.1.ff.fc2.weight.tensor",
            "transformer_encoder.1.norm1.weight.tensor",
            "transformer_encoder.1.norm2.weight.tensor",

            // tx encoder layer 2
            "transformer_encoder.2.self_attn.Wqkv.weight.tensor",
            "transformer_encoder.2.self_attn.out_proj.weight.tensor",
            "transformer_encoder.2.self_attn.out_proj.bias.tensor",
            "transformer_encoder.2.ff.fc1.weight.tensor",
            "transformer_encoder.2.ff.fc2.weight.tensor",
            "transformer_encoder.2.norm1.weight.tensor",
            "transformer_encoder.2.norm2.weight.tensor",

            // tx encoder layer 3
            "transformer_encoder.3.self_attn.Wqkv.weight.tensor",
            "transformer_encoder.3.self_attn.out_proj.weight.tensor",
            "transformer_encoder.3.self_attn.out_proj.bias.tensor",
            "transformer_encoder.3.ff.fc1.weight.tensor",
            "transformer_encoder.3.ff.fc2.weight.tensor",
            "transformer_encoder.3.norm1.weight.tensor",
            "transformer_encoder.3.norm2.weight.tensor",

            // tx encoder layer 4
            "transformer_encoder.4.self_attn.Wqkv.weight.tensor",
            "transformer_encoder.4.self_attn.out_proj.weight.tensor",
            "transformer_encoder.4.self_attn.out_proj.bias.tensor",
            "transformer_encoder.4.ff.fc1.weight.tensor",
            "transformer_encoder.4.ff.fc2.weight.tensor",
            "transformer_encoder.4.norm1.weight.tensor",
            "transformer_encoder.4.norm2.weight.tensor",

            // tx encoder layer 5
            "transformer_encoder.5.self_attn.Wqkv.weight.tensor",
            "transformer_encoder.5.self_attn.out_proj.weight.tensor",
            "transformer_encoder.5.self_attn.out_proj.bias.tensor",
            "transformer_encoder.5.ff.fc1.weight.tensor",
            "transformer_encoder.5.ff.fc2.weight.tensor",
            "transformer_encoder.5.norm1.weight.tensor",
            "transformer_encoder.5.norm2.weight.tensor",

            // tx encoder layer 6
            "transformer_encoder.6.self_attn.Wqkv.weight.tensor",
            "transformer_encoder.6.self_attn.out_proj.weight.tensor",
            "transformer_encoder.6.self_attn.out_proj.bias.tensor",
            "transformer_encoder.6.ff.fc1.weight.tensor",
            "transformer_encoder.6.ff.fc2.weight.tensor",
            "transformer_encoder.6.norm1.weight.tensor",
            "transformer_encoder.6.norm2.weight.tensor",

            // tx encoder layer 7
            "transformer_encoder.7.self_attn.Wqkv.weight.tensor",
            "transformer_encoder.7.self_attn.out_proj.weight.tensor",
            "transformer_encoder.7.self_attn.out_proj.bias.tensor",
            "transformer_encoder.7.ff.fc1.weight.tensor",
            "transformer_encoder.7.ff.fc2.weight.tensor",
            "transformer_encoder.7.norm1.weight.tensor",
            "transformer_encoder.7.norm2.weight.tensor",

            // tx encoder layer 8
            "transformer_encoder.8.self_attn.Wqkv.weight.tensor",
            "transformer_encoder.8.self_attn.out_proj.weight.tensor",
            "transformer_encoder.8.self_attn.out_proj.bias.tensor",
            "transformer_encoder.8.ff.fc1.weight.tensor",
            "transformer_encoder.8.ff.fc2.weight.tensor",
            "transformer_encoder.8.norm1.weight.tensor",
            "transformer_encoder.8.norm2.weight.tensor",

            // tx encoder layer 9
            "transformer_encoder.9.self_attn.Wqkv.weight.tensor",
            "transformer_encoder.9.self_attn.out_proj.weight.tensor",
            "transformer_encoder.9.self_attn.out_proj.bias.tensor",
            "transformer_encoder.9.ff.fc1.weight.tensor",
            "transformer_encoder.9.ff.fc2.weight.tensor",
            "transformer_encoder.9.norm1.weight.tensor",
            "transformer_encoder.9.norm2.weight.tensor",

            // tx encoder layer 10
            "transformer_encoder.10.self_attn.Wqkv.weight.tensor",
            "transformer_encoder.10.self_attn.out_proj.weight.tensor",
            "transformer_encoder.10.self_attn.out_proj.bias.tensor",
            "transformer_encoder.10.ff.fc1.weight.tensor",
            "transformer_encoder.10.ff.fc2.weight.tensor",
            "transformer_encoder.10.norm1.weight.tensor",
            "transformer_encoder.10.norm2.weight.tensor",

            // tx encoder layer 11
            "transformer_encoder.11.self_attn.Wqkv.weight.tensor",
            "transformer_encoder.11.self_attn.out_proj.weight.tensor",
            "transformer_encoder.11.self_attn.out_proj.bias.tensor",
            "transformer_encoder.11.ff.fc1.weight.tensor",
            "transformer_encoder.11.ff.fc2.weight.tensor",
            "transformer_encoder.11.norm1.weight.tensor",
            "transformer_encoder.11.norm2.weight.tensor",

            // tx encoder layer 12
            "transformer_encoder.12.self_attn.Wqkv.weight.tensor",
            "transformer_encoder.12.self_attn.out_proj.weight.tensor",
            "transformer_encoder.12.self_attn.out_proj.bias.tensor",
            "transformer_encoder.12.ff.fc1.weight.tensor",
            "transformer_encoder.12.ff.fc2.weight.tensor",
            "transformer_encoder.12.norm1.weight.tensor",
            "transformer_encoder.12.norm2.weight.tensor",

            // tx encoder layer 13
            "transformer_encoder.13.self_attn.Wqkv.weight.tensor",
            "transformer_encoder.13.self_attn.out_proj.weight.tensor",
            "transformer_encoder.13.self_attn.out_proj.bias.tensor",
            "transformer_encoder.13.ff.fc1.weight.tensor",
            "transformer_encoder.13.ff.fc2.weight.tensor",
            "transformer_encoder.13.norm1.weight.tensor",
            "transformer_encoder.13.norm2.weight.tensor",

            // tx encoder layer 14
            "transformer_encoder.14.self_attn.Wqkv.weight.tensor",
            "transformer_encoder.14.self_attn.out_proj.weight.tensor",
            "transformer_encoder.14.self_attn.out_proj.bias.tensor",
            "transformer_encoder.14.ff.fc1.weight.tensor",
            "transformer_encoder.14.ff.fc2.weight.tensor",
            "transformer_encoder.14.norm1.weight.tensor",
            "transformer_encoder.14.norm2.weight.tensor",

            // tx encoder layer 15
            "transformer_encoder.15.self_attn.Wqkv.weight.tensor",
            "transformer_encoder.15.self_attn.out_proj.weight.tensor",
            "transformer_encoder.15.self_attn.out_proj.bias.tensor",
            "transformer_encoder.15.ff.fc1.weight.tensor",
            "transformer_encoder.15.ff.fc2.weight.tensor",
            "transformer_encoder.15.norm1.weight.tensor",
            "transformer_encoder.15.norm2.weight.tensor",

            // tx encoder layer 16
            "transformer_encoder.16.self_attn.Wqkv.weight.tensor",
            "transformer_encoder.16.self_attn.out_proj.weight.tensor",
            "transformer_encoder.16.self_attn.out_proj.bias.tensor",
            "transformer_encoder.16.ff.fc1.weight.tensor",
            "transformer_encoder.16.ff.fc2.weight.tensor",
            "transformer_encoder.16.norm1.weight.tensor",
            "transformer_encoder.16.norm2.weight.tensor",

            // tx encoder layer 17
            "transformer_encoder.17.self_attn.Wqkv.weight.tensor",
            "transformer_encoder.17.self_attn.out_proj.weight.tensor",
            "transformer_encoder.17.self_attn.out_proj.bias.tensor",
            "transformer_encoder.17.ff.fc1.weight.tensor",
            "transformer_encoder.17.ff.fc2.weight.tensor",
            "transformer_encoder.17.norm1.weight.tensor",
            "transformer_encoder.17.norm2.weight.tensor",

            // tx decoder
            "upsample.linear.weight.tensor",
            "upsample.linear.bias.tensor",

            // linear CRF
            "crf.linear.weight.tensor",
    };

    return load_tensors(dir, tensors);
}

ModuleHolder<AnyModule> load_tx_model(const CRFModelConfig &model_config, const torch::TensorOptions &options, tx_stats_t *model_stats, bool use_flash, int nthreads) {
    if (model_stats) {
        model_stats->use_flash = use_flash;
        model_stats->nthreads = nthreads;
    }
    auto model = TxModel(model_config, options, model_stats);
    auto state_dict = load_tx_model_weights(model_config.model_path);
    model->load_state_dict(state_dict);
    model->to(options.dtype().toScalarType());
    model->to(options.device());
    model->eval();

    if (use_flash) {
        INFO("%s", "flash attention enabled");
    } else {
        INFO("%s", "flash attention disabled");
    }

    auto module = AnyModule(model);
    auto holder = ModuleHolder<AnyModule>(module);
    return holder;
}
