// Python bindings (fastgn._C). mean and rstd are [N, groups], the layout
// native_group_norm_backward expects.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>

#include "groupnorm.h"

namespace {

int g_blocks_per_sm_override = 0;     // 0: derive from the device

int blocks_per_sm(const cudaDeviceProp* prop) {
    return g_blocks_per_sm_override > 0 ? g_blocks_per_sm_override
                                        : gn_default_blocks_per_sm(prop->maxThreadsPerMultiProcessor);
}

GNPlan make_plan(int N, int C, int HW, int G) {
    const cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    return gn_plan(N, C, HW, G, prop->multiProcessorCount, blocks_per_sm(prop));
}

void set_blocks_per_sm(int64_t n) {   // bench/tune_blocks.py only
    g_blocks_per_sm_override = static_cast<int>(std::max<int64_t>(n, 0));
}

void shape_of(const torch::Tensor& x, int64_t groups, int& N, int& C, int& HW) {
    TORCH_CHECK(x.dim() >= 2, "expected input of shape [N, C, ...], got ", x.sizes());
    N = static_cast<int>(x.size(0));
    C = static_cast<int>(x.size(1));
    HW = (N * C) ? static_cast<int>(x.numel() / (static_cast<int64_t>(N) * C)) : 0;
    TORCH_CHECK(groups > 0 && C % groups == 0, "channels (", C, ") must be divisible by groups (",
                groups, ")");
}

torch::Tensor as_param(const c10::optional<torch::Tensor>& t, const torch::Tensor& x, int C,
                       const char* what) {
    if (!t.has_value() || !t->defined()) return torch::Tensor();
    TORCH_CHECK(t->numel() == C, what, " must have ", C, " elements");
    TORCH_CHECK(t->device() == x.device(), what, " must be on the same device as the input");
    return t->to(torch::kFloat).contiguous();
}

std::vector<torch::Tensor> run(torch::Tensor x, const c10::optional<torch::Tensor>& weight,
                               const c10::optional<torch::Tensor>& bias, int64_t groups, double eps,
                               at::ScalarType out_dtype, const c10::optional<torch::Tensor>& film,
                               bool gelu) {
    TORCH_CHECK(x.is_cuda(), "fastgn expects a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat || x.scalar_type() == torch::kHalf,
                "fastgn supports float32 and float16 inputs, got ", x.scalar_type());
    const at::cuda::OptionalCUDAGuard guard(x.device());
    x = x.contiguous();
    int N, C, HW;
    shape_of(x, groups, N, C, HW);
    const int G = static_cast<int>(groups);
    torch::Tensor w = as_param(weight, x, C, "weight");
    torch::Tensor b = as_param(bias, x, C, "bias");
    torch::Tensor f;
    if (film.has_value() && film->defined()) {
        TORCH_CHECK(film->numel() == static_cast<int64_t>(N) * C, "film must have N*C = ", N * C,
                    " elements, got ", film->sizes());
        TORCH_CHECK(film->device() == x.device(), "film must be on the same device as the input");
        f = film->to(torch::kFloat).contiguous();
    }

    torch::Tensor y = torch::empty_like(x, x.options().dtype(out_dtype));
    torch::Tensor mean = torch::empty({N, G}, x.options().dtype(torch::kFloat));
    torch::Tensor rstd = torch::empty({N, G}, x.options().dtype(torch::kFloat));
    if (x.numel() == 0) return {y, mean, rstd};

    const GNPlan plan = make_plan(N, C, HW, G);
    torch::Tensor ws = torch::empty({static_cast<int64_t>(std::max<size_t>(gn_workspace_bytes(plan), 16))},
                                    x.options().dtype(torch::kByte));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const float* wp = w.defined() ? w.data_ptr<float>() : nullptr;
    const float* bp = b.defined() ? b.data_ptr<float>() : nullptr;
    float* mp = mean.data_ptr<float>();
    float* rp = rstd.data_ptr<float>();
    const float* fp = f.defined() ? f.data_ptr<float>() : nullptr;
    const float e = static_cast<float>(eps);
    auto half_ptr = [](torch::Tensor& t) { return reinterpret_cast<__half*>(t.data_ptr<at::Half>()); };

    cudaError_t err;
    const bool in_half = x.scalar_type() == torch::kHalf;
    const bool out_half = out_dtype == torch::kHalf;
    if (!in_half && !out_half)
        err = gn_forward(x.data_ptr<float>(), wp, bp, y.data_ptr<float>(), mp, rp, ws.data_ptr(),
                         N, C, HW, G, e, plan, stream, fp, gelu);
    else if (!in_half)
        err = gn_forward(x.data_ptr<float>(), wp, bp, half_ptr(y), mp, rp, ws.data_ptr(),
                         N, C, HW, G, e, plan, stream, fp, gelu);
    else if (!out_half)
        err = gn_forward(static_cast<const __half*>(half_ptr(x)), wp, bp, y.data_ptr<float>(), mp, rp,
                         ws.data_ptr(), N, C, HW, G, e, plan, stream, fp, gelu);
    else
        err = gn_forward(static_cast<const __half*>(half_ptr(x)), wp, bp, half_ptr(y), mp, rp,
                         ws.data_ptr(), N, C, HW, G, e, plan, stream, fp, gelu);
    TORCH_CHECK(err == cudaSuccess, "fastgn kernel launch failed: ", cudaGetErrorString(err));
    return {y, mean, rstd};
}

std::vector<torch::Tensor> forward(torch::Tensor x, c10::optional<torch::Tensor> weight,
                                   c10::optional<torch::Tensor> bias, int64_t groups, double eps,
                                   bool out_fp32) {
    const bool fp32_out = out_fp32 || x.scalar_type() == torch::kFloat;
    return run(x, weight, bias, groups, eps, fp32_out ? torch::kFloat : torch::kHalf, c10::nullopt,
               false);
}

// Inference only (no autograd).
torch::Tensor gn_act(torch::Tensor x, c10::optional<torch::Tensor> weight,
                     c10::optional<torch::Tensor> bias, int64_t groups, double eps,
                     c10::optional<torch::Tensor> film, bool gelu, bool out_half) {
    return run(x, weight, bias, groups, eps, out_half ? torch::kHalf : torch::kFloat, film, gelu)[0];
}

std::vector<torch::Tensor> cpu_forward(torch::Tensor x, c10::optional<torch::Tensor> weight,
                                       c10::optional<torch::Tensor> bias, int64_t groups, double eps) {
    TORCH_CHECK(x.device().is_cpu() && x.scalar_type() == torch::kFloat,
                "cpu_forward expects a float32 CPU tensor");
    x = x.contiguous();
    int N, C, HW;
    shape_of(x, groups, N, C, HW);
    const int G = static_cast<int>(groups);
    torch::Tensor w = as_param(weight, x, C, "weight");
    torch::Tensor b = as_param(bias, x, C, "bias");
    torch::Tensor y = torch::empty_like(x);
    torch::Tensor mean = torch::empty({N, G}, x.options());
    torch::Tensor rstd = torch::empty({N, G}, x.options());
    groupnorm_cpu(x.data_ptr<float>(), w.defined() ? w.data_ptr<float>() : nullptr,
                  b.defined() ? b.data_ptr<float>() : nullptr, y.data_ptr<float>(),
                  mean.data_ptr<float>(), rstd.data_ptr<float>(), N, C, HW, G, static_cast<float>(eps));
    return {y, mean, rstd};
}

py::dict plan(int64_t N, int64_t C, int64_t HW, int64_t groups) {
    const cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    const GNPlan p = make_plan(static_cast<int>(N), static_cast<int>(C), static_cast<int>(HW),
                               static_cast<int>(groups));
    py::dict d;
    d["segments"] = p.segments;
    d["segment_length"] = p.seg_len;
    d["chunk"] = p.chunk;
    d["blocks_per_segment"] = p.blocks_per_segment;
    d["total_blocks"] = static_cast<int64_t>(p.segments) * p.blocks_per_segment;
    d["vectorized"] = p.vectorized;
    d["sm_count"] = prop->multiProcessorCount;
    d["max_threads_per_sm"] = prop->maxThreadsPerMultiProcessor;
    d["blocks_per_sm_target"] = blocks_per_sm(prop);
    return d;
}

// In C++ to avoid Python autograd overhead on 26 calls per forward.
// Backward: PyTorch's native_group_norm_backward with our saved mean/rstd.
class GroupNormFunction : public torch::autograd::Function<GroupNormFunction> {
public:
    static torch::Tensor forward(torch::autograd::AutogradContext* ctx, torch::Tensor x,
                                 torch::Tensor weight, torch::Tensor bias, int64_t groups,
                                 double eps, bool out_fp32) {
        auto outs = ::forward(x, weight.defined() ? c10::optional<torch::Tensor>(weight) : c10::nullopt,
                              bias.defined() ? c10::optional<torch::Tensor>(bias) : c10::nullopt,
                              groups, eps, out_fp32);
        ctx->save_for_backward({x, weight, outs[1], outs[2]});
        ctx->saved_data["groups"] = groups;
        ctx->saved_data["has_bias"] = bias.defined();
        return outs[0];
    }

    static torch::autograd::tensor_list backward(torch::autograd::AutogradContext* ctx,
                                                 torch::autograd::tensor_list grads) {
        auto saved = ctx->get_saved_variables();
        torch::Tensor x = saved[0], weight = saved[1], mean = saved[2], rstd = saved[3];
        const int64_t groups = ctx->saved_data["groups"].toInt();
        const bool has_bias = ctx->saved_data["has_bias"].toBool();
        const int64_t N = x.size(0), C = x.size(1), HW = x.numel() / (N * C);
        const std::array<bool, 3> mask = {ctx->needs_input_grad(0),
                                          weight.defined() && ctx->needs_input_grad(1),
                                          has_bias && ctx->needs_input_grad(2)};
        c10::optional<torch::Tensor> w;
        if (weight.defined()) w = weight.to(torch::kFloat);
        auto g = at::native_group_norm_backward(grads[0].to(torch::kFloat).contiguous(),
                                                x.to(torch::kFloat).contiguous(), mean, rstd, w,
                                                N, C, HW, groups, mask);
        torch::Tensor dx = std::get<0>(g);
        if (dx.defined()) dx = dx.to(x.scalar_type());
        return {dx, std::get<1>(g), std::get<2>(g), torch::Tensor(), torch::Tensor(), torch::Tensor()};
    }
};

torch::Tensor group_norm(torch::Tensor x, c10::optional<torch::Tensor> weight,
                         c10::optional<torch::Tensor> bias, int64_t groups, double eps, bool out_fp32) {
    // apply() cannot take undefined tensors: a missing weight/bias becomes 1/0.
    const auto opts = x.options().dtype(torch::kFloat);
    torch::Tensor w = weight.has_value() && weight->defined() ? *weight : torch::ones({x.size(1)}, opts);
    torch::Tensor b = bias.has_value() && bias->defined() ? *bias : torch::zeros({x.size(1)}, opts);
    return GroupNormFunction::apply(x, w, b, groups, eps, out_fp32);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Fast GroupNorm forward for small batches (EE 5351 final project)";
    m.def("group_norm", &group_norm, "GroupNorm on CUDA with autograd support", py::arg("x"),
          py::arg("weight"), py::arg("bias"), py::arg("groups"), py::arg("eps"), py::arg("out_fp32"));
    m.def("forward", &forward, "GroupNorm forward on CUDA", py::arg("x"), py::arg("weight"),
          py::arg("bias"), py::arg("groups"), py::arg("eps"), py::arg("out_fp32"));
    m.def("gn_act", &gn_act, "Fused GroupNorm -> FiLM scale -> GELU (inference only)", py::arg("x"),
          py::arg("weight"), py::arg("bias"), py::arg("groups"), py::arg("eps"), py::arg("film"),
          py::arg("gelu"), py::arg("out_half"));
    m.def("cpu_forward", &cpu_forward, "Sequential CPU reference", py::arg("x"), py::arg("weight"),
          py::arg("bias"), py::arg("groups"), py::arg("eps"));
    m.def("set_blocks_per_sm", &set_blocks_per_sm,
          "Override the planner's blocks-per-SM target (0 = derive from the device)", py::arg("n"));
    m.def("plan", &plan, "Launch geometry for a problem", py::arg("N"), py::arg("C"), py::arg("HW"),
          py::arg("groups"));
}
