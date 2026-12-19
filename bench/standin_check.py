"""Compare the stand-in with the real model: GroupNorm shapes, call and forecast
times. Needs the real model.  -> results/standin_check.json"""
import os, sys, statistics
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, common, model_bench
from model_bench import Configs, unet_call, breakdown
torch.backends.cudnn.benchmark = True
out = {}
for kind in ('standin', 'real'):
    os.environ['WIND_MODEL'] = kind
    model, ckpt = common.load_model()
    cases, _ = common.load_inputs(ckpt)
    case = cases[0]
    calls = model_bench.gn_inventory(model, case)
    inv = Counter((s, g) for s, g in calls)
    nparam = sum(p.numel() for p in model.parameters())
    cfg = Configs(model); res = {}
    for name in ('pytorch', 'fastgn+graph', 'fastgn+fused+fp16w+graph'):
        cfg.set(name)
        fn = unet_call(model, case, False)
        t, _ = common.cuda_time(fn, reps=100, warmup=10)
        b = breakdown(fn)
        common.sample(model, ckpt, case, 0.0); common.sample(model, ckpt, case, 0.0)
        ts = [common.cuda_time(lambda: common.sample(model, ckpt, case, 0.0), reps=1, warmup=0)[0] for _ in range(3)]
        y = common.sample(model, ckpt, case, 0.0)
        res[name] = dict(call_ms=t*1e3, gpu_ms=b['gpu_ms_per_call'], gn_share=b['groupnorm_share'],
                         kernels=b['kernels_per_call'], forecast_s=statistics.median(ts), finite=bool(torch.isfinite(y).all()))
    cfg.reset()
    out[kind] = dict(params=nparam, gn_calls=len(calls), inventory=sorted([list(k)+[v] for k, v in inv.items()]), res=res)
    print(kind, nparam, len(calls))
    for n, r in res.items(): print(f"  {n:<26} call {r['call_ms']:.2f} ms  gpu {r['gpu_ms']:.2f} ms  GN {r['gn_share']:.0%}  kernels {r['kernels']:.0f}  forecast {r['forecast_s']:.3f} s  finite {r['finite']}")
    del model; torch.cuda.empty_cache()
print('same GN inventory:', out['standin']['inventory'] == out['real']['inventory'])
common.save_json(out, 'standin_check.json')
