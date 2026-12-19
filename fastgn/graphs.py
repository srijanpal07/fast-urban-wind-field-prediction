"""Replay no-grad forward calls as CUDA Graphs, one per input shape.
Call patch_model() before enable_cuda_graph(), and disable_cuda_graph() before unpatching."""
import torch


def _autocast_dtype():
    if not torch.is_autocast_enabled('cuda'):
        return None
    return torch.get_autocast_dtype('cuda')


class _GraphedForward:
    def __init__(self, module, eager_forward, warmup=3):
        self.module = module
        self.eager = eager_forward
        self.warmup = warmup
        self.graphs = {}
        self.pool = None

    def _key(self, args):
        return tuple((tuple(a.shape), a.dtype, a.device) for a in args) + (_autocast_dtype(),)

    def _capture(self, args, key):
        static_in = [a.detach().clone() for a in args]
        amp = _autocast_dtype()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.no_grad(), \
                torch.autocast('cuda', dtype=amp or torch.float16, enabled=amp is not None):
            for _ in range(self.warmup):
                self.eager(*static_in)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool), torch.no_grad(), \
                torch.autocast('cuda', dtype=amp or torch.float16, enabled=amp is not None):
            static_out = self.eager(*static_in)
        self.pool = graph.pool()
        self.graphs[key] = (graph, static_in, static_out)

    def __call__(self, *args, **kwargs):
        if (kwargs or torch.is_grad_enabled() or not all(isinstance(a, torch.Tensor) and a.is_cuda for a in args)):
            return self.eager(*args, **kwargs)
        key = self._key(args)
        if key not in self.graphs:
            self._capture(args, key)
        graph, static_in, static_out = self.graphs[key]
        for dst, src in zip(static_in, args):
            dst.copy_(src)
        graph.replay()
        # The output buffer is overwritten by the next replay: hand out a copy.
        return static_out.clone()


def enable_cuda_graph(model: torch.nn.Module) -> None:
    """Route model.forward through CUDA Graphs for no-grad calls."""
    if isinstance(model.__dict__.get('forward'), _GraphedForward):
        return
    model.forward = _GraphedForward(model, model.forward)


def disable_cuda_graph(model: torch.nn.Module) -> None:
    """Restore the ordinary forward and free the captured graphs."""
    if isinstance(model.__dict__.get('forward'), _GraphedForward):
        del model.forward
        torch.cuda.synchronize()
