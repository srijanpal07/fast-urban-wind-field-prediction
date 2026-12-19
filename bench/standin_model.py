"""Stand-in for the unpublished wind model: a generic conditional U-Net with random
weights and the same workload (300x300 grid, the same 26 GroupNorm shapes, residual
blocks with FiLM, axial and full attention, Euler flow-matching sampler at batch 1).
For timing only; its forecasts mean nothing."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Configuration of the benchmarked model (only what the stand-in needs).
CONFIG = dict(grid_h=300, grid_w=300, hidden=32, n_levels=4, t_emb_dim=256,
              obs_channels=10, geo_in_channels=10, geo_channels=8, T_out=1,
              axial_levels=(1, 2), full_attn_from_level=3,
              use_physics_prior=False, prior_projection='none')


def _groups(c):
    return next(g for g in (8, 4, 2, 1) if c % g == 0)


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, s):
        half = self.dim // 2
        f = torch.exp(-math.log(10000.0) * torch.arange(half, device=s.device) / (half - 1))
        a = s.float()[:, None] * f[None] * 1000.0
        return self.mlp(torch.cat([a.sin(), a.cos()], dim=-1))


class ResBlock(nn.Module):
    """Attribute names match what fastgn.fuse_model looks for."""

    def __init__(self, cin, cout, t_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(cin), cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2 = nn.GroupNorm(_groups(cout), cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.act = nn.GELU()
        self.t_scale = nn.Linear(t_dim, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(self.act(self.norm1(x)))
        h = self.norm2(h) * (1.0 + self.t_scale(t_emb)[:, :, None, None])
        h = self.conv2(self.act(h))
        return h + self.skip(x)


class FullAttention(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(_groups(c), c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x).reshape(B, C, H * W).transpose(1, 2)
        h, _ = self.attn(h, h, h, need_weights=False)
        return x + h.transpose(1, 2).reshape(B, C, H, W)


class AxialAttention(nn.Module):
    """Attention along each row, then along each column."""

    def __init__(self, c, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(_groups(c), c)
        self.row = nn.MultiheadAttention(c, heads, batch_first=True)
        self.col = nn.MultiheadAttention(c, heads, batch_first=True)
        self.proj = nn.Conv2d(c, c, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        r = h.permute(0, 2, 3, 1).reshape(B * H, W, C)
        r, _ = self.row(r, r, r, need_weights=False)
        h = r.reshape(B, H, W, C).permute(0, 3, 1, 2)
        c = h.permute(0, 3, 2, 1).reshape(B * W, H, C)
        c, _ = self.col(c, c, c, need_weights=False)
        h = c.reshape(B, W, H, C).permute(0, 3, 2, 1)
        return x + self.proj(h)


class NormMix(nn.Module):
    """GroupNorm followed by a per-pixel channel mix (a length-1 attention)."""

    def __init__(self, c):
        super().__init__()
        self.norm = nn.GroupNorm(_groups(c), c)
        self.mix = nn.Conv2d(c, c, 1)

    def forward(self, x):
        return x + self.mix(self.norm(x))


class StandInUNet(nn.Module):
    def __init__(self, cfg=CONFIG):
        super().__init__()
        hid, L, td = cfg['hidden'], cfg['n_levels'], cfg['t_emb_dim']
        self.geo = nn.Sequential(                                  # geometry encoder
            nn.Conv2d(cfg['geo_in_channels'], 16, 3, padding=1), nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv2d(16, cfg['geo_channels'], 3, padding=1),
            nn.GroupNorm(_groups(cfg['geo_channels']), cfg['geo_channels']), nn.GELU())
        self.t_embed = TimeEmbedding(td)
        self.lift = nn.Conv2d(2 + cfg['obs_channels'] + cfg['geo_channels'], hid, 1)

        self.enc, self.enc_attn, self.down, chans = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), []
        ch = hid
        for i in range(L):
            self.enc.append(ResBlock(ch, ch, td))
            if i in cfg['axial_levels']:
                self.enc_attn.append(AxialAttention(ch))
            elif i >= cfg['full_attn_from_level']:
                self.enc_attn.append(FullAttention(ch))
            else:
                self.enc_attn.append(nn.Identity())
            chans.append(ch)
            self.down.append(nn.Conv2d(ch, 2 * ch, 3, stride=2, padding=1))
            ch *= 2

        self.mid = ResBlock(ch, ch, td)
        self.mid_attn = FullAttention(ch)
        self.mid_mix = NormMix(ch)

        self.up, self.dec, self.dec_attn = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(L)):
            self.up.append(nn.ConvTranspose2d(ch, ch // 2, 2, stride=2))
            self.dec.append(ResBlock(ch // 2 + chans[i], ch // 2, td))
            self.dec_attn.append(FullAttention(ch // 2) if i >= cfg['full_attn_from_level'] else nn.Identity())
            ch //= 2
        self.out = nn.Conv2d(hid, 2, 1)
        with torch.no_grad():                    # keep random-weight outputs small and finite
            self.out.weight.mul_(0.1)

    def forward(self, x, s, obs, geo):
        """x [B,2,1,H,W] (or [B,2,H,W]), s [B], obs [B,10,H,W], geo [B,10,H,W] -> like x."""
        five = x.dim() == 5
        if five:
            x = x[:, :, 0]
        t = self.t_embed(s)
        h = self.lift(torch.cat([x, obs, self.geo(geo)], dim=1))
        skips = []
        for res, attn, down in zip(self.enc, self.enc_attn, self.down):
            h = attn(res(h, t))
            skips.append(h)
            h = down(h)
        h = self.mid_mix(self.mid_attn(self.mid(h, t)))
        for up, res, attn in zip(self.up, self.dec, self.dec_attn):
            skip = skips.pop()
            h = up(h)
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            h = attn(res(torch.cat([h, skip], dim=1), t))
        v = self.out(h)
        return v[:, :, None] if five else v

    def sample(self, obs, geo, n_samples=20, n_steps=20, rho=0.0, device='cuda', solid_mask=None,
               chunk_size=1, **_):
        """Euler flow-matching ensemble, one member at a time; rho > 0 adds an observation guidance gradient."""
        dev = torch.device(device)
        obs, geo = obs.to(dev), geo.to(dev)
        H, W = obs.shape[-2:]
        fluid = (~solid_mask.to(dev)).float() if solid_mask is not None else None
        ds, out = 1.0 / n_steps, []
        amp = dev.type == 'cuda'
        for start in range(0, n_samples, chunk_size):
            B = min(chunk_size, n_samples - start)
            o, g = obs.expand(B, -1, -1, -1), geo.expand(B, -1, -1, -1)
            x = torch.randn(B, 2, 1, H, W, device=dev)
            for k in range(n_steps):
                s = torch.full((B,), k / n_steps, device=dev)
                if rho > 0:
                    xr = x.detach().requires_grad_(True)
                    with torch.autocast('cuda', enabled=amp):
                        v = self.forward(xr, s, o, g).float()
                    pred = (xr + (1 - k / n_steps) * v)[:, :, 0]
                    loss = (o[:, 3:4] * (pred - o[:, 1:3]) ** 2).sum()
                    grad = torch.autograd.grad(loss, xr)[0]
                else:
                    with torch.no_grad(), torch.autocast('cuda', enabled=amp):
                        v = self.forward(x, s, o, g).float()
                    grad = 0.0
                with torch.no_grad():
                    x = x + ds * v - rho * grad
                    if fluid is not None:
                        x = x * fluid
            out.append(x.detach())
        return torch.cat(out)


def build_standin(device='cuda', seed=0):
    """Returns (model, config) like common.load_model."""
    torch.manual_seed(seed)
    model = StandInUNet().to(device).eval()
    return model, dict(CONFIG, standin=True)
