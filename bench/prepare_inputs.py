"""Build real model inputs (drone observations + CFD ground truth) following the
research repo's real-scale evaluation protocol.  -> data/demo450_inputs.pt"""
import argparse
import os
import time

import numpy as np
import torch

import common

CACHE = os.path.join(common.WIND_REPO, 'data/phase5_cache/demo_city_450_v2')
DB = os.path.join(common.WIND_REPO, 'outputs/phase5/realscale/eval_dit_scratch/runs/db_demo450_6ang_tail3750.npz')
DT, NFR, DEV_S, L_WIN, N_SEEDS = 0.2, 12500, 1750.0, 1500, 16   # values from eval_rs_arms.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--angles', type=float, nargs='+', default=[30.0, 150.0, 270.0])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    a = ap.parse_args()

    common.wind_imports()
    cwd = os.getcwd()
    os.chdir(common.WIND_REPO)                       # the research code uses repo-relative paths
    import calibrate_fm
    from bc_lookup import BCLookup, _wrap
    from enoi import base_from_checkpoint
    from src.data.geometry import city_box
    os.chdir(cwd)

    _, ref = common.load_model('cpu')
    mask = np.load(os.path.join(CACHE, 'obstacle_mask_z2000.npy')).astype(bool)
    H, W = mask.shape
    assert (H, W) == (ref['grid_h'], ref['grid_w']), (mask.shape, ref['grid_h'], ref['grid_w'])
    fluid = ~mask
    r0, r1, c0, c1 = city_box(mask)
    box = np.zeros_like(mask)
    box[r0:r1, c0:c1] = True
    box &= fluid

    proto = dict(
        obs_channels=ref['obs_channels'], geo_rays=ref.get('geo_rays', False),
        ray_length_scale_px=ref.get('ray_length_scale_px'),
        lbm_to_ms=ref.get('lbm_to_ms', 1.0), default_margin=ref.get('default_margin', 0.1),
        use_physical_kinematics=ref.get('use_physical_kinematics', False),
        cell_size_m=ref['cell_size_m'], dt_cfd=DT, drone_speed_ms=ref['drone_speed_ms'],
        flight_start_min_s=None,
        flight_min_s=ref.get('flight_min_s', 220.0), flight_max_s=ref.get('flight_max_s', 260.0),
        drone_hz=ref.get('drone_hz', 10.0), routing=ref.get('routing', 'traverse'),
        intersections=None, start_band=None, goal_band=None,
        prev_leg_weight=ref.get('prev_leg_weight', 0.3), wind_mode=ref.get('wind_mode'),
        obs_halflife=ref.get('obs_halflife'), obs_halflife_m=ref.get('obs_halflife_m'),
        gt_frames=10, no_coord_ramps=ref.get('no_coord_ramps', False),
        obs_base=ref.get('obs_base_channels'), bc_cond=ref.get('bc_cond', 'none'))
    lk = BCLookup(DB, obstacle_mask=mask)
    proto['bc_lookup'] = base_from_checkpoint(ref, DB, mask, lookup=lk)

    dev_frame = int(round(DEV_S / DT)) - 1
    ends = np.linspace(dev_frame + L_WIN + 1, NFR, N_SEEDS).astype(int)
    cases = []
    for ang in a.angles:
        assert not np.any(np.abs(_wrap(lk.angle - ang)) < 1e-3), f'{ang} is in the retrieval DB'
        fp = os.path.join(CACHE, f'cfd_test_a{ang:07.3f}_s2.0_z2000.npz')
        t0 = time.time()
        d = np.load(fp)
        u_all = np.ascontiguousarray(d['u'][dev_frame:])
        v_all = np.ascontiguousarray(d['v'][dev_frame:])
        print(f'{ang:.0f} deg: loaded in {time.time() - t0:.0f} s', flush=True)
        for seed in a.seeds:
            E = int(ends[seed]) - dev_frame
            S = E - L_WIN
            rng = np.random.default_rng(seed)
            obs_t, geo_t, solid_t, gt_b, raw, _ = calibrate_fm.build_obs_tensor(
                u_all[S:E], v_all[S:E], mask, H, W, rng, 'cpu', ref['T_out'],
                return_obs_raw=True, return_weights=True, **proto)
            t_end = S + int(round(float(np.max(raw['t']))))
            gt = np.stack([u_all[t_end:t_end + 10].astype(np.float32),
                           v_all[t_end:t_end + 10].astype(np.float32)])
            assert gt.shape[1] == 10 and np.allclose(gt[:, 0], gt_b[:, 0], atol=1e-3), 'GT mismatch'
            cases.append(dict(name=f'a{ang:.0f}_seed{seed}', angle=ang, seed=seed,
                              n_obs=len(raw['x']), obs=obs_t.cpu(), geo=geo_t.cpu(),
                              solid=solid_t.cpu(), gt=torch.from_numpy(gt),
                              fluid=torch.from_numpy(fluid), box=torch.from_numpy(box)))
            print(f'  seed {seed}: {len(raw["x"])} drone samples, obs {tuple(obs_t.shape)}, '
                  f'geo {tuple(geo_t.shape)}', flush=True)
        del u_all, v_all, d

    os.makedirs(common.DATA, exist_ok=True)
    torch.save(cases, common.INPUTS)
    print(f'wrote {os.path.relpath(common.INPUTS, common.PROJECT)} ({len(cases)} cases)')


if __name__ == '__main__':
    main()
