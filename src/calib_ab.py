# -*- coding: utf-8 -*-
"""anchor 幅度标定 A/B:用 d12-I(金标准自身导联,输入可得)做逐被试增益校正,
观察能否压低 V1–V6 RMSE(RMSE 对幅度敏感,相关系数不受影响)。

标定公式(统一):scale = RMS(anchor_I) / RMS(pred_I),预测整体乘 scale。
对照:原始预测 vs 标定后,三任务 RMSE + 相关系数。
用法: python calib_ab.py --tag fS0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from official_io import LEADS12
from dl_data import load_full_batch, split_train_val
from ensemble_eval import load_model, TASKS
from train import generate_full, signal_metrics

ROOT = HERE.parent
SCORED = [l for l in LEADS12 if l != 'I']
VLEADS = ['V1', 'V2', 'V3', 'V4', 'V5', 'V6']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='fS0')
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _, _, test_ids = split_train_val()
    caches = load_full_batch(test_ids)
    model, _ = None, None
    import torch as _t
    ck = _t.load(ROOT / 'runs' / args.tag / 'best.pt', weights_only=False,
                 map_location=device)
    from model import UNet1D
    model = UNet1D(in_ch=ck.get('in_ch', 26), meta_dim=ck.get('meta_dim', 0),
                   width=tuple(ck.get('width', (32, 64, 128, 256)))).to(device)
    model.load_state_dict(ck['state']); model.eval()

    stats = {t: {'r_raw': [], 'r_cal': [], 'e_raw': [], 'e_cal': [], 'n': 0}
             for t in ('gen1', 'gen6_d6', 'gen6_scale')}
    scales = []
    for c in caches:
        g = c.gold * c.gain
        anchor = c.gold[0] * c.gain
        anchor_rms = float(np.sqrt(np.mean(anchor ** 2))) + 1e-9
        for task in TASKS:
            if task != 'gen1' and not c.has[task]:
                continue
            pred = generate_full(model, c, task, device)
            pred_I = pred[LEADS12.index('I')]
            pred_rms = float(np.sqrt(np.mean(pred_I ** 2))) + 1e-9
            scale = anchor_rms / pred_rms
            scales.append(scale)
            calibrated = pred * scale
            st = stats[task]; st['n'] += 1
            for l in SCORED:
                st['r_raw'].append(signal_metrics(pred[LEADS12.index(l)], g[LEADS12.index(l)])['correlation'])
                st['r_cal'].append(signal_metrics(calibrated[LEADS12.index(l)], g[LEADS12.index(l)])['correlation'])
            st['e_raw'].append(float(np.sqrt(np.mean([(pred[LEADS12.index(l)] - g[LEADS12.index(l)]) ** 2
                                                      for l in VLEADS]))))
            st['e_cal'].append(float(np.sqrt(np.mean([(calibrated[LEADS12.index(l)] - g[LEADS12.index(l)]) ** 2
                                                      for l in VLEADS]))))
    print(f"标定系数: 中位 {np.median(scales):.3f}(IQR {np.percentile(scales,25):.3f}~{np.percentile(scales,75):.3f})\n")
    print(f"{'任务':12s} {'r_原始':>8s} {'r_标定':>8s} {'RMSE_原始':>10s} {'RMSE_标定':>10s}")
    summary = {}
    for t in ('gen1', 'gen6_d6', 'gen6_scale'):
        s = stats[t]
        m = (np.mean(s['r_raw']), np.mean(s['r_cal']),
             np.mean(s['e_raw']), np.mean(s['e_cal']))
        summary[t] = {'r_raw': m[0], 'r_cal': m[1], 'rmse_raw': m[2], 'rmse_cal': m[3]}
        print(f"{t:12s} {m[0]:8.4f} {m[1]:8.4f} {m[2]:10.1f} {m[3]:10.1f}")
    (ROOT / 'runs' / f'calib_ab_{args.tag}.json').write_text(
        json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
