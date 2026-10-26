# -*- coding: utf-8 -*-
"""推理端增益消融:代数一致化 × Hann 淡化,在 40 人测试集上的 2×2 对比。"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from official_io import LEADS12
from dl_data import split_train_val, load_full_batch
from model import UNet1D
from train import generate_full, signal_metrics

ROOT = HERE.parent


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _, _, test_ids = split_train_val()
    caches = load_full_batch(test_ids)
    ck = torch.load(ROOT / 'runs' / 'v1' / 'best.pt', weights_only=False, map_location=device)
    model = UNet1D(in_ch=ck.get('in_ch', 26), meta_dim=ck.get('meta_dim', 0),
                   width=tuple(ck.get('width', (32, 64, 128, 256)))).to(device)
    model.load_state_dict(ck['state'])
    print(f"checkpoint epoch {ck['epoch']}, {len(test_ids)} 测试被试\n")

    results = {}
    print(f"{'配置':28s} {'gen1':>7s} {'gen6_d6':>8s} {'gen6_scale':>10s} {'总分':>7s}")
    for blend in (False, True):
        for algebra in (False, True):
            m = {}
            for task in ('gen1', 'gen6_d6', 'gen6_scale'):
                rs, used = [], 0
                for c in caches:
                    if task != 'gen1' and not c.has[task]:
                        continue
                    used += 1
                    out = generate_full(model, c, task, device, blend=blend, algebra=algebra)
                    g = c.gold * c.gain
                    for l in [x for x in LEADS12 if x != 'I']:
                        rs.append(signal_metrics(out[LEADS12.index(l)], g[LEADS12.index(l)])['correlation'])
                m[task] = float(np.mean(rs))
                m[task + '_n'] = used
            score = 0.5 * m['gen1'] + 0.25 * m['gen6_scale'] + 0.25 * m['gen6_d6']
            tag = f"blend={blend:d} algebra={algebra:d}"
            results[tag] = m | {'score': score}
            print(f"{tag:28s} {m['gen1']:7.4f} {m['gen6_d6']:8.4f} {m['gen6_scale']:10.4f} {score:7.4f}")

    out = ROOT / 'runs' / 'v1' / 'variant_ablation.json'
    out.write_text(json.dumps(results, indent=1))
    print(f"\n已保存 {out}")


if __name__ == '__main__':
    main()
