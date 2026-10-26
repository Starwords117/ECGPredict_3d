# -*- coding: utf-8 -*-
"""多模型集成评估:对 40 人测试集逐模型与平均预测分别计分(官方指标),
并测量单任务整段生成的 GPU/CPU 耗时(EXE 交付预算)。

用法: python ensemble_eval.py --tags fS0 fS1
"""
import argparse
import json
import sys
import time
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
SCORED = [l for l in LEADS12 if l != 'I']
VLEADS = ['V1', 'V2', 'V3', 'V4', 'V5', 'V6']
TASKS = ('gen1', 'gen6_d6', 'gen6_scale')


def load_model(path, device):
    ck = torch.load(path, weights_only=False, map_location=device)
    m = UNet1D(in_ch=ck.get('in_ch', 26), meta_dim=ck.get('meta_dim', 0),
               width=tuple(ck.get('width', (32, 64, 128, 256)))).to(device)
    m.load_state_dict(ck['state'])
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', nargs='+', required=True)
    ap.add_argument('--split', default='test', choices=['test', 'val'])
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _, val_ids, test_ids = split_train_val()
    ids = test_ids if args.split == 'test' else val_ids
    caches = load_full_batch(ids)

    models = []
    for t in args.tags:
        m = load_model(ROOT / 'runs' / t / 'best.pt', device)
        models.append(m)
    print(f"{len(models)} 模型: {args.tags} | {len(caches)} 被试 | device={device}\n")

    if device == 'cuda':
        mcpu = load_model(ROOT / 'runs' / args.tags[0] / 'best.pt', 'cpu')
        t0 = time.time()
        generate_full(mcpu, caches[0], 'gen1', 'cpu')
        dt = time.time() - t0
        print(f"CPU 单任务整段生成: {dt:.2f}s → {len(models)} 模型×200 人×3 任务 ≈ "
              f"{dt*len(models)*600/60:.0f} 分钟\n")

    def score(pred_by_model):
        per_task = {}
        for task in TASKS:
            rs, rms, used = [], [], 0
            for ci, c in enumerate(caches):
                if task != 'gen1' and not c.has[task]:
                    continue
                used += 1
                g = c.gold * c.gain
                for l in SCORED:
                    rs.append(signal_metrics(pred_by_model[ci][task][LEADS12.index(l)],
                                             g[LEADS12.index(l)])['correlation'])
                rms.append(float(np.sqrt(np.mean([(pred_by_model[ci][task][LEADS12.index(l)]
                                                   - g[LEADS12.index(l)]) ** 2 for l in VLEADS]))))
            per_task[task] = {'r11': float(np.mean(rs)), 'v_rmse': float(np.mean(rms)), 'n': used}
        per_task['score'] = (0.5 * per_task['gen1']['r11'] + 0.25 * per_task['gen6_scale']['r11']
                             + 0.25 * per_task['gen6_d6']['r11'])
        return per_task

    for mi, m in enumerate(models):
        preds = []
        for c in caches:
            p = {task: generate_full(m, c, task, device) for task in TASKS}
            preds.append(p)
        s = score(preds)
        print(f"[{args.tags[mi]}] " + ' '.join(f"{t}={s[t]['r11']:.4f}" for t in TASKS)
              + f" score={s['score']:.4f}")

    preds = []
    for c in caches:
        p = {task: np.stack([generate_full(m, c, task, device) for m in models], 0).mean(0)
             for task in TASKS}
        preds.append(p)
    s = score(preds)
    print(f"\n[集成×{len(models)}] " + ' '.join(f"{t}={s[t]['r11']:.4f}" for t in TASKS)
          + f" score={s['score']:.4f}  合并RMSE={(s['gen6_d6']['v_rmse']+s['gen6_scale']['v_rmse'])/2:.1f}uV")
    (ROOT / 'runs' / f"ensemble_{'_'.join(args.tags)}.json").write_text(
        json.dumps({'tags': args.tags, 'ensemble': s}, indent=1))


if __name__ == '__main__':
    main()
