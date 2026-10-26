# -*- coding: utf-8 -*-
"""干净集成网格评估:40 人测试池上,候选成员 = fS 系模型(对该池全体干净)
+ 可选"被试所属折的 v9 折模型"(对该被试干净)。

用法: python clean_ensemble_eval.py --fs-tags fS0 fS1 fS2 fS3 --pre-v9 runs/pre_v9/last.pt
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from official_io import LEADS12
from dl_data import load_full_batch, split_train_val
from model import UNet1D
from train import generate_full, signal_metrics

ROOT = HERE.parent
SCORED = [l for l in LEADS12 if l != 'I']
VLEADS = ['V1', 'V2', 'V3', 'V4', 'V5', 'V6']
TASKS = ('gen1', 'gen6_d6', 'gen6_scale')
device = 'cuda' if torch.cuda.is_available() else 'cpu'


def load_model(path):
    ck = torch.load(path, weights_only=False, map_location=device)
    m = UNet1D(in_ch=ck.get('in_ch', 26), meta_dim=ck.get('meta_dim', 0),
               width=tuple(ck.get('width', (32, 64, 128, 256)))).to(device)
    m.load_state_dict(ck['state']); m.eval()
    return m


def score(preds, caches):
    per_task = {}
    for task in TASKS:
        rs, rms = [], []
        for ci, c in enumerate(caches):
            if task != 'gen1' and not c.has[task]:
                continue
            g = c.gold * c.gain
            for l in SCORED:
                rs.append(signal_metrics(preds[ci][task][LEADS12.index(l)],
                                         g[LEADS12.index(l)])['correlation'])
            rms.append(float(np.sqrt(np.mean([(preds[ci][task][LEADS12.index(l)]
                                               - g[LEADS12.index(l)]) ** 2 for l in VLEADS]))))
        per_task[task] = float(np.mean(rs))
    per_task['score'] = (0.5 * per_task['gen1'] + 0.25 * per_task['gen6_scale']
                         + 0.25 * per_task['gen6_d6'])
    return per_task


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fs-tags', nargs='+', default=['fS0', 'fS1'])
    ap.add_argument('--pre-v9', default=str(ROOT / 'runs' / 'pre_v9' / 'last.pt'))
    args = ap.parse_args()

    _, _, test_ids = split_train_val()
    caches = load_full_batch(test_ids)
    folds = json.loads((ROOT / 'data' / 'folds.json').read_text())

    fs_models = [load_model(ROOT / 'runs' / t / 'best.pt') for t in args.fs_tags]

    # v9 折模型按被试所属折取用
    v9_cks = [torch.load(ROOT / 'runs' / f'fold{k}v9' / 'best.pt',
                         weights_only=False, map_location=device)
              for k in range(5)]
    v9_models = []
    for ck in v9_cks:
        m = UNet1D(in_ch=ck.get('in_ch', 26), meta_dim=ck.get('meta_dim', 0),
                   width=tuple(ck.get('width', (32, 64, 128, 256)))).to(device)
        m.load_state_dict(ck['state']); m.eval()
        v9_models.append(m)

    # 预生成:每个 fS 模型的全部预测;每个被试的 own-fold-v9 预测
    fs_preds, own_v9_preds = [], []
    for c in caches:
        fs_preds.append({task: np.stack([generate_full(m, c, task, device)
                                         for m in fs_models], 0) for task in TASKS})
        ov = v9_models[folds[c.sid]]
        own_v9_preds.append({task: generate_full(ov, c, task, device) for task in TASKS})
    print("预测生成完毕\n", flush=True)

    results = {}
    n_fs = len(fs_models)
    for r in range(1, n_fs + 1):
        for combo in itertools.combinations(range(n_fs), r):
            for use_v9 in (False, True):
                preds = []
                for ci, c in enumerate(caches):
                    p = {}
                    for task in TASKS:
                        stack = fs_preds[ci][task][list(combo)]
                        if use_v9:
                            stack = np.concatenate([stack, own_v9_preds[ci][task][None]], 0)
                        p[task] = stack.mean(0)
                    preds.append(p)
                s = score(preds, caches)
                tag = '+'.join(args.fs_tags[i] for i in combo) + ('+v9own' if use_v9 else '')
                results[tag] = s
                print(f"{tag:40s} " + ' '.join(f"{t}={s[t]:.4f}" for t in TASKS)
                      + f" score={s['score']:.4f}", flush=True)

    best = max(results.items(), key=lambda kv: kv[1]['score'])
    print(f"\n最优组合: {best[0]}  score={best[1]['score']:.4f}")
    (ROOT / 'runs' / 'clean_ensemble_grid.json').write_text(
        json.dumps({'results': results, 'best': best[0]}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
