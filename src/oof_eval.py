# -*- coding: utf-8 -*-
"""5 折全量集成的折外(OOF)评估。

每个被试只用未在其上训练的 4 个折模型平均预测:
  - 全体 200 人 → 部署口径估计;
  - 40 人测试子集(与 fS0/fS1 同池)→ 与历史结果直接可比的无偏数字。
用法: python oof_eval.py
"""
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

folds = json.loads((ROOT / 'data' / 'folds.json').read_text())
fold_models = []
for k in range(5):
    ck = torch.load(ROOT / 'runs' / f'fold{k}' / 'best.pt', weights_only=False,
                    map_location=device)
    m = UNet1D(in_ch=ck.get('in_ch', 26), meta_dim=ck.get('meta_dim', 0),
               width=tuple(ck.get('width', (32, 64, 128, 256)))).to(device)
    m.load_state_dict(ck['state']); m.eval()
    fold_models.append(m)
print("5 个折模型加载完成", flush=True)

_, _, test_ids = split_train_val()
test_set = set(test_ids)
all_ids = sorted(folds)


def score_batch(pairs):
    rs, rms = [], []
    for pred, gold in pairs:
        for l in SCORED:
            rs.append(signal_metrics(pred[LEADS12.index(l)], gold[LEADS12.index(l)])['correlation'])
        rms.append(float(np.sqrt(np.mean([(pred[LEADS12.index(l)] - gold[LEADS12.index(l)]) ** 2
                                          for l in VLEADS]))))
    score = 0.5  # 占位:rs/rms 已混合任务,改为逐任务计
    return rs, rms


def evaluate(id_list, label):
    per_task = {t: {'r': [], 'rmse': [], 'n': 0} for t in TASKS}
    caches = load_full_batch(id_list)
    for c in caches:
        # OOF 正确姿势:只用被试所属折的那个模型——它是唯一未在该被试上训练的
        # (其余 4 个折模型的 fit 集都包含本折;此前选反导致 0.93 的泄漏假象)
        fam = [fold_models[folds[c.sid]]]
        for task in TASKS:
            if task != 'gen1' and not c.has[task]:
                continue
            stack = np.stack([generate_full(m, c, task, device) for m in fam], 0).mean(0)
            g = c.gold * c.gain
            per_task[task]['n'] += 1
            for l in SCORED:
                per_task[task]['r'].append(
                    signal_metrics(stack[LEADS12.index(l)], g[LEADS12.index(l)])['correlation'])
            per_task[task]['rmse'].append(float(np.sqrt(np.mean(
                [(stack[LEADS12.index(l)] - g[LEADS12.index(l)]) ** 2 for l in VLEADS]))))
    out = {}
    for t in TASKS:
        d = per_task[t]
        out[t] = {'r11': float(np.mean(d['r'])), 'v_rmse': float(np.mean(d['rmse'])), 'n': d['n']}
    out['score'] = (0.5 * out['gen1']['r11'] + 0.25 * out['gen6_scale']['r11']
                    + 0.25 * out['gen6_d6']['r11'])
    merged_rmse = (out['gen6_d6']['v_rmse'] + out['gen6_scale']['v_rmse']) / 2
    print(f"[{label}] " + ' '.join(f"{t}={out[t]['r11']:.4f}" for t in TASKS)
          + f" score={out['score']:.4f} 合并RMSE={merged_rmse:.1f}uV", flush=True)
    return out


res200 = evaluate(all_ids, "全体 200 人(OOF)")
res40 = evaluate(test_ids, "40 人测试子集(无偏)")
(ROOT / 'runs' / 'fold5_oof.json').write_text(
    json.dumps({'all200': res200, 'test40': res40}, indent=1))
print(f"\n已保存 runs/fold5_oof.json")
