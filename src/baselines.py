# -*- coding: utf-8 -*-
"""三任务线性基线:中位拍 ridge 回归 + 金标准 R 网格 stamping。

方法(对应"跨记录无逐拍对应"的现实):
  特征 = 输入设备的 RR 归一化中位拍(± d12-I 锚点中位拍)
  目标 = 金标准 12 导联中位拍
  模型 = 逐相位 ridge 回归(全局跨被试拟合)
  推理 = 预测中位拍 stamp 到金标准 R 网格(测试时由 d12-I 输入检测)
指标 = 官方 evaluate.signal_metrics(11 计分导联均值 r,V1–V6 RMSE)

变体:
  gen6_d6 / gen6_scale / gen1_watch       纯任务输入(诚实基线)
  *_anchor                                + d12-I 锚点通道
  ceiling                                 金标准自身中位拍 stamp(形态学上限)
  oracle_transplant_d6                    d6 自有导联直接移植(设备形态差距)
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from official_io import LEADS12, LIMB6
from synth import median_beats, stamp, PHASE_PTS
from dsp import pearson_r

PROC = ROOT / 'data' / 'processed'
TEST_KIT = ROOT / 'test_kit' / '赛题1测试说明及配套接口文件'
SCORED = [l for l in LEADS12 if l != 'I']
VLEADS = ['V1', 'V2', 'V3', 'V4', 'V5', 'V6']
SEED = 0

# 官方评测函数
sys.path.insert(0, str(TEST_KIT))
_spec = importlib.util.spec_from_file_location('official_evaluate', TEST_KIT / 'evaluate.py')
oe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oe)
signal_metrics = oe.signal_metrics


def make_split(subjects_with_scale, n_test=40, seed=SEED):
    rng = np.random.default_rng(seed)
    withs = sorted(subjects_with_scale[True])
    withouts = sorted(subjects_with_scale[False])
    n_t_w = round(n_test * len(withs) / (len(withs) + len(withouts)))
    test = set(rng.choice(withs, n_t_w, replace=False)) | set(rng.choice(withouts, n_test - n_t_w, replace=False))
    return test


def extract_features(npz):
    """返回 dict:各输入中位拍、金标准中位拍、stamp 网格。"""
    gold = npz['gold12'].astype(np.float64)
    rpk_I, rpk_II = npz['rpk_gold_I'], npz['rpk_gold_II']
    f = {'grid': rpk_I if len(rpk_I) >= 2 else rpk_II,
         'gold_med': median_beats(gold, rpk_II),
         'anchor_med': median_beats(gold[LEADS12.index('I')], rpk_I if len(rpk_I) >= 2 else rpk_II)}
    d6 = npz['d6_native']
    f['d6_med'] = median_beats(d6, npz['rpk_d6']) if npz['rpk_d6'].size else None
    sc = npz['scale_native']
    f['scale_med'] = median_beats(sc, npz['rpk_scale']) if sc.size and npz['rpk_scale'].size else None
    w = npz['watch_native']
    f['watch_med'] = median_beats(w, npz['rpk_watch']) if w.size and npz['rpk_watch'].size else None
    return f


def fit_ridge(Xs, Ys, grid=(1e2, 1e3, 1e4, 1e5), val_frac=0.2):
    """Xs: list(n_in), Ys: list(12,p)。返回 (W, bx, by, lam)。"""
    n = len(Xs)
    n_val = max(2, int(n * val_frac))
    Xtr, Ytr = np.stack(Xs[:-n_val]), np.stack(Ys[:-n_val])
    Xva, Yva = np.stack(Xs[-n_val:]), np.stack(Ys[-n_val:])
    bx, by = Xtr.mean(0), Ytr.mean(0)
    Xtr_c, Ytr_c, Xva_c = Xtr - bx, Ytr - by, Xva - bx
    G = Xtr_c.reshape(-1, Xtr.shape[-1]).T @ Xtr_c.reshape(-1, Xtr.shape[-1])
    A = Xtr_c.reshape(-1, Xtr.shape[-1]).T @ Ytr_c.reshape(-1, Ytr.shape[-1])
    d = Xtr.shape[-1]
    best = None
    for lam in grid:
        W = np.linalg.solve(G + lam * np.eye(d), A)
        err = np.mean((Xva_c @ W - (Yva - by)) ** 2)
        if best is None or err < best[0]:
            best = (err, lam, W)
    _, lam, W = best
    return W, bx, by, lam


def apply_ridge(W, bx, by, x):
    return (x - bx) @ W + by


def main():
    files = sorted(PROC.glob('HNU*.npz'))
    feats, scale_flags = {}, {}
    for f in files:
        npz = np.load(f)
        sid = f.stem
        feats[sid] = extract_features(npz)
        scale_flags[sid] = bool(npz['scale_native'].size)
    subjects = sorted(feats)
    test_set = make_split({True: [s for s in subjects if scale_flags[s]],
                           False: [s for s in subjects if not scale_flags[s]]})
    train = [s for s in subjects if s not in test_set]
    print(f"被试 {len(subjects)}:train {len(train)} / test {len(test_set)}(test 含体脂秤 {sum(scale_flags[s] for s in test_set)})\n")

    gold_dim = 12 * PHASE_PTS

    def stack_target(sids):
        X, Y, ok = [], [], []
        for s in sids:
            f = feats[s]
            if f['gold_med'] is None:
                continue
            X.append(s); Y.append(f['gold_med'].ravel()); ok.append(s)
        return X, np.stack(Y), ok

    _, Ytr_all, ok_tr = stack_target(train)
    mean_target = Ytr_all.mean(0).reshape(12, PHASE_PTS)

    variants = {
        'gen1_anchor_only': lambda f: f['anchor_med'],
        'gen1_watch': lambda f: f['watch_med'],
        'gen1_anchor+watch': lambda f: np.vstack([f['anchor_med'], f['watch_med']])
            if (f['anchor_med'] is not None and f['watch_med'] is not None) else None,
        'gen6_d6': lambda f: f['d6_med'],
        'gen6_d6+anchor': lambda f: np.vstack([f['anchor_med'], f['d6_med']])
            if (f['anchor_med'] is not None and f['d6_med'] is not None) else None,
        'gen6_scale': lambda f: f['scale_med'],
        'gen6_scale+anchor': lambda f: np.vstack([f['anchor_med'], f['scale_med']])
            if (f['anchor_med'] is not None and f['scale_med'] is not None) else None,
    }

    results = {}
    print(f"{'variant':22s} {'11导联r':>9s} {'V1-6RMSE':>9s} {'n_eval':>7s} {'无输入':>7s} {'失败':>5s}")
    for name, getx in variants.items():
        Xs, Ys = [], []
        for s in train:
            x = getx(feats[s])
            if x is None or feats[s]['gold_med'] is None:
                continue
            Xs.append(x.ravel()); Ys.append(feats[s]['gold_med'].ravel())
        if len(Xs) < 10:
            print(f"{name:22s} 训练样本不足({len(Xs)})")
            continue
        W, bx, by, lam = fit_ridge(np.stack(Xs), np.stack(Ys))
        per_lead = {l: [] for l in LEADS12}
        rmse, nfb, nskip = [], 0, 0
        for s in sorted(test_set):
            f = feats[s]
            x = getx(f)
            if x is None:
                nskip += 1  # 该被试无此输入设备,不计入该任务均值
                continue
            if f['gold_med'] is None:
                pred = mean_target; nfb += 1  # 有输入但特征失败 → 训练均值兜底
            else:
                pred = apply_ridge(W, bx, by, x.ravel()).reshape(12, PHASE_PTS)
            out = stamp(pred, f['grid'], 60000)
            gsig = np.load(PROC / f'{s}.npz')['gold12']
            for l in SCORED:
                per_lead[l].append(signal_metrics(out[LEADS12.index(l)], gsig[LEADS12.index(l)])['correlation'])
            rmse.append(float(np.sqrt(np.mean([
                (out[LEADS12.index(l)] - gsig[LEADS12.index(l)]) ** 2 for l in VLEADS]))))
        m11 = float(np.mean([np.mean(per_lead[l]) for l in SCORED]))
        results[name] = {'mean_r_11': m11,
                         'per_lead': {l: float(np.mean(per_lead[l])) for l in LEADS12},
                         'v_rmse_uv': float(np.mean(rmse)), 'lam': lam,
                         'n_fallback': nfb, 'n_skip_nodevice': nskip, 'n_eval': len(rmse)}
        print(f"{name:22s} {m11:9.4f} {np.mean(rmse):9.1f} {len(rmse):7d} {nskip:7d} {nfb:5d}")

    # 上限:金标准自身中位拍 stamp(oracle 形态 + 真实网格)
    per_lead = {l: [] for l in LEADS12}
    rmse = []
    for s in sorted(test_set):
        f = feats[s]
        if f['gold_med'] is None:
            continue
        out = stamp(f['gold_med'], f['grid'], 60000)
        gsig = np.load(PROC / f'{s}.npz')['gold12']
        for l in SCORED:
            per_lead[l].append(signal_metrics(out[LEADS12.index(l)], gsig[LEADS12.index(l)])['correlation'])
        rmse.append(float(np.sqrt(np.mean([(out[LEADS12.index(l)] - gsig[LEADS12.index(l)]) ** 2 for l in VLEADS]))))
    m11 = float(np.mean([np.mean(per_lead[l]) for l in SCORED]))
    results['ceiling_gold_median'] = {'mean_r_11': m11,
                                      'per_lead': {l: float(np.mean(per_lead[l])) for l in LEADS12},
                                      'v_rmse_uv': float(np.mean(rmse))}
    print(f"{'ceiling_gold_median':22s} {m11:9.4f} {np.mean(rmse):9.1f}   (形态学上限:中位拍+真实网格)")

    out = ROOT / 'experiments' / 'results'
    out.mkdir(exist_ok=True)
    (out / 'baselines_linear.json').write_text(json.dumps(results, indent=1, ensure_ascii=False))
    (out / 'baselines_linear_split.json').write_text(json.dumps(
        {'test': sorted(test_set), 'train': train}, indent=1))
    print(f"\n已保存 {out/'baselines_linear.json'} 与划分文件")


if __name__ == '__main__':
    main()
