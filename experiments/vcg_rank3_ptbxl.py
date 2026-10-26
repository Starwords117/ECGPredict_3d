# -*- coding: utf-8 -*-
"""先导实验:12 导联 → 3D 向量 → 12 导联 的还原上限(PTB-XL)。

问题:3 维 VCG 瓶颈最多能保留多少 12 导联信息?
方法(四种 12→3→12 途径):
  dower_fixed : 经典 inverse Dower(固定系数)+ 伪逆回投,肢体导联代数合成,零学习
  dower_ls    : inverse Dower 取 s(t) + 最小二乘拟合前向矩阵 A(固定 B、学习 A)
  pca_global  : 训练集全局 PCA(学习 B 与 A,即"可学习 Dower"的线性版)
  svd_record  : 逐记录 SVD 截断 rank-3(oracle 上限,任何 3 维表示都超不过它)

指标(与赛题评测对齐):
  - 逐导联整段 Pearson r(10 s 全记录),对 11 个计分导联(去 I)取均值
  - V1–V6 RMSE(μV)
  - 前 3 奇异值能量占比

数据:PTB-XL records500,train 取 strat_fold<=8 抽样,test 取 fold 10 抽样,被试不交叉。
预处理:0.5–40 Hz 零相位带通(与数据审计一致),μV。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy import signal

PTBXL = Path('/mnt/ssd/datasets/ptb-xl-ecg')
LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
SCORED = [l for l in LEADS if l != 'I']
VLEADS = ['V1', 'V2', 'V3', 'V4', 'V5', 'V6']
N_TRAIN, N_TEST = 4000, 600
SEED = 0

# inverse Dower(Jaros et al. 2019 Sensors Table 1;行 X/Y/Z,列 [V1..V6, I, II])
DOWER_INV = np.array([
    [-0.172, -0.074, 0.122, 0.231, 0.239, 0.194, 0.156, -0.010],
    [0.057, -0.019, -0.106, -0.022, 0.041, 0.048, -0.227, 0.887],
    [-0.229, -0.310, -0.246, -0.063, 0.055, 0.108, 0.022, 0.102],
])
DOWER_COLS = ['V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'I', 'II']


def load_split(n_train=N_TRAIN, n_test=N_TEST):
    db = pd.read_csv(PTBXL / 'ptbxl_database.csv')
    rng = np.random.default_rng(SEED)
    tr = db[db.strat_fold <= 8].sample(n_train, random_state=SEED)
    te = db[db.strat_fold == 10].sample(n_test, random_state=SEED + 1)
    def load(df):
        out = []
        for fn in df.filename_hr:
            try:
                rec = wfdb.rdrecord(str(PTBXL / fn))
                sig = rec.p_signal.T  # (12, T) mV
                # PTB-XL 导联名为大写 AVR/AVL/AVF,统一按名重排到 LEADS 顺序
                canon = {n.upper(): n for n in LEADS}
                names = [canon.get(n.upper(), n.upper()) for n in rec.sig_name]
                if names != LEADS:
                    idx = [names.index(l) for l in LEADS]
                    sig = sig[idx]
                out.append(to_uv_bandpass(sig, rec.fs))
            except Exception:
                continue
        return out
    return load(tr), load(te)


def to_uv_bandpass(sig_mv, fs):
    sos = signal.butter(4, [0.5, 40], btype='band', fs=fs, output='sos')
    x = signal.sosfiltfilt(sos, sig_mv, axis=-1).astype(np.float32)
    return x * 1000.0  # → μV


def fit_pca(train):
    X = np.concatenate(train, axis=1)          # (12, M)
    mu = X.mean(axis=1, keepdims=True)
    C = np.cov(X - mu)
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    B = V[:, order[:3]].T                      # (3, 12),行正交
    return mu, B


def fit_dower_ls(train):
    """s = DOWER_INV·x8;解 min ||X12 − (A·s + b)||²。"""
    S = np.concatenate([DOWER_INV @ x[[LEADS.index(l) for l in DOWER_COLS]] for x in train], axis=1)  # (3, M)
    X = np.concatenate(train, axis=1)          # (12, M)
    A, res, _, _ = np.linalg.lstsq(np.vstack([S, np.ones((1, S.shape[1]))]).T, X.T, rcond=None)
    return A[:3].T, A[3]                       # A:(12,3), b:(12,)


def recon_pca(x, mu, B):
    return (B.T @ (B @ (x - mu))) + mu


def recon_dower_ls(x, A, b):
    s = DOWER_INV @ x[[LEADS.index(l) for l in DOWER_COLS]]
    return A @ s + b[:, None]


def recon_dower_fixed(x):
    s = DOWER_INV @ x[[LEADS.index(l) for l in DOWER_COLS]]
    x8 = np.linalg.pinv(DOWER_INV) @ s         # [V1..V6, I, II]
    out = np.zeros_like(x)
    for k, l in enumerate(DOWER_COLS):
        out[LEADS.index(l)] = x8[k]
    i, ii = x8[6], x8[7]
    out[LEADS.index('III')] = ii - i
    out[LEADS.index('aVR')] = -(i + ii) / 2
    out[LEADS.index('aVL')] = i - ii / 2
    out[LEADS.index('aVF')] = ii - i / 2
    return out


def recon_svd_record(x):
    mu = x.mean(axis=1, keepdims=True)
    U, S, Vt = np.linalg.svd(x - mu, full_matrices=False)
    Xr = (U[:, :3] * S[:3]) @ Vt[:3] + mu
    energy3 = (S[:3] ** 2).sum() / (S ** 2).sum()
    return Xr, energy3


def pearson_r(a, b):
    a = a - a.mean(); b = b - b.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 0.0 if na == 0 or nb == 0 else float(a @ b / (na * nb))


def main():
    print('加载 PTB-XL …', file=sys.stderr)
    train, test = load_split()
    print(f'train={len(train)} test={len(test)}', file=sys.stderr)

    mu, B = fit_pca(train)
    A_dls, b_dls = fit_dower_ls(train)

    methods = {
        'dower_fixed': lambda x: recon_dower_fixed(x),
        'dower_ls': lambda x: recon_dower_ls(x, A_dls, b_dls),
        'pca_global': lambda x: recon_pca(x, mu, B),
        'svd_record': lambda x: recon_svd_record(x)[0],
    }
    acc = {m: {l: [] for l in LEADS} for m in methods}
    acc_rmse = {m: [] for m in methods}
    energy = []
    for x in test:
        e = recon_svd_record(x)[1]
        energy.append(e)
        for name, fn in methods.items():
            xh = fn(x)
            for k, l in enumerate(LEADS):
                acc[name][l].append(pearson_r(xh[k], x[k]))
            acc_rmse[name].append(float(np.sqrt(np.mean(
                [(xh[LEADS.index(l)] - x[LEADS.index(l)]) ** 2 for l in VLEADS]))))

    report = {'n_train': len(train), 'n_test': len(test), 'energy_top3_mean': float(np.mean(energy)),
              'per_lead_r': {}, 'scored11_mean_r': {}, 'v_rmse_uv': {}}
    print(f"\n前3奇异值能量占比: 均值 {np.mean(energy)*100:.1f}%  (中位 {np.median(energy)*100:.1f}%)\n")
    hdr = f"{'method':12s} " + ' '.join(f"{l:>6s}" for l in LEADS) + f" {'11导联均值':>9s} {'V1-6 RMSE':>10s}"
    print(hdr)
    for name in methods:
        report['per_lead_r'][name] = {l: float(np.mean(acc[name][l])) for l in LEADS}
        m11 = float(np.mean([np.mean(acc[name][l]) for l in SCORED]))
        report['scored11_mean_r'][name] = m11
        report['v_rmse_uv'][name] = float(np.mean(acc_rmse[name]))
        row = f"{name:12s} " + ' '.join(f"{np.mean(acc[name][l]):6.3f}" for l in LEADS)
        print(row + f" {m11:9.4f} {np.mean(acc_rmse[name]):10.1f}")

    out = Path(__file__).parent / 'results'
    out.mkdir(exist_ok=True)
    (out / 'vcg_rank3_ptbxl.json').write_text(json.dumps(report, indent=1))
    print(f"\n已保存 {out / 'vcg_rank3_ptbxl.json'}")

    # 示例图:原始 vs 逐记录SVD/全局PCA 重建(一条测试记录,2 秒)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x = test[0]
    xs = recon_svd_record(x)[0]
    xp = recon_pca(x, mu, B)
    fig, axes = plt.subplots(4, 1, figsize=(10, 7), sharex=True)
    for ax, l in zip(axes, ['I', 'II', 'V1', 'V2']):
        k = LEADS.index(l)
        t = np.arange(1000) / 500
        ax.plot(t, x[k, :1000], 'k-', lw=1, label='original')
        ax.plot(t, xs[k, :1000], 'r-', lw=0.8, alpha=0.8, label='SVD rank-3 (oracle)')
        ax.plot(t, xp[k, :1000], 'b-', lw=0.8, alpha=0.8, label='PCA global')
        ax.set_ylabel(f'{l} (uV)')
        ax.grid(alpha=0.3)
    axes[0].legend(loc='upper right', fontsize=8)
    axes[-1].set_xlabel('time (s)')
    fig.suptitle('12-lead -> 3D -> 12-lead reconstruction (PTB-XL, first 2 s)')
    fig.tight_layout()
    fig.savefig(out / 'vcg_rank3_example.png', dpi=130)
    print(f"已保存示例图 {out / 'vcg_rank3_example.png'}")


if __name__ == '__main__':
    main()
