# -*- coding: utf-8 -*-
"""补充实验:3D vs 4D 瓶颈对比(PTB-XL)。

1. pca_global 在 rank=3/4/5 的表现(可学习矩阵 + 更高维)
2. oracle SVD rank3 vs rank4 逐导联增益分布
3. PCA 前 4 分量的物理解读:载荷模式、与 inverse-Dower VCG 轴的对齐、
   第 4 分量时间波形与各导联残差的关系
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from vcg_rank3_ptbxl import (LEADS, SCORED, VLEADS, DOWER_INV, DOWER_COLS,
                             load_split, pearson_r)

def fit_pca_k(train, k):
    X = np.concatenate(train, axis=1)
    mu = X.mean(axis=1, keepdims=True)
    w, V = np.linalg.eigh(np.cov(X - mu))
    order = np.argsort(w)[::-1]
    B = V[:, order[:k]].T                     # (k, 12)
    return mu, B

def pca_recon(x, mu, B):
    return (B.T @ (B @ (x - mu))) + mu

def svd_rank(x, k):
    mu = x.mean(axis=1, keepdims=True)
    U, S, Vt = np.linalg.svd(x - mu, full_matrices=False)
    return (U[:, :k] * S[:k]) @ Vt[:k] + mu

def eval_recon(test, fn):
    per_lead = {l: [] for l in LEADS}
    rmse = []
    for x in test:
        xh = fn(x)
        for l in LEADS:
            per_lead[l].append(pearson_r(xh[LEADS.index(l)], x[LEADS.index(l)]))
        rmse.append(float(np.sqrt(np.mean([(xh[LEADS.index(l)] - x[LEADS.index(l)])**2 for l in VLEADS]))))
    return {l: float(np.mean(v)) for l, v in per_lead.items()}, float(np.mean(rmse))

def main():
    train, test = load_split()

    print("== 全局可学习矩阵(PCA)不同 rank ==")
    print(f"{'rank':>4s} {'11导联均值r':>10s} {'V1-6 RMSE(μV)':>12s}")
    for k in (3, 4, 5):
        mu, B = fit_pca_k(train, k)
        pl, rm = eval_recon(test, lambda x, mu=mu, B=B: pca_recon(x, mu, B))
        m11 = float(np.mean([pl[l] for l in SCORED]))
        print(f"{k:4d} {m11:10.4f} {rm:12.1f}")

    print("\n== oracle SVD rank3 vs rank4 逐导联 r ==")
    p3, r3 = eval_recon(test, lambda x: svd_rank(x, 3))
    p4, r4 = eval_recon(test, lambda x: svd_rank(x, 4))
    print(f"{'lead':>5s} {'rank3':>7s} {'rank4':>7s} {'增益':>7s}")
    for l in LEADS:
        print(f"{l:>5s} {p3[l]:7.3f} {p4[l]:7.3f} {p4[l]-p3[l]:+7.3f}")
    print(f"{'11均值':>5s} {np.mean([p3[l] for l in SCORED]):7.4f} "
          f"{np.mean([p4[l] for l in SCORED]):7.4f}")
    print(f"V1-6 RMSE: rank3 {r3:.1f} → rank4 {r4:.1f} μV")

    # ---- 第 4 分量是什么 ----
    mu, B4 = fit_pca_k(train, 4)
    var = (np.linalg.svd(B4 @ (np.concatenate(train, axis=1) - mu), compute_uv=False) ** 2)
    Xall = np.concatenate(train, axis=1) - mu
    cov_all = (Xall @ Xall.T) / Xall.shape[1]
    w_all, _ = np.linalg.eigh(cov_all)
    w_all = w_all[::-1]
    explained = w_all / w_all.sum()

    print("\n== PCA 分量载荷(前4分量 × 12导联)==")
    print(f"{'lead':>5s} " + ' '.join(f"{'PC'+str(i+1):>7s}" for i in range(4)) + f" {'方差占比':>8s}")
    for j, l in enumerate(LEADS):
        print(f"{l:>5s} " + ' '.join(f"{B4[i, j]:7.3f}" for i in range(4)) + f" {explained[:4].sum()*100 if j==0 else 0:8.1f}")
    print("各分量方差占比: " + ' '.join(f"PC{i+1}={explained[i]*100:.1f}%" for i in range(4)))

    # PC1-3 与 inverse-Dower VCG 轴对齐度(逐记录相关)
    from itertools import permutations
    x = test[0]
    s_pca = B4 @ (x - mu)
    vcg = DOWER_INV @ x[[LEADS.index(l) for l in DOWER_COLS]]
    C = np.corrcoef(np.vstack([s_pca[:3], vcg]))
    print("\nPC1-3 与 Dower VCG(x,y,z) 的相关矩阵:")
    print(np.round(C[:3, 3:], 2))

    # 第 4 分量时间行为:与 rank3 残差的相关,逐导联
    print("\n== PC4 与 rank-3 残差(e_i = x_i − recon3)的逐导联相关(均值 over test)==")
    cors = {l: [] for l in LEADS}
    for x in test[:200]:
        s = B4 @ (x - mu)
        xr3 = B4[:3].T @ s[:3] + mu
        resid = x - xr3
        for j, l in enumerate(LEADS):
            c = pearson_r(s[3] * B4[3, j], resid[j])
            cors[l].append(c if not np.isnan(c) else 0.0)
    print(' '.join(f"{l}:{np.mean(cors[l]):+.2f}" for l in LEADS))

    # 示例图:某测试记录 PC4 波形 + V1 残差
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x = test[0]
    s = B4 @ (x - mu)
    xr3 = B4[:3].T @ s[:3] + mu
    t = np.arange(2500) / 500
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(t, x[LEADS.index('V1'), :2500], 'k-', lw=1)
    axes[0].set_ylabel('V1 orig (uV)')
    axes[1].plot(t, (x - xr3)[LEADS.index('V1'), :2500], 'r-', lw=0.9)
    axes[1].set_ylabel('V1 resid after rank3 (uV)')
    axes[2].plot(t, s[3, :2500] * B4[3, LEADS.index('V1')], 'b-', lw=0.9)
    axes[2].set_ylabel('PC4 contribution to V1 (uV)')
    axes[2].set_xlabel('time (s)')
    for a in axes: a.grid(alpha=0.3)
    fig.suptitle('What does the 4th component capture? (PTB-XL record, first 5 s)')
    fig.tight_layout()
    out = Path(__file__).parent / 'results'
    fig.savefig(out / 'vcg_rank4_pc4.png', dpi=130)
    print(f"\n已保存 {out/'vcg_rank4_pc4.png'}")

if __name__ == '__main__':
    main()
