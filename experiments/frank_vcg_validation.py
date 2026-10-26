# -*- coding: utf-8 -*-
"""先导实验:inverse-Dower 合成 VCG vs 真实 Frank VCG(PTB Diagnostic,549 条)。

验证目的:量化"固定 Dower 矩阵对真实心电向量的近似程度",为 rank-3 实验
(PTB-XL)的物理结论提供真值标尺:
  - z 轴(前后)最弱 ↔ rank-3 实验中 V1/V2 是短板(同一物理瓶颈独立印证)
  - 三维子空间主角度大 ↔ 可学习矩阵优于固定 Dower 的原因

数据:/home/starwords/batch3/ptb-diagnostic-ecg-database-1.0.0(12 导联 + Frank xyz @1000Hz)
inverse Dower 系数:Jaros et al. 2019 Sensors Table 1(列序 V1..V6, I, II)。
"""
import json
import sys
from pathlib import Path

import numpy as np
import wfdb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ROOT = Path('/home/starwords/batch3/ptb-diagnostic-ecg-database-1.0.0')
OUT = HERE.parent / 'experiments' / 'results'

DOWER_INV = np.array([  # 行 x/y/z,列 [V1,V2,V3,V4,V5,V6,I,II]
    [-0.172, -0.074, 0.122, 0.231, 0.239, 0.194, 0.156, -0.010],
    [0.057, -0.019, -0.106, -0.022, 0.041, 0.048, -0.227, 0.887],
    [-0.229, -0.310, -0.246, -0.063, 0.055, 0.108, 0.022, 0.102]])
NEED = ['i', 'ii', 'v1', 'v2', 'v3', 'v4', 'v5', 'v6', 'vx', 'vy', 'vz']


def main():
    heas = sorted(ROOT.rglob('*.hea'))
    per_axis = {'x': [], 'y': [], 'z': []}
    sub_angles = []
    used = 0
    for h in heas:
        try:
            r = wfdb.rdrecord(str(h.with_suffix('')))
            names = [n.lower() for n in r.sig_name]
            if not all(k in names for k in NEED):
                continue
            idx = {n: names.index(n) for n in names}
            sig = r.p_signal.T * 1000.0  # mV → μV
            cols = [idx[k] for k in ['v1', 'v2', 'v3', 'v4', 'v5', 'v6', 'i', 'ii']]
            syn = DOWER_INV @ sig[cols]
            tru = np.stack([sig[idx['vx']], sig[idx['vy']], sig[idx['vz']]])
            n = min(syn.shape[1], 5000)
            ok = True
            for k in range(3):
                a, b = syn[k][:n], tru[k][:n]
                if a.std() < 1 or b.std() < 1:
                    ok = False
                    break
                per_axis['xyz'[k]].append(float(np.corrcoef(a, b)[0, 1]))
            if ok:
                used += 1
                q1, _ = np.linalg.qr(syn[:, :n].T)
                q2, _ = np.linalg.qr(tru[:, :n].T)
                s = np.linalg.svd(q1.T @ q2, compute_uv=False)
                sub_angles.append(float(np.degrees(np.arccos(np.clip(s, -1, 1))).mean()))
        except Exception:
            continue

    report = {'n_total': len(heas), 'n_valid': used, 'per_axis': {}, 'subspace_angle_deg': {}}
    print(f"有效 {used}/{len(heas)} 条")
    for nm in ('x', 'y', 'z'):
        v = np.array(per_axis[nm])
        report['per_axis'][nm] = {'median': float(np.median(v)),
                                  'iqr': [float(np.percentile(v, 25)), float(np.percentile(v, 75))]}
        print(f"r(Dower_{nm}, Frank_{nm}): 中位 {np.median(v):.3f}  IQR "
              f"{np.percentile(v,25):.3f}~{np.percentile(v,75):.3f}")
    sa = np.array(sub_angles)
    report['subspace_angle_deg'] = {'median': float(np.median(sa)),
                                    'iqr': [float(np.percentile(sa, 25)), float(np.percentile(sa, 75))]}
    print(f"三维子空间主角度: 中位 {np.median(sa):.1f}°  IQR "
          f"{np.percentile(sa,25):.1f}~{np.percentile(sa,75):.1f}°")

    OUT.mkdir(exist_ok=True)
    (OUT / 'frank_vcg_validation.json').write_text(json.dumps(report, indent=1))
    print(f"\n已保存 {OUT / 'frank_vcg_validation.json'}")


if __name__ == '__main__':
    main()
