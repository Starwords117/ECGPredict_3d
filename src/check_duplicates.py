# -*- coding: utf-8 -*-
"""重复入组检查:画像碰撞对的信号相似度 vs 随机跨被试背景分布。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from synth import median_beats

PROC = HERE.parent / 'data' / 'processed'


def med_II(sid):
    z = np.load(PROC / f'{sid}.npz')
    mb = median_beats(z['gold12'][1], z['rpk_gold_II'])
    return mb.ravel() / np.linalg.norm(mb) if mb is not None else None


def main():
    pairs = [('HNU11025', 'HNU11088'), ('HNU11198', 'HNU11180'), ('HNU11165', 'HNU11197'),
             ('HNU11008', 'HNU11016'), ('HNU11117', 'HNU11116')]
    sids = sorted({s for p in pairs for s in p})
    rng = np.random.default_rng(0)
    extra = [s for s in rng.choice([f.stem for f in PROC.glob('HNU*.npz')], 30, replace=False)
             if s not in sids]
    bank = {}
    for s in sids + list(extra):
        m = med_II(s)
        if m is not None:
            bank[s] = m

    print("== 疑似同画像对的信号相似度(II 中位波)==")
    pair_sets = [set(p) for p in pairs]
    for a, b in pairs:
        if a in bank and b in bank:
            n = min(len(bank[a]), len(bank[b]))
            print(f"  {a} <-> {b}: r = {float(bank[a][:n] @ bank[b][:n]):.4f}")

    ss = sorted(bank)
    keys, rs = [], []
    for i in range(len(ss)):
        for j in range(i + 1, len(ss)):
            if set((ss[i], ss[j])) in pair_sets:
                continue
            n = min(len(bank[ss[i]]), len(bank[ss[j]]))
            keys.append((ss[i], ss[j]))
            rs.append(float(bank[ss[i]][:n] @ bank[ss[j]][:n]))
    rs = np.array(rs)
    k = keys[int(np.argmax(rs))]
    print("\n== 背景分布(随机跨被试对)==")
    print(f"对数 {len(rs)}: 中位 {np.median(rs):.3f} | p95 {np.percentile(rs, 95):.3f} "
          f"| max {rs.max():.4f} ({k[0]} <-> {k[1]})")
    print("参照:同一被试 d6<->d12 中位波相关 ≈ 0.996(同人两次记录的量级)")


if __name__ == '__main__':
    main()
