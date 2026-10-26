# -*- coding: utf-8 -*-
"""拍级形态学:RR 相位归一化的中位拍提取,以及在目标 R 网格上的 stamping。

跨记录对齐的唯一正确途径(两次独立记录无逐拍对应):
  1) 从输入记录提取各导联的"典型拍形态"(RR 相位归一化后取中位);
  2) 用金标准的 R 波网格(d12-I 输入可得)决定输出节拍;
  3) 把典型拍按每个 RR 间期拉伸后依次拼接(stamp)。
"""
import numpy as np

PHASE_PTS = 200  # 每拍的相位网格点数(ridge 特征也用此分辨率)


def median_beats(sig, peaks, p=PHASE_PTS, min_beats=8):
    """sig(L,N) + peaks(M,) → (L,p) RR 相位归一化中位拍。相位 0 = R 波。"""
    x = np.asarray(sig, dtype=np.float64)
    x = x[None, :] if x.ndim == 1 else x
    pk = np.asarray(peaks, dtype=int)
    segs = []
    for k in range(len(pk) - 1):
        a, b = pk[k], pk[k + 1]
        if b - a < 60:  # <120 ms 的间期视为误检
            continue
        seg = x[:, a:b]
        segs.append(np.stack([np.interp(np.linspace(0, b - a - 1, p),
                                        np.arange(b - a), row) for row in seg], 0))
    if len(segs) < min_beats:
        return None
    return np.median(np.stack(segs, 0), 0)  # (L, p)


def stamp(median, peaks, n_out, p=PHASE_PTS):
    """把 (L,p) 中位拍按 peaks 网格拉伸拼接成 (L,n_out)。首拍前补 0。"""
    m = np.asarray(median, dtype=np.float64)
    m = m[None, :] if m.ndim == 1 else m
    pk = np.asarray(peaks, dtype=int)
    out = np.zeros((m.shape[0], n_out), dtype=np.float32)
    if len(pk) < 2:
        return out
    edges = list(pk) + [min(n_out, pk[-1] + max(1, int(np.median(np.diff(pk)))))]
    for k in range(len(pk)):
        a = 0 if k == 0 else pk[k]
        b = edges[k + 1]
        if b <= a or a >= n_out:
            continue
        b = min(b, n_out)
        out[:, a:b] = np.stack(
            [np.interp(np.linspace(0, p - 1, b - a), np.arange(p), row) for row in m], 0)
    return out
