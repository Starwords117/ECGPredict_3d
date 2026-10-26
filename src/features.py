# -*- coding: utf-8 -*-
"""被试级形态特征(方案A快版):从输入设备原生信号提取,常量通道拼入模型。

16 维 = 锚点块4(d12-I 的 R振幅/QRS宽/T-R比/平均RR)
      + 手表块4(同构,gen1 专用)
      + 设备块8(轴角sin/cos、R振幅I/II、QRS宽II、T-R比II、平均RR、RR标准差)
全部手工定标到 O(0.01~2);来源缺失 → 该块全零(零即"缺失"语义,无需 norm 文件)。
"""
import numpy as np

FEAT_DIM = 16
_SCALE = np.array([1 / 1000.0, 1 / 500.0, 1, 1 / 500.0] * 2
                  + [1, 1, 1 / 1000.0, 1 / 1000.0, 1 / 500.0, 1, 1 / 500.0, 1 / 500.0], np.float32)


def _r_amp(sig, peaks, half=30):
    a = [np.abs(sig[p - half:p + half]).max() for p in peaks
         if half < p < len(sig) - half]
    return float(np.median(a)) if len(a) >= 5 else 0.0


def _qrs_width(sig, peaks, r_amp):
    if r_amp <= 0:
        return 0.0
    w = []
    thr = 0.25 * r_amp
    for p in peaks:
        if p < 80 or p > len(sig) - 160:
            continue
        idx = np.where(np.abs(sig[p - 80:p + 160]) > thr)[0]
        if len(idx):
            w.append(idx[-1] - idx[0])
    return float(np.median(w)) if len(w) >= 5 else 0.0


def _t_ratio(sig, peaks, r_amp):
    if r_amp <= 0:
        return 0.0
    out = []
    for k in range(len(peaks) - 1):
        a, nxt = int(peaks[k]), int(peaks[k + 1])
        lo, hi = a + 100, min(a + int(0.6 * (nxt - a)), a + 400)
        if hi - lo < 30:
            continue
        out.append(float(np.abs(sig[lo:hi]).max()) / r_amp)
    return float(np.median(out)) if len(out) >= 5 else 0.0


def _rr_stats(peaks):
    if len(peaks) < 6:
        return 0.0, 0.0
    rr = np.diff(peaks).astype(np.float64)
    return float(rr.mean()), float(rr.std())


def _block_I(sig, peaks):
    """单导联块(4 维):R振幅、QRS宽、T/R、平均RR。"""
    if sig is None or len(sig) < 500 or len(peaks) < 5:
        return np.zeros(4, np.float32)
    r = _r_amp(sig, peaks)
    w = _qrs_width(sig, peaks, r)
    tr = _t_ratio(sig, peaks, r)
    mrr, _ = _rr_stats(peaks)
    return np.array([r, w, tr, mrr], np.float32)


def _qrs_axis(sigI, sigII, peaks):
    """额面轴角 atan2(A_II, A_I) 的 sin/cos。"""
    def area(s):
        v = [s[p - 40:p + 40].sum() for p in peaks[5:-5] if 40 < p < len(s) - 40]
        return float(np.mean(v)) if len(v) >= 5 else 0.0
    aI, aII = area(sigI), area(sigII)
    if aI == 0 and aII == 0:
        return 0.0, 0.0
    ang = np.arctan2(aII, aI)
    return float(np.sin(ang)), float(np.cos(ang))


def _block_dev(sigI, sigII, peaks):
    """双导联设备块(8 维)。"""
    if sigI is None or sigII is None or len(peaks) < 10:
        return np.zeros(8, np.float32)
    sa, ca = _qrs_axis(sigI, sigII, peaks)
    rI = _r_amp(sigI, peaks)
    rII = _r_amp(sigII, peaks)
    wII = _qrs_width(sigII, peaks, rII)
    trII = _t_ratio(sigII, peaks, rII)
    mrr, srr = _rr_stats(peaks)
    return np.array([sa, ca, rI, rII, wII, trII, mrr, srr], np.float32)


def subject_features(z):
    """从已加载 npz(dict-like)提取 {task: (16,) 原始特征}。"""
    anchor = _block_I(z['gold12'][0], z['rpk_gold_I'])
    watch = (_block_I(z['watch_native'], z['rpk_watch'])
             if z['watch_native'].size else np.zeros(4, np.float32))
    d6 = _block_dev(z['d6_native'][0], z['d6_native'][1], z['rpk_d6'])
    scale = (_block_dev(z['scale_native'][0], z['scale_native'][1], z['rpk_scale'])
             if z['scale_native'].size else np.zeros(8, np.float32))

    def task_vec(anchor_b, watch_b, dev_b):
        v = np.zeros(FEAT_DIM, np.float32)
        v[0:4] = anchor_b
        v[4:8] = watch_b
        v[8:16] = dev_b
        return v * _SCALE

    return {'gen1': task_vec(anchor, watch, np.zeros(8, np.float32)),
            'gen6_d6': task_vec(anchor, np.zeros(4, np.float32), d6),
            'gen6_scale': task_vec(anchor, np.zeros(4, np.float32), scale)}
