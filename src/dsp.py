# -*- coding: utf-8 -*-
"""DSP:官方口径预处理、R 波检测、逐拍时间 warp。

预处理镜像官方 preprocess.py:100 Hz 四阶零相位低通 → 减 0.3 Hz 基线 →
抗混叠降采样到 500 Hz。适用于任意导联数的 (L, N) 数组。
"""
import numpy as np
from scipy import signal

try:
    from synth import median_beats  # 形态学交叉验证用(循环导入安全:仅函数内调用)
except ImportError:
    def median_beats(*a, **k):
        raise ImportError('synth.median_beats 未可用')

FS_OUT = 500


def official_preprocess(raw, fs):
    """(L, N) 任意导联数 → (L, ceil(N*500/fs)),μV 口径不变。"""
    x = np.asarray(raw, dtype=np.float64)
    pad = min(round(fs * 10), x.shape[1] - 2)
    filtered = signal.sosfiltfilt(
        signal.butter(4, 100., 'lowpass', fs=fs, output='sos'), x, axis=-1, padlen=pad)
    baseline = signal.sosfiltfilt(
        signal.butter(2, .3, 'lowpass', fs=fs, output='sos'), filtered, axis=-1, padlen=pad)
    g = np.gcd(int(fs), FS_OUT)
    up, down = FS_OUT // g, fs // g
    return signal.resample_poly(filtered - baseline, up, down, axis=-1,
                                window=('kaiser', 5.0), padtype='line').astype(np.float32)


def detect_rpeaks(sig, fs=FS_OUT, min_peaks=5):
    """带通 + 归一化阈值 R 波检测。失败返回空数组。"""
    x = np.asarray(sig, dtype=np.float64)
    sos = signal.butter(3, [1.0, 40.0], 'bandpass', fs=fs, output='sos')
    f = signal.sosfiltfilt(sos, x)
    p99 = np.percentile(np.abs(f), 99)
    if p99 < 1e-3:
        return np.array([], dtype=int)
    for height, prom in ((0.5, 0.35), (0.35, 0.2), (0.2, 0.1)):
        norm = f / p99
        peaks, _ = signal.find_peaks(norm, height=height, prominence=prom,
                                     distance=int(0.4 * fs))
        if len(peaks) >= min_peaks:
            return peaks
    return np.array([], dtype=int)


def _rr_regularity(peaks, fs=FS_OUT):
    """RR 规整度:中位绝对偏差 / 中位 RR。越小越规整;不合格返回 inf。"""
    if len(peaks) < 10:
        return np.inf
    rr = np.diff(peaks).astype(np.float64)
    med = np.median(rr)
    if not (0.3 * fs <= med <= 2.0 * fs):  # 心率 30~200 bpm
        return np.inf
    return float(np.median(np.abs(rr - med)) / (med + 1e-9))


def select_grid(candidates, ref_sig2d=None, dev_med=None, fs=FS_OUT):
    """多候选 R 波选优:规则度 + 形态学交叉验证。

    dev_med:设备导联(如 d6 II)的 R 波锚定中位拍(1D)。候选网格若抓到
    T 波序列,规则度无法排除(同样周期),但其中位拍与设备 QRS-T 中位拍
    相关性极低 —— 以形态相关性否决(11001/11002 双案例教训)。
    """
    best, best_score = None, np.inf
    for pk in candidates:
        s = _rr_regularity(pk, fs)
        morph = 0.0
        if ref_sig2d is not None and dev_med is not None and len(pk) >= 10:
            try:
                mc = median_beats(ref_sig2d, pk)
                if mc is not None and mc.shape[0] >= 1:
                    a = mc[1] if mc.shape[0] > 1 else mc[0]
                    d = dev_med
                    m = min(len(a), len(d))
                    if m >= 50:
                        c = np.corrcoef(a[:m], d[:m])[0, 1]
                        morph = 0.0 if np.isnan(c) else max(0.0, c)
            except Exception:
                morph = 0.0
        score = (1.0 - morph) + s
        if score < best_score:
            best, best_score = np.asarray(pk, dtype=int), score
    return best if best is not None else np.array([], dtype=int)


def detect_rpeaks_pt(sig, fs=FS_OUT):
    """Pan-Tompkins 式 R 波检测:5–15Hz 带通 → 平方 → 120ms 滑动积分。
    对低振幅导联稳健(QRS 能量主导,T 波被平方步压制),与振幅阈值法互补。"""
    x = np.asarray(sig, dtype=np.float64)
    sos = signal.butter(3, [5.0, 15.0], 'bandpass', fs=fs, output='sos')
    f = signal.sosfiltfilt(sos, x)
    sq = np.gradient(f) ** 2
    win = max(1, int(0.12 * fs) | 1)
    ma = np.convolve(sq, np.ones(win) / win, mode='same')
    thr = 0.25 * np.percentile(ma, 95)
    if thr <= 0:
        return np.array([], dtype=int)
    pk, _ = signal.find_peaks(ma, height=thr, distance=int(0.4 * fs))
    return pk


def detect_rpeaks_multi(sig, fs=FS_OUT):
    """对同一信号跑多类检测器(振幅阈值多组 + Pan-Tompkins),返回规则性最优的一组。"""
    x = np.asarray(sig, dtype=np.float64)
    sos = signal.butter(3, [1.0, 40.0], 'bandpass', fs=fs, output='sos')
    f = signal.sosfiltfilt(sos, x)
    p99 = np.percentile(np.abs(f), 99)
    cands = []
    if p99 >= 1e-3:
        norm = f / p99
        for height, prom in ((0.5, 0.35), (0.35, 0.2), (0.2, 0.1), (0.1, 0.05)):
            pk, _ = signal.find_peaks(norm, height=height, prominence=prom,
                                      distance=int(0.4 * fs))
            cands.append(pk)
    cands.append(detect_rpeaks_pt(x, fs))
    best, best_score = None, np.inf
    for pk in cands:
        s = _rr_regularity(pk, fs)
        if s < best_score:
            best, best_score = pk, s
    return best if best is not None else np.array([], dtype=int)


def beat_warp(sig_in, pk_in, pk_tgt, n_out, fs=FS_OUT):
    """把 sig_in(..., N) 末轴时间逐拍重采样到目标时间轴(以 R 波对为锚)。

    pk_in/pk_tgt:两信号的 R 波位置;拍数不要求相等(拍序号线性匹配,
    应对两次记录的心率差)。所有前导维度共用同一时间映射。返回 (warped, 方法标志)。
    """
    arr = np.asarray(sig_in, dtype=np.float64)
    was_1d = arr.ndim == 1
    x = arr[None, :] if was_1d else arr.reshape(-1, arr.shape[-1])
    if len(pk_in) < 2 or len(pk_tgt) < 2:
        # 退化:拍信息不足,直接线性重采样(标记 identity,由上层记录质量标志)
        warped = np.stack([np.interp(np.arange(n_out), np.arange(row.size), row)
                           for row in x], 0)
    else:
        tgt_pos = np.interp(np.arange(len(pk_in)),
                            [0, len(pk_in) - 1],
                            [float(pk_tgt[0]), float(pk_tgt[-1])])
        t_tgt_of_in = np.interp(np.arange(x.shape[1]), pk_in, tgt_pos)
        t_tgt = np.arange(n_out)
        warped = np.stack([np.interp(t_tgt, t_tgt_of_in, row) for row in x], 0)
    out = warped[0] if was_1d else warped.reshape(*arr.shape[:-1], n_out)
    return out.astype(np.float32), ('beats' if len(pk_in) >= 2 and len(pk_tgt) >= 2 else 'identity')


def pearson_r(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    a = a - a.mean(); b = b - b.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 0.0 if na == 0 or nb == 0 else float(a @ b / (na * nb))


def robust_grid(sig2d, fs=FS_OUT, dev_med=None):
    """统一稳健 R 网格:对 sig2d 的前两路(通常为 I/II)分别跑多检测器,
    候选池经形态学交叉验证(dev_med 设备中位拍)与规则度选优。
    训练与推理必须调用同一函数,保证网格约定一致。"""
    cands = []
    for ch in range(min(2, sig2d.shape[0])):
        x = np.asarray(sig2d[ch], dtype=np.float64)
        cands.append(detect_rpeaks_multi(x, fs))
        cands.append(detect_rpeaks_pt(x, fs))
    cands = [c for c in cands if c is not None and len(c) >= 10]
    if not cands:
        return np.array([], dtype=int)
    return select_grid(cands, ref_sig2d=sig2d, dev_med=dev_med, fs=fs)
