# -*- coding: utf-8 -*-
"""深度模型窗口数据集。

输入表示(全部在金标准时间轴上,10 s 窗 = 5000 点 @500Hz):
  12 槽位通道:按导联身份放置可用信号
     - gen1:槽位 I = d12-I(它本身就是金标准时间轴上的真实波形)
     - gen6_*:槽位 I..aVF = anchor + 设备中位拍 stamp(金标准 R 网格)
  12 掩码通道:槽位是否有信号
  1 RR 通道:金标准 R 网格的 RR 间期曲线(逐被试 z-score;测试时经 d12-I 可得)
  1 手表通道:gen1 时为手表中位拍 stamp,否则全零
输出:gold12 同窗(逐被试统一增益归一化)。
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from official_io import LEADS12, LIMB6
from synth import median_beats, stamp, PHASE_PTS
from features import subject_features, FEAT_DIM

PROC = HERE.parent / 'data' / 'processed'
WIN = 5000
N_OUT = 60000
BASE_CH = 12 + 12 + 1 + 1  # slots + mask + RR + watch
IN_CH = BASE_CH + FEAT_DIM  # + 常量形态特征
META_DIM = 4  # (age/40, height/180, weight/80, sex 0/1)

_META_INDEX = None


def meta_of(sid):
    """被试元数据向量;缺失用人群常数填充(男 135/女 47 的总体画像)。"""
    global _META_INDEX
    if _META_INDEX is None:
        import csv as _csv
        _META_INDEX = {}
        p = PROC / 'index.csv'
        if p.exists():
            with p.open(encoding='utf-8') as fh:
                for row in _csv.DictReader(fh):
                    _META_INDEX[row['subject']] = row
    row = _META_INDEX.get(sid, {})
    def f(key, default):
        try:
            return float(row[key])
        except (KeyError, TypeError, ValueError):
            return default
    age = f('ui_age', 23.0)
    height = f('ui_height', 173.0)
    weight = f('ui_weight', 67.0)
    g = row.get('ui_gender', '')
    sex = 1.0 if g == '男' else (0.0 if g == '女' else 0.5)
    return np.array([age / 40.0, height / 180.0, weight / 80.0, sex], np.float32)
LIMB_IDX = [LEADS12.index(l) for l in LIMB6]
TASKS = ('gen1', 'gen6_d6', 'gen6_scale')


def rr_channel(peaks, n=N_OUT):
    """R 网格 → RR 间期曲线(阶梯插值,z-score)。peaks 至少 3 个。"""
    if len(peaks) < 3:
        return np.zeros(n, np.float32)
    rr = np.diff(peaks).astype(np.float32)
    mid = (peaks[:-1] + peaks[1:]) / 2
    curve = np.interp(np.arange(n), mid, rr).astype(np.float32)
    s = curve.std() + 1e-6
    return ((curve - curve.mean()) / s).astype(np.float32)


class SubjectCache:
    """预加载单被试的静态张量(全部驻留内存)。"""

    def __init__(self, npz_path):
        z = np.load(npz_path)
        gold = z['gold12'].astype(np.float32)
        self.gain = float(gold.std() + 1e-6)
        self.gold = gold / self.gain
        rpk_I = z['rpk_gold_I']
        rpk_II = z['rpk_gold_II']
        # 多候选规则性选优:低振幅 I 导联可能误检(11002 案例),取 RR 更规整的一组
        from dsp import robust_grid
        from synth import median_beats as _mb
        d6ii = z['d6_native'][1] if z['d6_native'].size else None
        dev_med = None
        if d6ii is not None and len(z['rpk_d6']) >= 3:
            dm = _mb(d6ii[None, :], z['rpk_d6'])
            dev_med = dm[0] if dm is not None else None
        self.peaks = robust_grid(self.gold, dev_med=dev_med)
        self.grid = self.peaks
        self.rr = rr_channel(self.peaks)
        self.sid = npz_path.stem

        anchor = self.gold[0]  # d12-I,天然在金标准时间轴
        # 各设备中位拍 → 金标准网格 stamp
        def stamped(sig, peaks):
            if sig is None or peaks is None or len(peaks) < 3:
                return None
            med = median_beats(sig, peaks)
            return stamp(med, self.peaks, N_OUT) / self.gain if med is not None else None

        self.watch = stamped(z['watch_native'], z['rpk_watch']) if z['watch_native'].size else None
        self.d6 = stamped(z['d6_native'], z['rpk_d6'])
        self.scale = stamped(z['scale_native'], z['rpk_scale']) if z['scale_native'].size else None
        self.has = {'gen1': self.watch is not None,
                    'gen6_d6': self.d6 is not None,
                    'gen6_scale': self.scale is not None}
        self.const = subject_features(z)  # {task: (16,)} 常量形态特征
        self.meta = torch.from_numpy(meta_of(self.sid))
        # 预拼三个任务的槽位/掩码(12+12)
        self.slots, self.masks = {}, {}
        for task in TASKS:
            s = np.zeros((12, N_OUT), np.float32)
            m = np.zeros((12, N_OUT), np.float32)
            if task == 'gen1':
                s[0] = anchor
                m[0] = 1.0
            else:
                dev = self.d6 if task == 'gen6_d6' else self.scale
                if dev is not None:
                    s[LIMB_IDX] = dev
                    m[LIMB_IDX] = 1.0
                s[0] = anchor
                m[0] = 1.0
            self.slots[task] = s
            self.masks[task] = m


class ECGWindowDataset(Dataset):
    def __init__(self, subject_ids, window=WIN, caches=None, use_feat=True):
        self.win = window
        self.use_feat = use_feat
        if caches is not None:
            self.items = [(c, [t for t in TASKS if c.has[t]]) for c in caches
                          if any(c.has[t] for t in TASKS)]
            return
        self.items = []
        for sid in subject_ids:
            c = SubjectCache(PROC / f'{sid}.npz')
            avail = [t for t in TASKS if c.has[t]]
            if not avail:
                continue
            self.items.append((c, avail))

    def __len__(self):
        return len(self.items) * 12  # 每被试约 12 个不重叠窗位

    def __getitem__(self, idx):
        c, avail = self.items[idx % len(self.items)]
        task = avail[int(torch.randint(0, len(avail), (1,)).item())]
        a = int(torch.randint(0, N_OUT - self.win + 1, (1,)).item())
        b = a + self.win
        parts = [c.slots[task][:, a:b], c.masks[task][:, a:b], c.rr[None, a:b],
                 (c.watch[:, a:b] if c.watch is not None
                  else np.zeros((1, b - a), np.float32))]
        if self.use_feat:
            const = np.broadcast_to(c.const[task][:, None], (FEAT_DIM, b - a))
            parts.append(const.astype(np.float32))
        x = np.concatenate(parts, 0)
        y = c.gold[:, a:b]
        return torch.from_numpy(x), torch.from_numpy(y), c.meta


def load_full_batch(subject_ids):
    """评估用:整段生成所需的缓存列表。"""
    return [SubjectCache(PROC / f'{s}.npz') for s in subject_ids]


def split_train_val(n_train=160, n_val=16, seed=7):
    """从 linear 基线的 160 训练被试中再划出验证被试。"""
    split = json.loads((HERE.parent / 'experiments' / 'results' / 'baselines_linear_split.json').read_text())
    train_all = sorted(split['train'])
    rng = np.random.default_rng(seed)
    val = set(rng.choice(train_all, n_val, replace=False))
    fit = [s for s in train_all if s not in val]
    return sorted(fit), sorted(val), sorted(split['test'])
