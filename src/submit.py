# -*- coding: utf-8 -*-
"""M4 提交推理管线:官方输入接口 → 集成推理 → 官方输出接口。

运行形态(与官方测试说明一致):
    EXE 与 test_data 同级,启动后处理全部被试写 results/。
开发态:
    python submit.py <test_data目录> <输出目录>

管线(与训练侧 dl_data/generate_full 逐域对齐):
  1. 官方 input.py 读原始记录(watch/scale/d6/d12-I,μV);
  2. 官方口径预处理(100Hz LP + 0.3Hz 基线 → 500Hz);
  3. d12-I 检 R 波 → 60000 点输出网格(RR 曲线通道);
  4. 各设备中位拍 stamp 到金标准网格(归一化域与训练一致);
  5. 集成推理:fS0+fS1+fS2 + 5×fold-v9 平均(μV 域);
  6. 输出补齐 60000 点(线性重采样)+ 元数据 FiLM + 官方 output.save_result。

异常兜底:任一设备读取/特征失败 → 该通道置零、掩码置零(模型按缺失处理);
R 波检测失败 → 用手表 R 波或中位 RR 合成网格;整体失败 → 训练集均值中位拍
stamp 兜底,保证 CSV 永远合法。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # 包根:自带 input/output(官方)与 dsp/synth/model 等模块

from official_io import LEADS12, LIMB6
from dsp import official_preprocess, detect_rpeaks, detect_rpeaks_multi, select_grid
from synth import median_beats, stamp, PHASE_PTS
from model import UNet1D
from dl_data import meta_of, META_DIM

# 部分文件系统(FAT32/exFAT/网盘)不支持硬链接(WinError 1)——退化为独占改名,
# 保持官方 save_result "链接目标创建是独占操作、禁止覆盖" 的语义。
_orig_link = os.link
def _safe_link(src, dst, *a, **k):
    try:
        return _orig_link(src, dst, *a, **k)
    except OSError:
        if os.path.exists(dst):
            raise FileExistsError('输出已存在: %s' % dst)
        os.rename(src, dst)
os.link = _safe_link

N_OUT = 60000
WIN = 5000
LIMB_IDX = [LEADS12.index(l) for l in LIMB6]
TASKS = ('gen1', 'gen6_d6', 'gen6_scale')

# 提交配置(M3g 定稿):fS 三种子 + 5 折 v9 全平均
FS_TAGS = ('fS0', 'fS1', 'fS2')
V9_FOLD_TAGS = tuple(f'fold{k}v9' for k in range(5))


def _asset(name):
    """模型/常量资产:优先 EXE 同级 assets/models,开发态回退 runs/。"""
    base = _base_dir()
    for p in (base / 'assets' / name, base / 'models' / name):
        if p.exists():
            return p
    raise FileNotFoundError(f'缺少资产 {name}(应位于 assets/ 或 models/)')


def load_models(device):
    models = []
    for tag in FS_TAGS + V9_FOLD_TAGS:
        ck = torch.load(_asset(f'{tag}_best.pt'), weights_only=False,
                        map_location=device)
        m = UNet1D(in_ch=ck.get('in_ch', 26), meta_dim=ck.get('meta_dim', 0),
                   width=tuple(ck.get('width', (32, 64, 128, 256)))).to(device)
        m.load_state_dict(ck['state'])
        m.eval()
        models.append(m)
    return models


def _anchor_grid_matched_filter(anchor_uv, dev_med):
    """匹配滤波 R 网格(主网格):设备中位拍的 QRS 段为模板,在 anchor 上滑动归一化互相关。

    解决"低振幅 I 导联"被试的系统性 T/特征锁定问题:QRS 形状模板对 T 波、
    平滑特征天然免疫(形状不匹配则相关系数低)。极性双选(±模板)。
    dev_med: 设备中位拍(200 点,RR 相位归一,argmax|·| ≈ R)。
    """
    from scipy.signal import butter as _butter, sosfiltfilt as _sff, find_peaks as _fp
    a = np.asarray(anchor_uv, dtype=np.float64)
    f = _sff(_butter(3, [1.0, 40.0], 'bandpass', fs=500, output='sos'), a)
    f = f / (np.abs(f).max() + 1e-9)

    dev = np.asarray(dev_med, dtype=np.float64)
    imax = int(np.argmax(np.abs(dev)))
    lo, hi = max(0, imax - 12), min(len(dev), imax + 13)   # QRS 段(±~60ms)
    step = 375.0 / len(dev)                                 # 中位拍 200pt ≈ 0.75s @500Hz
    tmpl = np.asarray(dev[lo:hi], dtype=np.float64)
    xs = np.linspace(0, len(tmpl) - 1, max(8, int(len(tmpl) * step)))
    tmpl = np.interp(xs, np.arange(len(tmpl)), tmpl)
    tmpl = tmpl - tmpl.mean()
    nt = np.linalg.norm(tmpl)
    if nt < 1e-9:
        return np.array([], dtype=int)
    tmpl = tmpl / nt

    n_t = len(tmpl)
    n = len(f)
    corr = np.zeros(n - n_t + 1)
    for i in range(0, len(corr), 4000):
        j = min(i + 4000, len(corr))
        seg = np.stack([f[k:k + n_t] for k in range(i, j)])
        seg = seg - seg.mean(1, keepdims=True)
        nn = np.linalg.norm(seg, axis=1) + 1e-9
        corr[i:j] = np.abs((seg * tmpl[None, :]).sum(1)) / nn
    pk, _ = _fp(corr, height=0.25, distance=200)
    r_off = int(round(lo * step)) + (n_t // 2)   # 模板内 R 的偏移
    grid = np.asarray(pk, dtype=int) + r_off
    m = int(0.5 * 500)
    return grid[(grid >= m) & (grid < n - m)].astype(int)


def _fallback_grid(n=N_OUT, bpm=70.0):
    rr = 60.0 / bpm * 500
    return (np.arange(int(n / rr) + 1) * rr).astype(int)


def _pad_to_60000(x):
    """与训练侧金标准构造严格一致:截断前 60000 点;不足时尾部补齐(插值仅用于补齐)。
    绝不能对超长信号做插值压缩——那会整体扭曲时间轴(11001 案例教训)。"""
    n = len(x)
    if n >= N_OUT:
        return x[:N_OUT]
    return np.interp(np.arange(N_OUT), np.arange(n), x)


def build_subject_tensors(person, mean_medians):
    """官方 person dict → 三任务的 (26, 60000) 输入 + 各设备可用性。"""
    out = {}
    # ---- d12-I(锚点,金标准网格来源)----
    anchor_uv = None
    d12 = person.get('ele', {}).get('d12') or []
    if d12:
        try:
            a = np.asarray(d12[0]['leads']['I'], dtype=np.float64)
            a = official_preprocess(a[None, :], 1000)[0]
            anchor_uv = _pad_to_60000(a)
        except Exception:
            anchor_uv = None

    # ---- 手表(单导联 500Hz)----
    watch_uv = None
    watch = person.get('watch') or []
    if watch:
        try:
            w = np.asarray(watch[0]['leads']['voltage'], dtype=np.float64)
            if len(w) >= 500 * 30:
                watch_uv = official_preprocess(w[None, :], 500)[0]
        except Exception:
            watch_uv = None

    # ---- 体脂秤(12 列 CSV,活列 1,2,9,10,11,12 → I,II,III,aVR,aVL,aVF)----
    scale_uv = None
    scale = person.get('scale') or []
    if scale:
        try:
            leads = scale[0]['leads']
            cols = [leads[str(c)] for c in (1, 2, 9, 10, 11, 12)]
            S = np.stack([np.asarray(c, dtype=np.float64) for c in cols], 0)
            if S.shape[1] >= 500 * 30:
                scale_uv = official_preprocess(S, 500)
        except Exception:
            scale_uv = None

    # ---- d6(6 肢体导联 1000Hz)----
    d6_uv = None
    d6 = person.get('ele', {}).get('d6') or []
    if d6:
        try:
            leads = d6[0]['leads']
            S = np.stack([np.asarray(leads[l], dtype=np.float64) for l in LIMB6], 0)
            d6_uv = official_preprocess(S, 1000)
        except Exception:
            d6_uv = None

    # ---- 网格与 RR:只允许锚点(与金标准同源同时间轴)作为 R 波源 ----
    # d6/秤/手表是不同时段的独立记录,其 R 波在另一时间轴上,绝不能当网格
    # 多检测器候选(anchor:4 组振幅阈值 + Pan-Tompkins)+ 形态学交叉验证选优
    # ---- 网格与 RR:锚点多检测器候选(振幅 4 组 + Pan-Tompkins + 匹配滤波)----
    # 规则度 + 与设备中位拍的形态相关性双重选优(低振幅 I 导联防 T 锁定)
    grid = None
    if anchor_uv is not None:
        from dsp import detect_rpeaks_pt, select_grid
        dev_med = None
        dev_sig = None
        if d6_uv is not None and d6_uv.shape[1] > 500 * 30:
            pk_d = detect_rpeaks(d6_uv[1])
            dm = median_beats(d6_uv, pk_d) if len(pk_d) >= 3 else None
            if dm is not None:
                dev_med = dm[1]; dev_sig = d6_uv[1]
        if dev_med is None and scale_uv is not None and scale_uv.shape[1] > 500 * 30:
            pk_s = detect_rpeaks(scale_uv[1])
            dm = median_beats(scale_uv, pk_s) if len(pk_s) >= 3 else None
            if dm is not None:
                dev_med = dm[1]; dev_sig = scale_uv[1]
        from dsp import robust_grid
        grid = robust_grid(anchor_uv[None, :], dev_med=dev_med)
    if grid is None or len(grid) < 10:
        pk0 = detect_rpeaks(anchor_uv)
        grid = pk0 if len(pk0) >= 3 else _fallback_grid()

    rr = _rr_channel(grid)

    # ---- 各设备中位拍 stamp ----
    def stamped(sig, peaks):
        if sig is None or peaks is None or len(peaks) < 3:
            return None
        med = median_beats(sig, peaks)
        if med is None:
            return None
        st = stamp(med, grid, N_OUT)
        return st[0] if st.ndim == 2 and st.shape[0] == 1 else st  # 单导联压一维,多导联保持 (L,N)

    gain = None
    anchor_for_gain = anchor_uv if anchor_uv is not None else watch_uv
    if anchor_for_gain is not None:
        # 训练域增益 = gold12 全导联 std;测试时只有 I 导联,用标定系数 k≈1.92 还原
        k = float(np.load(_asset('gain_k.npy'))[0])
        gain = float(anchor_for_gain.std() + 1e-6) * k
    else:
        gain = 400.0

    anchor_norm = (anchor_uv / gain) if anchor_uv is not None else None
    watch_pk = detect_rpeaks(watch_uv) if watch_uv is not None else None
    watch_st = stamped(watch_uv, watch_pk)
    scale_pk = (detect_rpeaks(scale_uv[1]) if scale_uv is not None else None)
    scale_st = stamped(scale_uv, scale_pk)
    d6_pk = (detect_rpeaks(d6_uv[1]) if d6_uv is not None else None)
    d6_st = stamped(d6_uv, d6_pk)

    def slot_input(dev_st):
        s = np.zeros((12, N_OUT), np.float32)
        m = np.zeros((12, N_OUT), np.float32)
        if anchor_norm is not None:
            s[0] = anchor_norm
            m[0] = 1.0
        if dev_st is not None:
            s[LIMB_IDX] = dev_st / gain
            m[LIMB_IDX] = 1.0
        w_ch = (watch_st / gain) if watch_st is not None else np.zeros(N_OUT, np.float32)
        return np.concatenate([s, m, rr[None], w_ch[None]], 0)

    out['gen1'] = slot_input(None)
    out['gen6_d6'] = slot_input(d6_st)
    out['gen6_scale'] = slot_input(scale_st)
    out['gain'] = gain
    out['anchor_uv'] = anchor_uv
    out['grid'] = grid
    out['mean_medians'] = mean_medians  # 兜底:训练集均值中位拍
    out['has'] = {'gen1': watch_st is not None,
                  'gen6_d6': d6_st is not None,
                  'gen6_scale': scale_st is not None}
    return out


def _rr_channel(peaks, n=N_OUT):
    if len(peaks) < 3:
        return np.zeros(n, np.float32)
    rr = np.diff(peaks).astype(np.float32)
    mid = (peaks[:-1] + peaks[1:]) / 2
    c = np.interp(np.arange(n), mid, rr).astype(np.float32)
    return ((c - c.mean()) / (c.std() + 1e-6)).astype(np.float32)


@torch.no_grad()
def predict_ensemble(models, x_full, meta, device, gain, mean_medians, grid, task_ok):
    """μV 域集成;设备全缺时用训练均值中位拍 stamp 兜底。"""
    if not task_ok:
        pred = stamp(mean_medians, grid, N_OUT)
        return pred.astype(np.float32)
    acc = np.zeros((12, N_OUT), np.float32)
    meta_t = torch.from_numpy(meta)[None].to(device)
    for a in range(0, N_OUT - WIN + 1, WIN):
        xb = torch.from_numpy(x_full[None, :, a:a + WIN]).to(device)
        seg = np.stack([m(xb, xb[:, :12], meta_t)[0].cpu().numpy() for m in models], 0)
        acc[:, a:a + WIN] = seg.mean(0)
    tail = N_OUT - (N_OUT // WIN) * WIN
    if tail:
        a = N_OUT - WIN
        xb = torch.from_numpy(x_full[None, :, a:]).to(device)
        seg = np.stack([m(xb, xb[:, :12], meta_t)[0].cpu().numpy() for m in models], 0)
        acc[:, a:] = seg.mean(0)
    return (acc * gain).astype(np.float32)


def _base_dir():
    """运行基准目录:EXE(或脚本)所在目录。test_data/models/assets 均相对它。"""
    if getattr(sys, 'frozen', False):  # PyInstaller
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def main():
    data_root = Path(sys.argv[1]) if len(sys.argv) > 1 else _base_dir() / 'test_data'
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else _base_dir() / 'results'
    if not data_root.exists():
        print(f"错误: 找不到 {data_root}(EXE 需与 test_data 同级放置)")
        sys.exit(2)
    device = 'cpu'  # 交付环境无 GPU;开发机可用 --device cuda 覆盖
    if '--device' in sys.argv:
        device = sys.argv[sys.argv.index('--device') + 1]
    import input as competition_input  # 包根自带官方接口
    import output as competition_output
    competition_input.configure(str(data_root.resolve()))

    models = load_models(device)
    # 兜底:训练集均值中位拍(打包时置于 assets/)
    mean_path = _asset('mean_medians.npy')
    if not mean_path.exists():
        sys.path.insert(0, str(HERE))
        from dl_data import load_full_batch, split_train_val
        from synth import median_beats
        fit_ids, _, _ = split_train_val()
        meds = [median_beats(c.gold * c.gain, c.peaks) for c in load_full_batch(fit_ids)]
        meds = [m for m in meds if m is not None]
        np.save(mean_path, np.median(np.stack(meds), 0))
    mean_medians = np.load(mean_path)

    t0 = time.time()
    for person in competition_input.iter_samples():
        sid = person['subject_id']
        try:
            tensors = build_subject_tensors(person, mean_medians)
            meta = meta_of(sid)
            leads_by_task = {}
            anchor_ok = tensors['anchor_uv'] is not None
            for task in TASKS:
                pred = predict_ensemble(models, tensors[task], meta, device,
                                        tensors['gain'], mean_medians,
                                        tensors['grid'], anchor_ok)
                # I 导联:若锚点可用则直通(未计分但保证一致性)
                if tensors['anchor_uv'] is not None:
                    pred[0] = tensors['anchor_uv']
                leads_by_task[task] = {l: pred[k].astype(float) for k, l in enumerate(LEADS12)}
            competition_output.save_result(
                sid,
                {'fs': 500, 'leads': leads_by_task['gen1']},
                {'fs': 500, 'leads': leads_by_task['gen6_scale']},
                {'fs': 500, 'leads': leads_by_task['gen6_d6']},
                output_dir=str(out_dir))
            print(f"[{sid}] 完成 ({time.time()-t0:.0f}s)", flush=True)
        except Exception as exc:  # 整体失败 → 均值兜底,保证 CSV 合法
            print(f"[{sid}] 异常 {exc},均值兜底", flush=True)
            grid = _fallback_grid()
            pred = stamp(mean_medians, grid, N_OUT)
            leads = {l: pred[k].astype(float) for k, l in enumerate(LEADS12)}
            competition_output.save_result(
                sid, {'fs': 500, 'leads': leads}, {'fs': 500, 'leads': leads},
                {'fs': 500, 'leads': leads}, output_dir=str(out_dir))
    print(f"全部完成 → {out_dir} ({time.time()-t0:.0f}s)")


if __name__ == '__main__':
    main()
