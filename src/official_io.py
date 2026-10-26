# -*- coding: utf-8 -*-
"""官方赛题数据解析(华为四源 + userinfo)。

单位统一 μV;返回 numpy 数组与元数据。解析规则已在数据审计中与官方
input.py 逐点核对(只取 RHYTHM 主记录第一个 sequenceSet 等)。
"""
import csv
import json
import re
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

LEADS12 = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
LIMB6 = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF']

_HUAWEI = Path('/mnt/ssd/datasets/huawei_ecg_data')


def parse_aecg_xml(path):
    """解析心电仪 d12/d6 XML → (dict 导联→μV 数组 @1000Hz, effectiveTime)。

    只取 RHYTHM 主记录的第一个 sequenceSet(第二个是 derivedSeries 派生数据)。
    """
    xml = Path(path).read_text(encoding='utf-8')
    m = re.search(r'<low value="(\d{14})"', xml)
    t0 = datetime.strptime(m.group(1), '%Y%m%d%H%M%S') if m else None
    # 第一个 sequenceSet 内的导联块
    start = xml.index('<sequenceSet>')
    end = xml.index('</sequenceSet>', start)
    seg = xml[start:end]
    codes = re.findall(r'code="(MDC_ECG_LEAD_[A-Z0-9]+)"', seg)
    blocks = re.findall(r'<digits>([\s\S]*?)</digits>', seg)
    scale_m = re.search(r'<scale value="([\d.]+)" unit="uV"', seg)
    factor = float(scale_m.group(1)) if scale_m else 0.1575
    out = {}
    for i, code in enumerate(codes):
        nm = code.replace('MDC_ECG_LEAD_', '')
        nm = {'AVR': 'aVR', 'AVL': 'aVL', 'AVF': 'aVF'}.get(nm, nm)
        out[nm] = np.array(blocks[i].split(), dtype=np.float32) * factor
    return out, t0


def load_scale_csv(path):
    """体脂秤 CSV → (被试ID, dict 6 肢体导联→μV @500Hz)。活列 1,2,9,10,11,12(1 起)。"""
    p = Path(path)
    sid = None
    with p.open(encoding='utf-8-sig') as fh:
        for line in fh:
            m = re.search(r'HNU\d+', line)
            if m:
                sid = m.group(0)
            if line.startswith('Index,'):
                break
        rows = []
        for line in fh:
            parts = line.strip().split(',')
            if len(parts) == 13:
                rows.append([float(x) for x in parts[1:]])
    X = np.asarray(rows, dtype=np.float32) * 1000.0  # mV → μV
    live = [0, 1, 8, 9, 10, 11]
    leads = {nm: X[:, j] for nm, j in zip(LIMB6, live)}
    return sid, leads


def watch_index(csv_path):
    """手表索引 CSV → {被试: [(recordtime_ms, zip 文件名, 上传时间ms)]}。"""
    idx = {}
    with open(csv_path, encoding='utf-8-sig') as fh:
        for row in csv.DictReader(fh):
            ext = row.get('externalid', '')
            if ext.startswith('HNU'):
                idx.setdefault(ext, []).append(
                    (int(row['recordtime']), Path(row['ecg']).name))
    return idx


def load_watch_zip(path):
    """手表 zip → 单导联 μV 数组 @500Hz。"""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist()
                 if n.upper().endswith('.TXT') and 'ECG' in n.upper()]
        if not names:
            return None
        vals = []
        with z.open(names[0]) as fh:
            for raw in fh:
                try:
                    frame = json.loads(raw)
                except (ValueError, UnicodeDecodeError):
                    continue
                for item in frame.get('voltage', []):
                    vals.append(float(item['value']))
    return np.asarray(vals, dtype=np.float32)


def load_userinfo(csv_path):
    """userinfo CSV → {被试: dict(height,weight,age,gender)}(取每人最后一行)。"""
    info = {}
    with open(csv_path, encoding='utf-8-sig') as fh:
        for row in csv.DictReader(fh):
            ext = row.get('externalid', '')
            if not ext.startswith('HNU'):
                continue
            try:
                info[ext] = {'height': float(row['height']), 'weight': float(row['weight']),
                             'age': float(row['age']), 'gender': row['gender'].strip()}
            except (ValueError, TypeError, KeyError):
                continue
    return info


def aecg_time(path):
    """轻量读取记录时间:优先文件名前缀,否则只读 XML 头 3KB 的 effectiveTime。"""
    m = re.match(r'(\d{8}-\d{6})_', Path(path).name)
    if m:
        return datetime.strptime(m.group(1), '%Y%m%d-%H%M%S')
    head = Path(path).open('rb').read(3072).decode('utf-8', 'ignore')
    m = re.search(r'<low value="(\d{14})"', head)
    return datetime.strptime(m.group(1), '%Y%m%d%H%M%S') if m else None


def collect_subjects(root=_HUAWEI):
    """汇总全部被试的文件索引。返回 list[dict]。"""
    root = Path(root)
    d12 = {re.search(r'(HNU\d+)', f.name).group(1): f
           for f in (root / '心电仪' / 'd12').glob('*.xml')}
    d6 = {re.search(r'(HNU\d+)', f.name).group(1): f
          for f in (root / '心电仪' / 'd6').glob('*.xml')}
    scale = {}
    for f in (root / '体脂秤' / 'Export').glob('*.csv'):
        with f.open(encoding='utf-8-sig') as fh:
            m = re.search(r'HNU\d+', fh.readline())
            if m:
                scale[m.group(0)] = f
    widx = watch_index(root / '智能手表' / '11_ECG' / 't_xibhkemc_ecg_system.csv')
    wdir = root / '智能手表' / '11_ECG' / '附件'
    userinfo = {}
    for name in ('13_UserInfoBean/t_xibhkemc_userinfobean_zsmmklty.csv',
                 '04_UserInfoBean_copy_1/t_xibhkemc_4qqvp5za_copy.csv'):
        p = root / '智能手表' / name
        if p.exists():
            userinfo.update(load_userinfo(p))

    subjects = []
    for sid in sorted(set(d12) & set(d6)):
        gold_t = aecg_time(d12[sid])
        rec = {'subject': sid, 'd12': str(d12[sid]), 'd6': str(d6[sid]),
               'scale': str(scale[sid]) if sid in scale else '',
               'watch_zip': '', 'gap_watch_min': None, 'gap_scale_min': None,
               'gap_d6_min': None, 'userinfo': userinfo.get(sid)}
        if sid in scale:
            ts = datetime.strptime(scale[sid].name[:19], '%Y-%m-%d-%H-%M-%S')
            if gold_t:
                rec['gap_scale_min'] = round((gold_t - ts).total_seconds() / 60, 1)
        if sid in widx and gold_t:
            cands = [(abs((datetime.fromtimestamp(rt / 1000) - gold_t).total_seconds() / 60), zn, rt)
                     for rt, zn in widx[sid] if (wdir / zn).exists()]
            if cands:
                _, zname, rt = min(cands)
                rec['watch_zip'] = str(wdir / zname)
                rec['gap_watch_min'] = round((gold_t - datetime.fromtimestamp(rt / 1000)).total_seconds() / 60, 1)
        if sid in d6:
            t6 = aecg_time(d6[sid])
            if t6 and gold_t:
                rec['gap_d6_min'] = round((gold_t - t6).total_seconds() / 60, 1)
        subjects.append(rec)
    return subjects
