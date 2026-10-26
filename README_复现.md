# 复现指南(赛题一:12 导联 ECG 信号生成)

本文件说明从原始数据到最终提交模型的完整复现路径。所有命令在仓库根目录执行,
Python 环境为 conda env `ecg12`(Python 3.11 + torch 2.5.1 + numpy/scipy/pandas/wfdb)。

## 1. 数据准备

| 数据 | 位置 | 预处理脚本 | 产物 |
|---|---|---|---|
| 官方四源(手表/体脂秤/心电仪 d6/d12) | `/mnt/ssd/datasets/huawei_ecg_data` | `src/build_dataset.py` | `data/processed/HNU*.npz`(200 人)+ `index.csv` |
| PTB-XL(v1.0.3, fold1-9) | `/mnt/ssd/datasets/ptb-xl-ecg` | `src/ptbxl_cache.py` | `data/ptbxl_cache/`(17,418+2,183) |
| ecg-arrhythmia + ZZU-Normal | `datasets/ecg_mix/...` | `src/mix_cache.py all` | `data/pretrain_cache/`(45,150+14,315) |
| ACS + ZZU-VADB + ZZU 危重值 | NAS → 本地解压 | `src/batch2_cache.py all` | `data/pretrain_cache/`(19,953+27,815+33,542) |

预处理统一口径:100 Hz 四阶零相位低通 → 减 0.3 Hz 基线 → 500 Hz
(`src/dsp.py official_preprocess`,与官方 preprocess.py 一致);
R 波网格统一用 `dsp.robust_grid`(多检测器 × 双路候选 × 形态学交叉验证 + 规则度选优)。
幅值清洗统一公式:μV 域非有限值置零 + ±20 mV 生理限幅。

## 2. 预训练(v9 全语料,158,193 窗)

```bash
python src/pretrain.py --corpus mixv9 --steps 40000 --batch 32 --workers 2 --out pre_v9
```

任务:masked-lead 重建(gen1 模式 + gen6 模式带 stamp 退化增广),损失 = L1 + 0.5(1−Pearson) + 0.25 导数 L1。
断点续训自动(last.pt)。产出 `runs/pre_v9/last.pt`。

对照预训练(消融用):`--corpus mix --out pre_mix`(51,733 窗)。

## 3. 微调(5 折全量,稳健网格)

```bash
bash runs/v10_pipeline.sh
```

等价手工命令(单折):

```bash
python src/train.py --epochs 20 --steps 1500 --batch 16 --lr 1e-4 \
    --meta --no-feat --fold 0 --seed 0 \
    --init runs/pre_v9/last.pt --tag fold0g
```

- 输入:26 通道 = 12 导联槽位 + 12 掩码 + RR 间期曲线 + 手表 stamp;
- 模型:UNet1D(2.7M,3 级下采样,瓶颈 2×Transformer,元数据 FiLM);
- 产出:`runs/fold{0..4}g/best.pt`(5 折全量覆盖 200 人)。
- 同法 `--init runs/pre_S_full/last.pt --tag fS{0,1,2}g` 得到对照预训练的 3 个种子模型(集成成员)。

## 4. 评估

```bash
python src/oof_eval.py                 # 5 折折外评估(200 人口径 + 40 人无偏口径)
python src/clean_ensemble_eval.py --fs-tags fS0g fS1g fS2g   # 干净集成网格
python src/calib_ab.py --tag fS0g      # 幅度标定消融(预期零增益,存档)
```

当前结果(v10):5 折 OOF 200 人 **0.858**(RMSE 126.9 μV)/ 40 人 **0.863**;
最优集成 **fS0g+fS1g+fS2g+v9own = 0.8686**。

## 5. 提交推理

```bash
python src/submit.py <test_data目录> <输出目录>
```

官方 input.py 读取 → 官方口径预处理 → d12-I 检 R 建 60000 点网格 →
各设备中位拍 stamp + 掩码/RR 通道 → 8 模型集成 → 官方 output.py 落盘。
打包为 Windows EXE:`packaging/build_windows.bat`(详见其中注释)。

## 6. 消融记录索引

| 消融 | 结果 | 位置 |
|---|---|---|
| 模型规模 S/M/L | M、L 无增益 | runs/scale_*.log |
| 联合微调 | 强预训练下无增益 | runs/finetune_v8_*.log |
| 形态特征 16 通道 | 无增益 | src/features.py(A/B 记录见 project.md M3g) |
| 幅度标定 | 零增益(天然校准) | runs/calib_ab_*.json |
| 代数一致化 / Hann 淡化 | ≈0 | runs/v1/variant_ablation.json |
| R 网格稳健性 | **+0.005(已采纳)** | runs/fold5_oof.json |
