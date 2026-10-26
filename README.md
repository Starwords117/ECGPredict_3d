# ECG 12 导联生成项目(赛题一)· 项目存档

12 导联 ECG 信号生成(华为命题 · 生物医学工程创新设计竞赛)。

## 本仓库范围(比赛期间)

- `src/`:模型定义(model.py)、推理与评估管线(submit.py、dsp.py、synth.py、official_io.py、dl_data.py、features.py)、评估脚本(oof_eval.py、ensemble_eval.py 等)
- `models/`:终验通过的 8 个提交模型(fS0g / fS1g / fS2g + fold0-4g,各 2.67M 参数)
- `experiments/`:物理验证链脚本与结果(rank-3 谱系、Frank 真值验证)
- `runs/`:评估结果 JSON(fold5_oof、perlead_sweep、audit_i_bimodal、medstamp_r 等)与 assets(mean_medians.npy、gain_k.npy)
- `audit/`:跨设备一致性审计结果
- 文档:project.md(主控规划)、AUDIT.md(数据审计)、CHANGELOG.md(逐版本记录)、README_复现.md、运维手册.md、数据字典.md、项目技术总结.md

## 比赛期间暂不包含

- 训练脚本(train.py / pretrain.py / 数据集构建与语料缓存脚本)——比赛结束后补充
- 训练数据集、test_kit、提交包(dist/)与答辩 / 提交检查类材料
- 历史消融检查点(仅保留终验提交的 8 个,其余在训练机)

## 提交包运行

见 `README_运行说明.txt`:exe 与 `test_data/` 同级,自动处理全部被试写 `results/`。
