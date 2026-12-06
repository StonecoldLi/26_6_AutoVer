# 护套图像二维拼接

基于 SuperPoint、SuperGlue、匹配区域约束和 RANSAC 的连续图像二维拼接模块。模型结构与权重位于 `models/`，原始 SuperGlue 许可说明见 `LICENSE`。

通常直接在项目根目录运行 `run_workflow.py`，由主流程完成输入裁剪、匹配、位移估计、质量检查以及纹理图和病害图的同步合成。

## 方法

```text
连续校正图
  → SuperPoint 关键点提取
  → SuperGlue 特征匹配
  → ROI 与同侧约束
  → 单应性 RANSAC 外点过滤
  → 主平移聚类与相邻帧位移估计
  → 累计位置与二维画布合成
```

后一帧按估计位移覆盖先前帧，默认不对整个重叠区域做多帧平均，以保留原始纹理清晰度。最终共同有效区域裁齐和病害统计由项目根目录的 `workflow_steps.py` 完成。

## 独立运行

以下参数均为必填：输入图目录、匹配缓存目录和输出目录。

```powershell
python .\auto_stitching.py `
  --input-dir <连续校正图目录> `
  --match-dir <匹配缓存目录> `
  --output-dir <拼接输出目录> `
  --run-superglue `
  --superglue-viz `
  --force-cpu
```

未提供 `--pairs-file` 时，程序按自然排序生成相邻帧列表。安装并正确配置 CUDA 版 PyTorch 后，可去掉 `--force-cpu`。如果已有匹配缓存，可去掉 `--run-superglue`，并通过 `--match-dir` 指向缓存。

## 主要输出

| 文件 | 内容 |
| --- | --- |
| `stitched_rgba.png` | 保留透明区域的纹理拼接图 |
| `stitched_rgb_white_bg.png` | 白底纹理拼接图 |
| `pair_match_preview.png` | 一组相邻帧的匹配预览 |
| `pair_shifts.csv` | 每组相邻帧的匹配数、位移和状态 |
| `stitch_metadata.json` | 拼接参数、画布尺寸和质量统计 |

匹配缓存中的 `*_matches.npz` 保存匹配点和 RANSAC 结果，`*_matches.png` 用于人工检查，`*_pairs_all.csv` 与 `*_pairs_kept.csv` 保存过滤前后的匹配点。

## 质量检查

- `fallback_previous`：可靠匹配不足，使用默认或前帧位移；
- `smoothed_local_outlier`：局部离群位移被邻域中位数替换；
- 更换数据后应检查图像顺序、相邻帧重叠、运动方向、位移范围和匹配图。

主工作流默认将回退位移和平滑替换视为错误，避免静默生成不可靠结果。
