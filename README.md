# 拉吊索护套病害识别与图像拼接

将机器人采集的连续视频处理为护套二维纹理图、病害叠加图、类别掩膜和分类统计。项目仅包含推理代码、配置、说明和模型权重；原始视频与运行结果不纳入版本控制。

## 处理流程

```text
待处理视频
  → Lucas–Kanade 光流运动起点检测与抽帧
  → HED 护套边界识别、掩膜生成、逐行等宽校正
  → DeepLabV3+（ResNet50）病害语义分割
  → 异常帧过滤、纹理图／叠加图／掩膜同步中心裁剪
  → SuperPoint + SuperGlue + 单应性 RANSAC
  → 相邻帧位移估计、质量检查与二维拼接
  → 共同有效区域裁齐、病害像素统计
```

可选的经验圆柱展开独立输出，不参与二维拼接，也不替代相机光学标定。

## 项目结构

```text
26_6_AutoVer/
├── run_workflow.py                  # 统一处理入口
├── workflow_steps.py                # 裁剪、质量检查、统计和后处理
├── requirements.txt                 # Python 依赖
├── configs/
│   ├── workflow.complete_example.json  # 新视频配置模板
│   └── workflow.test_1_simple.json     # 指南所述可选样例配置
├── Sample_data/                     # 放置待处理视频
├── runs/                            # 运行结果，自动创建
├── 1_auto_preprocessing/            # 抽帧、HED 边界与等宽校正
├── 2_seg/                           # DeepLabV3+ 病害分割及权重
├── 3_auto_2D/                       # SuperPoint／SuperGlue 匹配与拼接
├── workflow_support/                # 离线分割模型兼容实现
├── docs/                            # 配置参考
└── word/                            # 机器人设备使用指南
```

## 1. 准备环境

建议使用 Python 3.10 或兼容的既有环境。在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

后续命令中的 `python` 可替换为 `.\.venv\Scripts\python.exe`。Linux 激活环境后可直接使用 `python`。若使用 NVIDIA GPU，请根据本机 CUDA 环境安装匹配的 PyTorch；纯 CPU 环境也可运行，但分割和匹配较慢。

若发布到 GitHub，请先配置 Git LFS 管理 `.pth` 权重；项目已提供相应的 `.gitattributes`。直接复制完整项目目录进行本地处理时，不需要 Git LFS。

## 2. 放置视频

每个任务处理一个连续区段。将视频放入 `Sample_data/`，例如：

```text
Sample_data/site01.mp4
```

文件名推荐使用英文字母、数字、下划线或短横线。处理前先确认视频清晰、覆盖目标区段，且相邻画面有足够重叠。

## 3. 创建任务配置

复制 `configs/workflow.complete_example.json`，例如另存为 `configs/workflow.site01.json`，至少修改：

```json
{
  "run_name": "site01",
  "preprocessing": {
    "overrides": {
      "video": "../Sample_data/site01.mp4"
    }
  }
}
```

`run_name` 决定输出目录 `runs/<run_name>/`。视频路径相对于 `1_auto_preprocessing/` 解析，因此根目录下的视频写为 `../Sample_data/<文件名>`。首次处理可保留其余默认参数。

## 4. 预检查并运行

```powershell
$cfg = '.\configs\workflow.site01.json'
python .\run_workflow.py --config $cfg --preflight-only
python .\run_workflow.py --config $cfg
```

预检查会核对配置、输入视频、处理入口和必需模型权重。终端显示 `Workflow completed` 后，再检查运行清单和质量报告。

常用参数：

| 参数 | 用途 |
| --- | --- |
| `--preflight-only` | 只检查配置、路径、代码和权重，不处理数据 |
| `--resume` | 复用可验证的阶段结果，继续同一任务 |
| `--force` | 删除同名运行目录并重新处理，使用前确认旧结果已备份 |
| `--cleanup-temporary` | 成功后清理临时配置，不影响主要结果 |

更改视频或参数后建议使用新的 `run_name`，以便比较结果。

## 5. 检查结果

首先确认：

```text
runs/<run_name>/workflow_manifest.json       status = completed
runs/<run_name>/stitching/quality_report.json  status = passed
```

再抽查 `preprocessing/segmentation/lines/` 的护套边界和 `matching/*_matches.png` 的匹配线。`warning` 需要人工复核，`failed` 默认不会生成可交付的最终结果。

最终结果位于 `runs/<run_name>/final/`：

| 文件 | 内容 |
| --- | --- |
| `texture_mosaic_white_bg.png` | 裁齐后的二维纹理图 |
| `defect_overlay_mosaic_white_bg.png` | 病害叠加图 |
| `defect_mask_mosaic.png` | 类别索引图：0 背景，1 侵蚀，2 裂缝，3 污渍，4 疤痕，5 褶皱 |
| `defect_mask_mosaic_color.png` | 类别彩色预览 |
| `defect_statistics.csv` / `.json` | 最终有效区域内的分类像素数与占比 |
| `crop_report.json` | 裁切范围和最终尺寸 |
| `edge_alignment_comparison.png` | 裁齐前后对比 |

病害百分比是预测像素占最终有效覆盖区域的比例，不是物理面积比例。病害数量、实际尺寸和面积仍需人工复核或物理标定。

## 6. 常用调整

- **匹配点不足或接缝错位**：检查相邻帧重叠，将 `preprocessing.overrides.extraction.frame_step` 从 `0`（自动）改为较小的正整数，如 `30` 或 `15`，必要时增大 `max_images`。
- **边界异常或剔除过多**：检查边界预览和 `processed_inputs/crop_manifest.json`，优先重新选取清晰区段，不要仅放宽质量阈值。
- **圆柱展开非必需**：保持 `cylindrical_unwrap.enabled` 为 `false`。需要经验展开时再开启并填写相机和护套参数。
- **断点续跑**：同一视频和配置使用 `--resume`；不要对不同配置盲目复用结果。

完整参数见 [配置参考](docs/Config_Reference.md)。各模块也可独立运行，见其目录内说明。

## 7. 可选样例自检

仓库不包含样例视频。若已取得指南所述的 `test_1.mp4`，将其放入 `Sample_data/` 后执行：

```powershell
python .\run_workflow.py --config .\configs\workflow.test_1_simple.json --preflight-only
python .\run_workflow.py --config .\configs\workflow.test_1_simple.json
```

该配置仅用于少量帧的端到端环境验证，不是新视频的默认参数。若同名结果目录已存在，请改用新的 `run_name`，或确认旧结果可删除后使用 `--force`。
