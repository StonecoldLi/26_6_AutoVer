# 护套视频预处理

输入连续视频，依次执行 Lucas–Kanade 光流运动起点检测、抽帧、HED 边缘检测、护套左右边界拟合、区域掩膜生成和逐行等宽校正。HED 推理权重位于 `checkpoints/hed_best.pth`。

通常不需要单独运行本模块，直接在项目根目录使用 `run_workflow.py` 即可完成预处理、病害识别和拼接。

## 独立运行

复制或编辑 `configs/default.json`，至少设置：

```json
{
  "run_name": "my_video",
  "video": "../Sample_data/my_video.mp4"
}
```

相对路径以本目录为基准。然后在本目录执行：

```powershell
python .\run_pipeline.py --config .\configs\default.json
```

默认输出到 `outputs/<run_name>/rectified/`。确需覆盖同名输出时使用 `--force`；该操作会删除对应输出目录。

## 输出

```text
outputs/<run_name>/
├── alignment.json              # 运动起点检测结果
├── frames.json                 # 输出图像与原始帧号的对应关系
├── manifest.json               # 阶段状态与运行记录
├── frames/                     # 抽帧图像
├── segmentation/
│   ├── nms/                    # HED 边缘结果
│   ├── lines/                  # 护套边界拟合图及参数
│   ├── masks/                  # 护套区域掩膜
│   └── previews/               # 护套区域透明预览
└── rectified/                  # 逐行等宽校正图
```

运动起点不明显时可通过 `fallback_start_frame` 指定回退起点；已知目标区段时也可使用 `extraction.start_frame`。抽帧间隔、数量和分辨率由 `extraction` 中的参数控制。主工作流会通过 `preprocessing.overrides` 覆盖这些配置。
