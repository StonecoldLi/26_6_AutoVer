# 配置参考

统一入口为 `run_workflow.py`。新任务复制 `configs/workflow.complete_example.json` 后修改；`workflow.test_1_simple.json` 仅用于指南所述的可选样例自检。

## 顶层参数

| 参数 | 含义 |
| --- | --- |
| `run_name` | 任务名称，结果写入 `runs/<run_name>/`；仅允许字母、数字、点、下划线和短横线 |
| `stages.preprocessing` | 是否从视频执行抽帧、边界识别和等宽校正 |
| `stages.segmentation` | 是否执行病害语义分割 |
| `stages.stitching` | 是否执行特征匹配和二维拼接；当前完整流程必须开启 |
| `stages.render_defects` | 是否按纹理图的位置合成病害叠加图和类别图 |

## `preprocessing`

| 参数 | 含义 |
| --- | --- |
| `module_dir` | 预处理模块目录，保持 `1_auto_preprocessing` |
| `config` | 通用基础配置，保持 `1_auto_preprocessing/configs/default.json` |
| `output_subdir` | 本次任务内的预处理输出子目录，默认 `preprocessing` |
| `overrides` | 覆盖基础配置中的视频、抽帧和边界参数 |

常用 `overrides`：

| 参数 | 含义 | 默认起点 |
| --- | --- | --- |
| `video` | 待处理视频路径 | `../Sample_data/new_video.mp4` |
| `fallback_start_frame` | 未检测到运动起点时使用的原始帧号 | `0` |
| `alignment.max_frames` | 运动检测最多检查的帧数 | `12000` |
| `alignment.calibration_frames` | 运动检测前置标定帧数 | `50` |
| `alignment.consecutive_frames` | 确认持续运动所需的连续帧数 | `10` |
| `extraction.offset_frames` | 运动起点后再跳过的原始帧数 | `0` |
| `extraction.frame_step` | 抽帧间隔；`0` 表示自动计算 | `0` |
| `extraction.max_images` | 最多抽取的图像数 | `8` |
| `extraction.resize_scale` | 抽帧缩放比例 | `0.5` |

视频相对路径以 `1_auto_preprocessing/` 为基准。项目根目录下的 `Sample_data/site01.mp4` 应写为 `../Sample_data/site01.mp4`。JSON 路径推荐使用 `/`。

自动抽帧根据运动起点后的剩余帧数计算间隔，不保证所有视频都能直接匹配成功。出现重叠不足或匹配失败时，优先将 `frame_step` 调小，并检查末帧是否仍覆盖目标区段。

## `input_transform`

| 参数 | 含义 |
| --- | --- |
| `width_outlier_ratio` | 校正图宽度与中位数之比超出允许范围时剔除；`0` 关闭 |
| `center_width_fraction` | 每帧中心保留的宽度比例 |
| `center_height_fraction` | 每帧中心保留的高度比例；设为 `1.0` 可保留完整高度 |

纹理图、病害叠加图和类别掩膜使用同一裁剪框。剔除帧及裁剪范围记录在 `processed_inputs/crop_manifest.json`。中心裁剪用于减少边缘不稳定区域，不代表完成相机光学标定。

## `segmentation`

| 参数 | 含义 |
| --- | --- |
| `module_dir` | 分割模块目录，保持 `2_seg` |
| `checkpoint` | 随项目提供的 DeepLabV3+ 权重路径 |
| `tta` | 是否启用多尺度和翻转测试时增强，速度更慢 |
| `alpha` | 病害叠加透明度，默认 `0.45` |
| `save_solid` | 是否额外保存单帧纯色类别图 |

标准输出为 `*_overlay.png` 和 `*_mask.png`。类别编号为：0 背景、1 侵蚀、2 裂缝、3 污渍、4 疤痕、5 褶皱。

## `stitching`

| 参数 | 含义 |
| --- | --- |
| `run_superglue` | 是否从输入图重新运行 SuperPoint／SuperGlue |
| `reuse_match_cache` | 是否复用同名匹配缓存；新任务通常设为 `false` |
| `superglue_viz` | 是否保存相邻帧匹配图 |
| `force_cpu` | 是否强制匹配模块使用 CPU |
| `start` / `max_frames` | 选择参与拼接的帧范围；通常分别为 `0` 和 `null` |
| `center_half_width` | 额外中心条带半宽；`null` 表示不额外裁宽 |
| `feather_px` | 纹理拼接羽化宽度；类别掩膜不使用羽化 |
| `blend_mode` | 纹理重叠区域合成方式，默认 `overlay` |
| `preview_pair_index` | 拼接目录中匹配预览对应的相邻帧序号 |
| `accumulate_dx` | 是否累计横向位移 |

### `stitching.matching`

| 参数 | 默认起点 | 含义 |
| --- | --- | --- |
| `resized_width` / `resized_height` | `-1` / `-1` | 匹配尺寸；`-1` 表示使用原尺寸 |
| `superglue` | `indoor` | SuperGlue 权重类型 |
| `match_threshold` | `0.4` | 匹配置信度阈值 |
| `same_side_only` | `true` | 避免左右跨侧匹配 |
| `ransac_type` | `homography` | 几何外点过滤模型 |
| `ransac_thresh` | `1.5` | RANSAC 阈值 |
| `xdiff_threshold_resized` | `10.0` | 匹配点横向差异初筛 |
| `max_abs_dx` | `25.0` | 最大允许横向位移 |
| `min_abs_dy` / `max_abs_dy` | `20.0` / `300.0` | 纵向位移范围 |
| `y_direction` | `auto` | 自动选择主平移聚类更强的方向 |
| `smooth_radius` | `0` | 不使用局部中位数替换异常位移 |

采集方向已知时，可将 `y_direction` 固定为 `positive` 或 `negative`。不要仅为了让流程通过而放宽阈值或增大 `default_dy`；回退位移不能证明拼接正确。

## `quality_control`

质量检查覆盖 RANSAC 后匹配数、主平移聚类内点数、回退位移和平滑替换。默认 `fail_on_error`、`fail_on_fallback` 和 `fail_on_smoothing` 均为 `true`。

报告位于 `stitching/quality_report.json`：

- `passed`：没有超过阈值的错误或警告，仍需抽查接缝；
- `warning`：保留结果，但必须复核匹配图和原始拼接图；
- `failed`：默认终止流程，不将 `final/` 作为可靠结果。

## `postprocessing.common_coverage_crop`

`enabled` 控制是否生成 `final/`。程序查找所有行均完整覆盖的最大矩形，同步裁切纹理、叠加图、类别图和覆盖图。`safety_margin_px` 是安全边距；`extra_crop` 用于额外去除指定边缘像素，默认四边均为 `0`。

## `cylindrical_unwrap`

默认关闭。需要经验圆柱展开时，将 `enabled` 设为 `true`，并按实际情况设置 `focal_length_mm`、`sensor_width_mm` 和 `cable_diameter_mm`。输出位于 `cylindrical/`。

该结果是独立经验几何输出，不参与最终二维拼接，不包含标定板求得的径向／切向光学畸变修正，纵向比例和估计距离不能作为精确测量结果。

## `inputs`：复用已有结果

仅在跳过前序阶段时使用：

| 参数 | 含义 |
| --- | --- |
| `inputs.rectified_dir` | 已有等宽校正图目录 |
| `inputs.segmentation_dir` | 已有单帧病害叠加图和类别掩膜目录 |
| `inputs.match_dir` | 已有匹配缓存目录 |

跳过预处理和分割时，应同时设置相应 `stages` 为 `false`，并保证输入图像一一对应。从原始视频开始的新任务不需要配置 `inputs`。

## `storage`

| 参数 | 含义 |
| --- | --- |
| `runs_dir` | 运行结果根目录，默认 `runs` |
| `cleanup_temporary_on_success` | 成功后是否删除本次任务的 `temporary/` |
