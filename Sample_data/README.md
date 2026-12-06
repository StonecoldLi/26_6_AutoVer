# 待处理视频

将待处理视频放入本目录，例如 `site01.mp4`，然后复制 `configs/workflow.complete_example.json` 并修改：

```json
"run_name": "site01"
```

```json
"video": "../Sample_data/site01.mp4"
```

视频路径相对于 `1_auto_preprocessing/` 解析。每个任务处理一个连续区段，原始视频和处理结果均不纳入版本控制。
