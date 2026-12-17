# 语音增强指标计算

命令行入口为 `evaluate.py`。指标计算模块位于 `metrics/`，DNSMOS 模型位于 `models/`。

首次配置 CPU 环境时，在工具目录里用 `tools` Conda 环境安装依赖。

```bash
cd 'speech enhancement metrics'
conda run -n tools python -m pip install -r requirements.txt
```

## 用法

### 单对音频

```bash
conda run -n tools python evaluate.py \
  --reference clean.wav --enhanced enhanced.wav
```

### 批量计算并保存 CSV

```bash
conda run -n tools python evaluate.py \
  --reference data/clean --enhanced data/enhanced --output scores.csv
```

批量模式递归扫描增强目录，并在参考目录中查找相同相对路径的音频。例如，`enhanced/speaker1/001.wav` 对应 `clean/speaker1/001.wav`。支持 WAV、FLAC、OGG、MP3、AIFF 和 AU，具体解码由 `libsndfile` 提供。

### 使用 Kaldi `wav.scp` 清单

清单每行包含一个 utterance ID 和一个音频文件路径，路径可以含空格。相对路径优先按清单所在目录解析，找不到时再按当前工作目录解析。

```text
utt001 /data/speech/001.wav
utt002 audio/002.wav
```

```bash
conda run -n tools python evaluate.py \
  --reference clean.scp --enhanced enhanced.scp --output scores.csv
```

两个清单按 ID 配对。CSV 按增强清单的顺序输出，`file` 列填写 utterance ID。参考清单缺少某个 ID 时，该行的配对指标留空，工具报告错误并继续处理其他音频。清单目前支持文件路径条目。

### 单独选择指标

`--metrics` 可以指定一个或多个指标。可选名称为 `si-sdr`、`pesq-wb`、`pesq-nb`、`stoi`、`estoi` 和 `dnsmos`，CSV 只输出所选指标的分数列。

```bash
conda run -n tools python evaluate.py \
  --reference clean.wav --enhanced enhanced.wav --metrics stoi
```

单独计算 DNSMOS 时，只需提供增强音频。

```bash
conda run -n tools python evaluate.py \
  --enhanced data/enhanced --metrics dnsmos --output dnsmos.csv
```

`--enhanced` 也可以直接指定 `enhanced.scp`。

### 使用 NVIDIA GPU

`--device cuda` 可将 SI-SDR、STOI、ESTOI 和 DNSMOS 的计算交给 GPU。SI-SDR、STOI、ESTOI 需要 `cupy-cuda12x`。DNSMOS 需要带 `CUDAExecutionProvider` 的 `onnxruntime-gpu`，可以用 `onnxruntime-gpu[cuda,cudnn]` 配置 CUDA 和 cuDNN 运行库。同一环境只安装 `onnxruntime` 和 `onnxruntime-gpu` 中的一个，两个发行包提供同名的 Python 模块。

```bash
conda run -n tools python evaluate.py \
  --reference clean.scp --enhanced enhanced.scp --output scores.csv --device cuda
```

单独算 DNSMOS 时，可使用 `--metrics dnsmos --device cuda`。PESQ-WB、PESQ-NB、音频重采样和 STOI 的静音帧筛选在 CPU 上运行。可以通过 `CUDA_VISIBLE_DEVICES` 选择 CUDA 设备。

### 批量并行计算

目录或 SCP 清单可以用 `--jobs 4` 同时处理最多 4 个 CPU 评分任务。CPU 端只算 SI-SDR、STOI 或 ESTOI 时使用线程池，包含 PESQ 或 CPU DNSMOS 时使用进程池。混合 CPU/CUDA 评分时，CPU 任务与复用同一个 CUDA 模型的 GPU 任务并行执行。CSV 按输入顺序写出。

`--dnsmos-threads 8` 可提高 CPU DNSMOS 的 P.835 每进程线程上限。默认上限为 4，实际线程数按可用 CPU 和并行任务数分配。单独跑 DNSMOS 或和其他指标一起跑时均可使用。

单对长录音的 PESQ 有至少 5 个非全静音片段时，`--jobs` 也可以并行给这些片段评分。单选 PESQ-WB、单选 PESQ-NB 或同时选择两项均可使用。

```bash
conda run -n tools python evaluate.py \
  --reference clean.scp --enhanced enhanced.scp --output scores.csv --jobs 4
```

### 分别计算宽带和窄带 PESQ

默认 CSV 同时包含 `pesq-wb`（16 kHz 宽带）和 `pesq-nb`（8 kHz 窄带）。只想计算这两项时，可以指定 `--metrics pesq-wb pesq-nb`。单独选择其中一项时，只输出对应的分数列。

```bash
conda run -n tools python evaluate.py \
  --reference clean.wav --enhanced enhanced.wav --metrics pesq-wb pesq-nb
```

旧命令中的 `--metrics pesq` 仍输出单列 `pesq`，默认使用宽带模式。`--pesq-mode nb` 仍可为这一列选择窄带模式。

## 音频处理与输出

- SI-SDR 去均值后以 dB 输出。SI-SDR 和 STOI、ESTOI 使用对齐到参考采样率的音频。
- PESQ 对超过 12 秒的录音均匀分段，按有效片段的时长加权平均。软件跳过全静音或 PESQ 判定为无语音的参考片段。
- 所有指标都将多声道取均值为单声道。参考和增强音频需要在时间上已对齐。采样率不同时，工具重采样并允许原始时长有一个低采样率采样点以内的舍入差异。
- DNSMOS 使用 SOXR HQ 将音频重采样到 16 kHz，并用本地 ONNX 模型推理。短音频按参考实现重复补齐，内容相同的窗口复用预测结果，平均值仍按原窗口数计算。四列分别为 P.808 主观质量预测、P.835 语音质量（SIG）、背景噪声质量（BAK）和整体质量（OVRL）。[Microsoft DNS Challenge 模型与实现](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS)
- CSV 默认输出到标准输出。各列的算术平均值及有效文件数显示在标准错误流。某项计算失败时，对应单元格留空，其他文件继续计算，命令返回非零退出码。
