# Qwen3-VL-8B-Instruct 部署文档

部署日期: 2026-05-07
机器: 2× NVIDIA A30 (24GB 各, 共 48GB)，CUDA 12.4，Ubuntu 22.04

## 模型概况

| 项 | 值 |
|---|---|
| 模型 | [Qwen/Qwen3-VL-8B-Instruct](https://modelscope.cn/models/Qwen/Qwen3-VL-8B-Instruct) |
| 架构 | Qwen3 LLM + 自研 ViT (vision encoder) |
| 参数量 | 8B 量级 |
| 部署精度 | **bfloat16** (推理) |
| 总磁盘占用 | ~17 GB (4 shards safetensors) |
| 来源 | ModelScope (国内拉取更稳) |
| 多模态能力 | 单图 / 多图 / 视频 / OCR / 长上下文 |

## 部署位置

```
/data/qwen3-vl-8b/
├── .venv/                       # Python 3.11 venv (uv 管理，与 Molmo2 隔离)
├── scripts/
│   ├── smoke_test.py            # 单图推理验证
│   └── app.py                   # Gradio 三 Tab 前端 (单图/URL/对比)
├── download.log
└── app.log

/data/modelscope_cache/Qwen/Qwen3-VL-8B-Instruct/
├── model-0000{1..4}-of-00004.safetensors
├── config.json / generation_config.json
├── tokenizer.json / vocab.json / merges.txt
├── chat_template.json
├── preprocessor_config.json     # 图像预处理
└── video_preprocessor_config.json # 视频预处理（含帧抽样配置）
```

## 软件栈

```
Python              3.11.x  (uv 管理)
torch               2.6.0+cu124
transformers        4.57.x   (含 Qwen3VL 支持)
qwen-vl-utils       最新     (官方提供的 process_vision_info)
accelerate          最新
gradio              5.x
modelscope          (用于下载)
```

## 显存占用（实测 bf16，device_map="auto"）

| GPU | 用途 | 显存 |
|---|---|---|
| cuda:0 | LLM 前半 | ~8.0 GB |
| cuda:1 | LLM 后半 + ViT + lm_head | ~10.0 GB |
| 总计 |  | ~18 GB / 48 GB |

加载耗时（冷启动到 ready）: **~3.3 s**（权重在本地 NVMe / safetensors mmap）
推理速度（greedy, max_new_tokens=128, 单图~896×896）: 约 **15–18 tok/s**

## 使用方法

### 1. 激活环境

```bash
source /data/qwen3-vl-8b/.venv/bin/activate
# 或直接调用解释器
/data/qwen3-vl-8b/.venv/bin/python <script.py>
```

### 2. 最小推理示例（单图）

```python
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from qwen_vl_utils import process_vision_info

MODEL_PATH = "/data/modelscope_cache/Qwen/Qwen3-VL-8B-Instruct"

processor = AutoProcessor.from_pretrained(MODEL_PATH)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model.eval()

messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": "file:///data/molmo2/test_images/cat.jpg"},
        {"type": "text",  "text": "Describe this image in one sentence."},
    ],
}]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
image_inputs, video_inputs = process_vision_info(messages)
inputs = processor(
    text=[text],
    images=image_inputs,
    videos=video_inputs,
    padding=True,
    return_tensors="pt",
).to(model.device)

with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
gen = out[0, inputs["input_ids"].size(1):]
print(processor.decode(gen, skip_special_tokens=True))
```

### 3. 跑现成 smoke test

```bash
/data/qwen3-vl-8b/.venv/bin/python /data/qwen3-vl-8b/scripts/smoke_test.py
```

### 4. 启动 Gradio Web UI

```bash
/data/qwen3-vl-8b/.venv/bin/python /data/qwen3-vl-8b/scripts/app.py
# 监听 0.0.0.0:7860, 同时给出 *.gradio.live 公网共享链接（一周有效）
```

UI 提供三个 Tab：
- **Single Image**：上传 1 张图片 + prompt
- **URL 输入**：1–4 个图片 URL 拼接到同一条消息
- **Compare**：上传 2–4 张图，做多图对比 QA

### 5. 多图 / 视频输入

`qwen-vl-utils.process_vision_info` 接受 `image` / `video` 字段，支持本地 `file://` 路径、`http(s)://` URL，video 还支持帧抽样参数（见官方 README）。

## 关键踩坑笔记

1. **来源选 ModelScope 而非 HuggingFace**
   国内直拉 HF 速度不稳，HF 镜像也偶尔限流。Qwen 系列 ModelScope 是一手仓，下载更顺：
   ```bash
   pip install modelscope
   modelscope download --model Qwen/Qwen3-VL-8B-Instruct \
     --local_dir /data/modelscope_cache/Qwen/Qwen3-VL-8B-Instruct
   ```

2. **`qwen_vl_utils` 必须装**
   官方 chat 模板里图像/视频的占位符要靠 `process_vision_info` 解析为 PIL/张量。少了它会报「图片字段未识别」之类的错。

3. **`process_vision_info` 不接 PIL，要 file:// 或 URL**
   Gradio 上传得到的是 PIL，先存成临时 png 再传 `file://path`，否则会触发预处理路径校验异常。`scripts/app.py` 里 `_save_tmp` 就是干这个的。

4. **dtype 必须 bfloat16**
   不显式指定会按 float32 加载（~32GB），即便 device_map="auto" 也会爆掉单卡。

5. **transformers 版本**
   需要 4.57+ 才内置 `Qwen3VL` 配置；旧版本会回退到 trust_remote_code 路径，行为不一致。

## 重建环境（从零）

```bash
mkdir -p /data/qwen3-vl-8b && cd /data/qwen3-vl-8b
uv venv --python 3.11 .venv

export UV_CACHE_DIR=/data/uv_cache
uv pip install --python /data/qwen3-vl-8b/.venv/bin/python \
  torch torchvision --index-url https://download.pytorch.org/whl/cu124

uv pip install --python /data/qwen3-vl-8b/.venv/bin/python \
  "transformers>=4.57" accelerate qwen-vl-utils gradio requests modelscope

# 下载权重 (~17 GB)
/data/qwen3-vl-8b/.venv/bin/modelscope download \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --local_dir /data/modelscope_cache/Qwen/Qwen3-VL-8B-Instruct
```
