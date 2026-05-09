# Molmo2-8B 部署文档

部署日期: 2026-05-06
机器: 2× NVIDIA A30 (24GB 各)，CUDA 12.4，Ubuntu 22.04

## 模型概况

| 项 | 值 |
|---|---|
| 模型 | [allenai/Molmo2-8B](https://huggingface.co/allenai/Molmo2-8B) |
| 架构 | Qwen3-8B + SigLIP 2 (vision) |
| 参数量 | 8.66B |
| 权重精度（HF 上传） | float32 |
| 部署精度 | **bfloat16** (推理) |
| 总磁盘占用 | ~33 GB (8 shards) |
| 许可证 | Apache-2.0 |
| 仓库代码 | https://github.com/allenai/molmo2 (HEAD f3cb108) |

## 部署位置

```
/data/molmo2/
├── .venv/                      # Python 3.11 venv (uv 管理)
├── repo/                       # allenai/molmo2 源码 git clone
├── scripts/
│   └── smoke_test.py           # 单图推理验证脚本
├── ffmpeg_libs/                # 软链接目录（torchcodec 0.2 暂不需要，保留以备升级）
├── download.log                # 模型下载日志
└── DEPLOYMENT.md               # 本文档

/data/hf_cache/                 # HuggingFace 缓存根 (HF_HOME)
└── hub/models--allenai--Molmo2-8B/
    ├── blobs/                  # 实际权重 blob (内容寻址)
    └── snapshots/e28fa285.../  # 软链接到 blob，常用入口

/data/uv_cache/                 # uv 包缓存 (UV_CACHE_DIR)
```

## 软件栈

```
Python      3.11.15 (uv 管理)
torch       2.6.0+cu124
transformers 4.57.6
torchcodec  0.2.1   ← 必须匹配 torch 2.6，最新版 0.11.1 要求 torch 2.7+
decord      3.3.0   ← PyPI 包名是 decord2，import 名是 decord
av          17.0.1
accelerate  最新
```

## 显存占用（实测 bf16，device_map="auto"）

| GPU | 用途 | 显存 |
|---|---|---|
| cuda:0 | transformer blocks 0–16 | 8.0 GB |
| cuda:1 | transformer blocks 17–35 + vision_backbone + lm_head | 9.8 GB |
| 总计 |  | 17.8 GB / 48 GB |

推理速度（greedy, max_new_tokens=100）: 约 **10.6 tok/s**

## 使用方法

### 1. 激活环境

```bash
source /data/molmo2/.venv/bin/activate

# 或者直接调用解释器
/data/molmo2/.venv/bin/python <script.py>
```

### 2. 必要环境变量

```bash
export HF_HOME=/data/hf_cache              # 模型缓存指向大盘
export HF_ENDPOINT=https://hf-mirror.com   # 国内镜像（可选，仅下载/更新模型时需要）
export HF_HUB_ENABLE_HF_TRANSFER=1         # Rust 多线程下载加速（可选）
```

### 3. 最小推理示例（单图）

```python
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL_ID = "allenai/Molmo2-8B"

processor = AutoProcessor.from_pretrained(
    MODEL_ID, trust_remote_code=True, padding_side="left",
)

# 关键：必须显式 torch_dtype=torch.bfloat16
# config.json 默认 dtype=float32，不显式指定会按 fp32 加载（~36GB）超单卡显存
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model.eval()

img = Image.open("your_image.jpg").convert("RGB")

messages = [{
    "role": "user",
    "content": [
        {"type": "text",  "text": "Describe this image."},
        {"type": "image", "image": img},
    ],
}]

inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_tensors="pt", return_dict=True, padding=True,
)
inputs = {k: v.to(model.device) for k, v in inputs.items()}

with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    out = model.generate(**inputs, max_new_tokens=200, do_sample=False)

gen = out[0, inputs["input_ids"].size(1):]
print(processor.tokenizer.decode(gen, skip_special_tokens=True))
```

### 4. 跑现成 smoke test

```bash
HF_HOME=/data/hf_cache /data/molmo2/.venv/bin/python /data/molmo2/scripts/smoke_test.py
```

预期最后输出形如:
```
===== MODEL OUTPUT =====
The image features a logo with a pink cross-like symbol ...
========================
```

### 5. 多图 / 视频输入

API 同上，content 数组里放多个 image，或 type=video（chat_template 会自动拼 `<|image|>` / `<|video|>` 标记）：

```python
content = [
    {"type": "text",  "text": "Compare these two images."},
    {"type": "image", "image": img1},
    {"type": "image", "image": img2},
]
```

视频输入需要 `torchcodec` 解码（已装 0.2.1），传 video URL 或本地路径。

## 关键踩坑笔记

1. **torchcodec 版本必须配合 torch**
   `torchcodec >=0.0.7` 没指定上限，默认装 0.11.1 但需要 torch 2.7+。
   torch 2.6 必须用 `torchcodec 0.2.x`：
   ```bash
   uv pip install --python /data/molmo2/.venv/bin/python "torchcodec>=0.2,<0.3" --force-reinstall
   uv pip install --python /data/molmo2/.venv/bin/python decord2  # force-reinstall 会顺手卸掉 decord2
   ```

2. **APT 镜像源**
   原 `mirrors.ivolces.com` DNS 解析不通，已改为清华源：
   ```bash
   sudo sed -i 's|http://mirrors.ivolces.com/ubuntu/|https://mirrors.tuna.tsinghua.edu.cn/ubuntu/|g' /etc/apt/sources.list
   ```
   备份在 `/etc/apt/sources.list.bak`。

3. **FFmpeg 系统包**
   `ffmpeg 4.4.2-0ubuntu0.22.04.1` 已装。torchcodec 0.2 兼容 FFmpeg 4–7，无需额外操作。
   若以后升级到 torchcodec 0.5+ 需要 FFmpeg 5/6/7/8，可参考 `/data/molmo2/ffmpeg_libs/` 里基于 `av` 包的软链接 hack（创建了纯名→mangled 名的符号链接，配合 `LD_LIBRARY_PATH` 使用）。

4. **dtype 必须显式指定**
   `config.json` 里 `"dtype": "float32"`，从 `from_pretrained` 用 `dtype="auto"` 会按 fp32 加载占 36GB。
   推理务必传 `torch_dtype=torch.bfloat16`（注：transformers 4.57+ 提示 `torch_dtype` 即将废弃，未来用 `dtype=`）。

5. **decord 包名歧义**
   PyPI 装的包叫 `decord2`，但 Python `import decord`（不是 `import decord2`）。

## 模型下载（如需重新拉取或换机器）

```bash
HF_ENDPOINT=https://hf-mirror.com \
HF_HOME=/data/hf_cache \
HF_HUB_ENABLE_HF_TRANSFER=1 \
/data/molmo2/.venv/bin/huggingface-cli download allenai/Molmo2-8B --max-workers 4
```

实测速率: **~45 MB/s** (hf-mirror + hf_transfer)，33GB 约 12 分钟。

## 重建环境（从零）

```bash
# 1. 装 uv 管理的 Python 3.11
uv python install 3.11

# 2. 建 venv
mkdir -p /data/molmo2 && cd /data/molmo2
uv venv --python 3.11 .venv

# 3. 装 torch (CUDA 12.4)
export UV_CACHE_DIR=/data/uv_cache
uv pip install --python /data/molmo2/.venv/bin/python \
  torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 4. 克隆并装 molmo2 包（不带 [all] extras，只要推理）
git clone https://github.com/allenai/molmo2.git repo
cd repo
uv pip install --python /data/molmo2/.venv/bin/python -e .

# 5. 修正 torchcodec 版本（pyproject 没指定上限，默认装的太新）
uv pip install --python /data/molmo2/.venv/bin/python "torchcodec>=0.2,<0.3" --force-reinstall
uv pip install --python /data/molmo2/.venv/bin/python decord2

# 6. 加速下载工具
uv pip install --python /data/molmo2/.venv/bin/python hf_transfer

# 7. 下载权重 (35GB)
HF_ENDPOINT=https://hf-mirror.com HF_HOME=/data/hf_cache HF_HUB_ENABLE_HF_TRANSFER=1 \
  /data/molmo2/.venv/bin/huggingface-cli download allenai/Molmo2-8B --max-workers 4
```
