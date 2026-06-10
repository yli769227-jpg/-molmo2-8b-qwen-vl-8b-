# Molmo2-8B vs Qwen3-VL-8B-Instruct 部署与效果对比

> ⚠️ **本仓库已归档(Archived),仅供学习参考,不再维护。**
> 其中的 Gradio 演示脚本默认以 `share=True` + `0.0.0.0` 无鉴权暴露推理 API,并对用户可控 URL 直接发起请求(SSRF 风险)。**请勿将这些脚本部署到公网。** 脚本含硬编码的本机 `/data` 路径,可复现性有限,仅供阅读参考。
>
> **This repository is archived and unmaintained — for reference only.** The Gradio demo scripts expose the inference API without auth (`share=True` + `0.0.0.0`) and fetch user-controlled URLs (SSRF). **Do not deploy them to the public internet.**

> 在同一台 2× NVIDIA A30 (24GB×2, 共 48GB) 服务器上，分别本地部署
> [allenai/Molmo2-8B](https://huggingface.co/allenai/Molmo2-8B) 与
> [Qwen/Qwen3-VL-8B-Instruct](https://modelscope.cn/models/Qwen/Qwen3-VL-8B-Instruct)，
> 均使用 bfloat16 + `device_map="auto"` 跨 2 卡推理，记录部署细节、显存/速度实测与典型能力对比。

部署日期: 2026-05-06 ~ 2026-05-07

---

## 1. 硬件 & 软件栈

| 项 | 值 |
|---|---|
| GPU | 2 × NVIDIA A30 (24GB 各, 共 48GB) |
| CUDA | 12.4 |
| OS | Ubuntu 22.04 |
| 系统盘 `/` | 40GB（紧张，不放权重/venv） |
| 数据盘 `/data` | 500GB（所有模型、venv、缓存都落到这里） |
| Python | 3.11 (uv 管理) |
| torch | 2.6.0+cu124 |
| transformers | 4.57.x |
| 推理精度 | bfloat16 |

两个模型各自一套独立 venv：`/data/molmo2/.venv` 与 `/data/qwen3-vl-8b/.venv`。
HF/ModelScope 缓存独立放在 `/data/hf_cache` 与 `/data/modelscope_cache`。

## 2. 部署对比一览

| 维度 | Molmo2-8B | Qwen3-VL-8B-Instruct |
|---|---|---|
| 来源 | HuggingFace (`allenai/Molmo2-8B`) | ModelScope (`Qwen/Qwen3-VL-8B-Instruct`) |
| 权重存储精度 | float32（HF 上传是 fp32） | bfloat16 |
| 磁盘占用 | **~33 GB** (8 shards) | **~17 GB** (4 shards) |
| 实测 GPU 显存 (bf16, 2 卡) | **~17.8 GB** (8.0 + 9.8) | **~18 GB** (8.0 + 10.0) |
| 模型加载耗时 (冷启动→ready) | ~20 s | ~3.3 s |
| 推理速度 (greedy, 单图) | ~10.6 tok/s | ~15–18 tok/s |
| trust_remote_code | 必须 | 不需要 (transformers 4.57+ 原生) |
| 多图 | 支持 | 支持 |
| 视频输入 | 支持 (torchcodec 0.2.x) | 支持 (内置 video_preprocessor) |
| 中文 prompt | 一般（训练以英文为主） | 原生中文好 |
| 许可证 | Apache-2.0 | Apache-2.0 (8B Instruct) |
| 官方亮点能力 | **指点 (pointing)、计数、长描述** | OCR、文档理解、多模态 Agent、长上下文 |

> Molmo 的 fp32 权重是个坑：`from_pretrained(dtype="auto")` 会按 fp32 加载约 36GB，单卡 24GB 直接 OOM。**必须显式 `torch_dtype=torch.bfloat16`**。

## 3. 显存与吞吐细节

### Molmo2-8B（实测，bf16，device_map=auto）

| GPU | 模块 | 显存 |
|---|---|---|
| cuda:0 | transformer blocks 0–16 | 8.0 GB |
| cuda:1 | transformer blocks 17–35 + vision_backbone + lm_head | 9.8 GB |
| 总计 |  | **17.8 GB / 48 GB** |

推理速度（greedy, max_new_tokens=100, 单张 logo 图）: **~10.6 tok/s**

### Qwen3-VL-8B-Instruct（实测）

| GPU | 模块 | 显存 |
|---|---|---|
| cuda:0 | LLM 前半 | ~8.0 GB |
| cuda:1 | LLM 后半 + ViT + lm_head | ~10.0 GB |
| 总计 |  | **~18 GB / 48 GB** |

推理速度（greedy, max_new_tokens=128, 单图 ~896×896）: **~15–18 tok/s**
模型 ready 时间 ~3.3 s（safetensors mmap，比 HF 的多 shard fp32 快很多）。

## 4. 能力对比 — 典型场景

> 同样 prompt + 同样图片，两模型给出的输出风格差异。

### 4.1 单图描述
- **Qwen3-VL**：自然语言流畅，中英文都好；适合"先描述图片再聊后续"的常规对话场景。
- **Molmo2**：英文输出更紧凑、客观；如果 prompt 提到 `Point to the X`，会输出 `<point>` 坐标标签，下游可直接渲染叠加。

### 4.2 指点 / 计数（Molmo 招牌能力）
Molmo 的输出会带形如 `<points x1=... y1=... ...>cats</points>` 的结构化坐标，归一化到 0–999 像素，乘上原图宽高即可还原。`scripts/app.py` 里有正则解析+PIL 叠加圆点的实现。Qwen3-VL 没有原生 pointing 训练，能告诉你「有几只猫」，但不会精确给坐标。

### 4.3 多图对比
两者都支持把多张图拼到同一条 user message。
- **Molmo2**：长描述/视觉差异列举更细。
- **Qwen3-VL**：偏总结型，`先各自描述再列差异`这类 prompt 答得更干净。

### 4.4 中文 prompt
- **Qwen3-VL**：原生中文，输出语言可控，可直接做中文 caption / 中文 OCR。
- **Molmo2**：可以理解部分中文 prompt 但通常用英文回，中文输出能力弱。

### 4.5 OCR / 文档理解
- **Qwen3-VL**：明显更强（专门做过文档训练，单元格、表头等结构识别正常）。
- **Molmo2**：能读简单文字，复杂表格/手写较弱。

### 4.6 视频
- **Molmo2**：通过 `torchcodec 0.2.1` 解码（不能装最新 0.11，要求 torch 2.7+）。
- **Qwen3-VL**：内置 `video_preprocessor_config.json`，Transformers 自带帧抽样参数，工程上更省心。

## 5. 选型建议

| 场景 | 建议 |
|---|---|
| 中文场景、对话型应用、文档/OCR、Agent 流程 | **Qwen3-VL-8B-Instruct** |
| 需要"指点"输出坐标做下游交互、长描述、英文优先 | **Molmo2-8B** |
| 显存预算紧张（~20 GB 单机两卡） | 都跑得动；Qwen 加载快、磁盘小 |
| 想节省工程心智（无 trust_remote_code、无 torchcodec 版本坑） | **Qwen3-VL** |
| 想要 Apache-2.0 + 完全开源训练栈 | 都满足 |

## 6. 模型权重下载

> 仓库不包含权重文件（~50GB），请按下方命令自行下载到本地缓存目录。

### Molmo2-8B（HuggingFace，建议走 hf-mirror）

- 模型主页：https://huggingface.co/allenai/Molmo2-8B
- 国内镜像：https://hf-mirror.com/allenai/Molmo2-8B
- 大小：~33 GB（8 shards，fp32 权重，推理时 cast 到 bf16）

```bash
# 走 hf-mirror + hf_transfer 多线程，实测 ~45 MB/s，约 12 分钟
HF_ENDPOINT=https://hf-mirror.com \
HF_HOME=/data/hf_cache \
HF_HUB_ENABLE_HF_TRANSFER=1 \
huggingface-cli download allenai/Molmo2-8B --max-workers 4

# 下载完后默认落在
# $HF_HOME/hub/models--allenai--Molmo2-8B/snapshots/<commit>/
```

### Qwen3-VL-8B-Instruct（ModelScope，国内更稳）

- 模型主页：https://modelscope.cn/models/Qwen/Qwen3-VL-8B-Instruct
- HuggingFace 镜像：https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct
- 大小：~17 GB（4 shards safetensors，bf16 权重）

```bash
pip install modelscope
modelscope download \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --local_dir /data/modelscope_cache/Qwen/Qwen3-VL-8B-Instruct
```

如果偏好 HuggingFace：
```bash
HF_ENDPOINT=https://hf-mirror.com \
HF_HOME=/data/hf_cache \
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct
```

下载完成后修改 `qwen3-vl-8b/scripts/*.py` 里的 `MODEL_PATH` 指向你本地的实际路径即可。

## 7. 零售场景实测报告（Molmo2-8B）

[`molmo2-8b/Molmo2-8B_零售场景能力评测报告.pdf`](molmo2-8b/Molmo2-8B_零售场景能力评测报告.pdf) 是一份零售业务侧的实测报告，重点验证了 Molmo2-8B 的 **指点 (pointing)** 能力在货架陈列、商品定位等场景下的表现。

> ⚠️ **报告并不完整**，目前主要覆盖 pointing 一项；其他能力维度待补。
>
> **已知约束**：评测时 `max_new_tokens` 单次上限设为 **200**——超过该值后模型输出会显著退化（截断、重复或乱序），所以报告中的所有用例都是在「短输出」配置下跑出来的。后续如果要测长描述/长链路推理，需要先解决长输出退化问题。

## 8. 目录结构

```
.
├── README.md                          ← 本文档：对比总览
├── molmo2-8b/
│   ├── DEPLOYMENT.md                  ← Molmo2 完整部署文档（含踩坑）
│   ├── Molmo2-8B_零售场景能力评测报告.pdf ← 零售场景 pointing 能力实测(max_new_tokens=200)
│   └── scripts/
│       ├── smoke_test.py              ← 单图推理验证
│       ├── capabilities_test.py       ← 指点/计数/多图/长描述四组测试
│       └── app.py                     ← Gradio 前端，含 <points> 叠加
└── qwen3-vl-8b/
    ├── DEPLOYMENT.md                  ← Qwen3-VL 完整部署文档（含踩坑）
    └── scripts/
        ├── smoke_test.py              ← 单图推理验证
        └── app.py                     ← Gradio 前端，三 Tab（单图/URL/对比）
```

## 9. 复现入口

```bash
# Molmo2
source /data/molmo2/.venv/bin/activate
HF_HOME=/data/hf_cache python molmo2-8b/scripts/smoke_test.py
HF_HOME=/data/hf_cache python molmo2-8b/scripts/capabilities_test.py
HF_HOME=/data/hf_cache python molmo2-8b/scripts/app.py        # → http://0.0.0.0:7860

# Qwen3-VL
source /data/qwen3-vl-8b/.venv/bin/activate
python qwen3-vl-8b/scripts/smoke_test.py
python qwen3-vl-8b/scripts/app.py                              # → http://0.0.0.0:7860
```

详细的环境变量、版本约束、镜像源等见各自的 `DEPLOYMENT.md`。
