import os
import time
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL_ID = "allenai/Molmo2-8B"
SNAP = "/data/hf_cache/hub/models--allenai--Molmo2-8B/snapshots/e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b"
IMG = os.path.join(SNAP, "molmo_2_logo_RGB.png")

print(f"torch={torch.__version__}  cuda={torch.cuda.is_available()}  devices={torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    print(f"  cuda:{i} -> {torch.cuda.get_device_name(i)}  free={torch.cuda.mem_get_info(i)[0]/1e9:.1f}GB")

t0 = time.time()
print("\n[1/3] loading processor ...")
processor = AutoProcessor.from_pretrained(
    MODEL_ID, trust_remote_code=True, padding_side="left",
)
print(f"  done in {time.time()-t0:.1f}s")

t0 = time.time()
print("\n[2/3] loading model in bfloat16, device_map=auto ...")
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model.eval()
print(f"  done in {time.time()-t0:.1f}s")
print(f"  model device map: {getattr(model, 'hf_device_map', '<n/a>')}")
for i in range(torch.cuda.device_count()):
    used = (torch.cuda.mem_get_info(i)[1] - torch.cuda.mem_get_info(i)[0]) / 1e9
    print(f"  cuda:{i} mem used after load: {used:.2f} GB")

print("\n[3/3] running inference on:", IMG)
img = Image.open(IMG).convert("RGB")
print(f"  image size: {img.size}")

messages = [{
    "role": "user",
    "content": [
        {"type": "text", "text": "Describe this image in one sentence."},
        {"type": "image", "image": img},
    ],
}]

inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_tensors="pt", return_dict=True, padding=True,
)
inputs = {k: v.to(model.device) for k, v in inputs.items()}
print(f"  input_ids shape: {inputs['input_ids'].shape}")

t0 = time.time()
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    out = model.generate(**inputs, max_new_tokens=100, do_sample=False)
gen_ids = out[0, inputs["input_ids"].size(1):]
text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
dt = time.time() - t0
print(f"  generated {gen_ids.numel()} tokens in {dt:.1f}s ({gen_ids.numel()/dt:.1f} tok/s)")

print("\n===== MODEL OUTPUT =====")
print(text)
print("========================")
