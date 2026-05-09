import os
import time
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from qwen_vl_utils import process_vision_info

MODEL_PATH = "/data/modelscope_cache/Qwen/Qwen3-VL-8B-Instruct"
IMG = "/data/molmo2/test_images/cat.jpg"

print(f"torch={torch.__version__}  cuda={torch.cuda.is_available()}  devices={torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    print(f"  cuda:{i} -> {torch.cuda.get_device_name(i)}  free={torch.cuda.mem_get_info(i)[0]/1e9:.1f}GB")

t0 = time.time()
print("\n[1/3] loading processor ...")
processor = AutoProcessor.from_pretrained(MODEL_PATH)
print(f"  done in {time.time()-t0:.1f}s")

t0 = time.time()
print("\n[2/3] loading model in bfloat16, device_map=auto ...")
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_PATH,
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
messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": f"file://{IMG}"},
        {"type": "text", "text": "Describe this image in one sentence."},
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
)
inputs = inputs.to(model.device)
print(f"  input_ids shape: {inputs['input_ids'].shape}")

t0 = time.time()
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
gen_ids = out[0, inputs["input_ids"].size(1):]
output_text = processor.decode(gen_ids, skip_special_tokens=True)
dt = time.time() - t0
print(f"  generated {gen_ids.numel()} tokens in {dt:.1f}s ({gen_ids.numel()/dt:.1f} tok/s)")

print("\n===== MODEL OUTPUT =====")
print(output_text)
print("========================")
