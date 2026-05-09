"""Molmo2-8B capabilities test: pointing, counting, multi-image, long caption."""
import os
import time
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL_ID = "allenai/Molmo2-8B"
IMG_DIR = "/data/molmo2/test_images"


def banner(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def load_model():
    print(f"torch={torch.__version__}  devices={torch.cuda.device_count()}")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(
        MODEL_ID, trust_remote_code=True, padding_side="left",
    )
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    print(f"model loaded in {time.time()-t0:.1f}s")
    return processor, model


def run(processor, model, content, label, max_new_tokens=300):
    banner(label)
    for c in content:
        if c["type"] == "image":
            print(f"  [image]  {c['_path']}  size={c['image'].size}")
        else:
            print(f"  [text]   {c['text']}")

    messages = [{"role": "user", "content": content}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=True, padding=True,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    t0 = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen = out[0, inputs["input_ids"].size(1):]
    text = processor.tokenizer.decode(gen, skip_special_tokens=True)
    dt = time.time() - t0
    print(f"\n[{gen.numel()} tokens in {dt:.1f}s, {gen.numel()/dt:.1f} tok/s]")
    print("--- OUTPUT ---")
    print(text)


def img(path):
    full = os.path.join(IMG_DIR, path)
    obj = Image.open(full).convert("RGB")
    return {"type": "image", "image": obj, "_path": path}


def text(s):
    return {"type": "text", "text": s}


def main():
    processor, model = load_model()

    # Test 1: Pointing — Molmo's signature capability
    run(processor, model,
        [text("Point to the cats."), img("cats.png")],
        "TEST 1 — POINTING (cats.png, 2 cats)")

    # Test 2: Counting + pointing
    run(processor, model,
        [text("How many cats are in this image? Point to each one."), img("cats.png")],
        "TEST 2 — COUNTING (cats.png)")

    # Test 3: Multi-image comparison
    run(processor, model,
        [text("Compare the cats in these two images. What are the visual differences?"),
         img("cats.png"),
         img("pipeline-cat-chonk.jpeg")],
        "TEST 3 — MULTI-IMAGE COMPARISON",
        max_new_tokens=400)

    # Test 4: Long caption / structured description
    run(processor, model,
        [text("Describe this image in detail, including all objects, their positions, and the overall scene."),
         img("coco_sample.png")],
        "TEST 4 — LONG CAPTION (coco_sample.png)",
        max_new_tokens=500)

    print("\n" + "=" * 70)
    print("  ALL TESTS DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
