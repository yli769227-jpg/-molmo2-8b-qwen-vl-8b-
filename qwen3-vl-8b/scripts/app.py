"""Qwen3-VL-8B-Instruct Gradio frontend.

Tabs:
- Single Image: upload 1 image
- URL Input: 1-4 image URLs
- Compare: upload 2-4 images, multi-image QA
"""
import io
import os
import time
import ipaddress
import logging
import socket
from urllib.parse import urlparse
import requests
import torch
import gradio as gr
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from qwen_vl_utils import process_vision_info

MODEL_PATH = "/data/modelscope_cache/Qwen/Qwen3-VL-8B-Instruct"

print(f"[startup] torch={torch.__version__}  devices={torch.cuda.device_count()}")
t0 = time.time()
print("[startup] loading processor ...")
processor = AutoProcessor.from_pretrained(MODEL_PATH)
print("[startup] loading model (bf16, device_map=auto) ...")
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model.eval()
print(f"[startup] ready in {time.time()-t0:.1f}s")


def _save_tmp(img: Image.Image, idx: int) -> str:
    """qwen-vl-utils expects file:// or http URLs; persist PIL to a tmp path."""
    path = f"/tmp/qwen_vl_demo_{os.getpid()}_{idx}.png"
    img.convert("RGB").save(path)
    return f"file://{path}"


def generate(content, max_new_tokens, do_sample, temperature):
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)
    kwargs = dict(max_new_tokens=int(max_new_tokens))
    if do_sample:
        kwargs.update(do_sample=True, temperature=float(temperature))
    else:
        kwargs.update(do_sample=False)
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, **kwargs)
    gen = out[0, inputs["input_ids"].size(1):]
    out_text = processor.decode(gen, skip_special_tokens=True)
    return out_text, gen.numel(), time.time() - t0


def run_single(image, prompt, max_new_tokens, do_sample, temperature):
    if image is None:
        return "Please upload an image.", ""
    if not prompt or not prompt.strip():
        return "Please enter a prompt.", ""
    img_url = _save_tmp(image, 0)
    content = [
        {"type": "image", "image": img_url},
        {"type": "text",  "text": prompt.strip()},
    ]
    text, n_tok, dt = generate(content, max_new_tokens, do_sample, temperature)
    info = f"{n_tok} tokens / {dt:.1f}s ({n_tok/dt:.1f} tok/s)"
    return text, info


log = logging.getLogger("app")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# SSRF guard: user-supplied image URLs are fetched server-side, so restrict them to
# http(s) targets that resolve to public IPs only. Blocks loopback / RFC1918 / link-local
# (incl. cloud metadata 169.254.169.254) / reserved ranges, re-validates every redirect hop,
# and caps the response size to avoid memory exhaustion.
_MAX_IMAGE_BYTES = 25 * 1024 * 1024
_MAX_REDIRECTS = 3


def _assert_public_url(url):
    parts = urlparse(url)
    if parts.scheme not in ("http", "https"):
        raise ValueError(f"blocked non-http(s) scheme: {parts.scheme!r}")
    host = parts.hostname
    if not host:
        raise ValueError("blocked URL with no host")
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as e:
        raise ValueError(f"cannot resolve host {host!r}: {e}")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_multicast or ip.is_reserved or ip.is_unspecified):
            raise ValueError(f"blocked SSRF target {host!r} -> {ip} (non-public address)")
    return True


def fetch_image(url):
    url = url.strip()
    if not url:
        raise ValueError("empty URL")
    headers = {"User-Agent": "Mozilla/5.0 (Qwen3VL-Demo)"}
    current = url
    for hop in range(_MAX_REDIRECTS + 1):
        # NOTE: getaddrinfo here + requests re-resolving leaves a small DNS-rebinding window;
        # acceptable for a demo. Pin to the validated IP if this is ever exposed to real traffic.
        _assert_public_url(current)
        log.info("fetch_image hop=%d GET %s", hop, current)
        r = requests.get(current, headers=headers, timeout=20, stream=True,
                         allow_redirects=False)
        if r.is_redirect or r.status_code in (301, 302, 303, 307, 308):
            loc = r.headers.get("Location")
            r.close()
            if not loc:
                raise ValueError("redirect without Location header")
            current = requests.compat.urljoin(current, loc)
            continue
        r.raise_for_status()
        buf = io.BytesIO()
        total = 0
        for chunk in r.iter_content(8192):
            total += len(chunk)
            if total > _MAX_IMAGE_BYTES:
                r.close()
                raise ValueError(f"image exceeds {_MAX_IMAGE_BYTES}-byte cap")
            buf.write(chunk)
        r.close()
        log.info("fetch_image ok bytes=%d url=%s", total, current)
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    raise ValueError(f"too many redirects (>{_MAX_REDIRECTS})")


def run_url(urls_text, prompt, max_new_tokens, do_sample, temperature):
    if not urls_text or not urls_text.strip():
        return "Please paste at least one image URL.", ""
    if not prompt or not prompt.strip():
        return "Please enter a prompt.", ""
    raw_lines = [u.strip() for u in urls_text.splitlines() if u.strip()]
    if not raw_lines:
        return "Please paste at least one image URL.", ""
    if len(raw_lines) > 4:
        return f"At most 4 URLs supported, got {len(raw_lines)}.", ""
    content = [{"type": "text", "text": prompt.strip()}]
    errors = []
    fetched = 0
    for i, u in enumerate(raw_lines, 1):
        try:
            img = fetch_image(u)
            content.append({"type": "image", "image": _save_tmp(img, i)})
            fetched += 1
        except Exception as e:
            errors.append(f"  URL {i}: {e}")
    if fetched == 0:
        return "Failed to fetch any URL:\n" + "\n".join(errors), ""
    text, n_tok, dt = generate(content, max_new_tokens, do_sample, temperature)
    info = f"{fetched} image(s), {n_tok} tokens / {dt:.1f}s ({n_tok/dt:.1f} tok/s)"
    if errors:
        info += "  |  fetch errors: " + "; ".join(errors)
    return text, info


def run_compare(image1, image2, image3, image4, prompt, max_new_tokens, do_sample, temperature):
    imgs = [im for im in (image1, image2, image3, image4) if im is not None]
    if len(imgs) < 2:
        return "Please upload at least 2 images.", ""
    if not prompt or not prompt.strip():
        return "Please enter a prompt.", ""
    content = [{"type": "text", "text": prompt.strip()}]
    for i, im in enumerate(imgs, 1):
        content.append({"type": "image", "image": _save_tmp(im, i)})
    text, n_tok, dt = generate(content, max_new_tokens, do_sample, temperature)
    info = f"{len(imgs)} images, {n_tok} tokens / {dt:.1f}s ({n_tok/dt:.1f} tok/s)"
    return text, info


SINGLE_EXAMPLES = [
    "Describe this image in one sentence.",
    "Describe this image in detail, including all objects, their positions, and the overall scene.",
    "What is the most prominent object in this image?",
    "Read all text visible in this image.",
    "Count the people in this image.",
]

COMPARE_EXAMPLES = [
    "Compare these images. What are the visual differences?",
    "Which image has more people?",
    "What is the same between these images, and what is different?",
    "Describe each image briefly, then list the key differences.",
]


with gr.Blocks(title="Qwen3-VL-8B Demo") as demo:
    gr.Markdown("# Qwen3-VL-8B-Instruct  ·  Vision-Language Demo\nLocal deploy on 2× A30 (bf16). Upload image(s), ask anything.")

    with gr.Tabs():
        # ===== Single Image =====
        with gr.Tab("Single Image"):
            with gr.Row():
                with gr.Column():
                    s_img = gr.Image(label="Image", type="pil", height=400)
                    s_prompt = gr.Textbox(label="Prompt", lines=2,
                                          value="Describe this image in one sentence.")
                    gr.Examples(
                        examples=[[ex] for ex in SINGLE_EXAMPLES],
                        inputs=[s_prompt],
                        label="Prompt examples (click to fill)",
                    )
                    with gr.Accordion("Generation settings", open=False):
                        s_maxtok = gr.Slider(32, 1024, value=300, step=32, label="max_new_tokens")
                        s_sample = gr.Checkbox(label="do_sample", value=False)
                        s_temp = gr.Slider(0.1, 1.5, value=0.7, step=0.05, label="temperature")
                    s_btn = gr.Button("Generate", variant="primary")
                with gr.Column():
                    s_out_text = gr.Textbox(label="Model output", lines=14)
                    s_info = gr.Textbox(label="Stats", lines=1)
            s_btn.click(run_single,
                        inputs=[s_img, s_prompt, s_maxtok, s_sample, s_temp],
                        outputs=[s_out_text, s_info],
                        api_name="predict_image")

        # ===== URL Input =====
        with gr.Tab("URL 输入 (1-4 images)"):
            with gr.Row():
                with gr.Column():
                    u_urls = gr.Textbox(
                        label="Image URLs (one per line, 1-4)",
                        lines=4,
                        placeholder="https://example.com/cat.jpg\nhttps://example.com/dog.png",
                    )
                    u_prompt = gr.Textbox(label="Prompt", lines=2,
                                          value="Describe this image in one sentence.")
                    gr.Examples(
                        examples=[[ex] for ex in SINGLE_EXAMPLES],
                        inputs=[u_prompt],
                        label="Prompt examples (click to fill)",
                    )
                    with gr.Accordion("Generation settings", open=False):
                        u_maxtok = gr.Slider(32, 1024, value=300, step=32, label="max_new_tokens")
                        u_sample = gr.Checkbox(label="do_sample", value=False)
                        u_temp = gr.Slider(0.1, 1.5, value=0.7, step=0.05, label="temperature")
                    u_btn = gr.Button("Generate", variant="primary")
                with gr.Column():
                    u_out_text = gr.Textbox(label="Model output", lines=14)
                    u_info = gr.Textbox(label="Stats", lines=1)
            u_btn.click(run_url,
                        inputs=[u_urls, u_prompt, u_maxtok, u_sample, u_temp],
                        outputs=[u_out_text, u_info],
                        api_name="predict_url")

        # ===== Compare =====
        with gr.Tab("Compare (2-4 images)"):
            with gr.Row():
                with gr.Column():
                    with gr.Row():
                        c_img1 = gr.Image(label="Image 1", type="pil", height=220)
                        c_img2 = gr.Image(label="Image 2", type="pil", height=220)
                    with gr.Row():
                        c_img3 = gr.Image(label="Image 3 (optional)", type="pil", height=220)
                        c_img4 = gr.Image(label="Image 4 (optional)", type="pil", height=220)
                    c_prompt = gr.Textbox(label="Prompt", lines=2,
                                          value="Compare these images. What are the visual differences?")
                    gr.Examples(
                        examples=[[ex] for ex in COMPARE_EXAMPLES],
                        inputs=[c_prompt],
                        label="Prompt examples",
                    )
                    with gr.Accordion("Generation settings", open=False):
                        c_maxtok = gr.Slider(32, 1024, value=400, step=32, label="max_new_tokens")
                        c_sample = gr.Checkbox(label="do_sample", value=False)
                        c_temp = gr.Slider(0.1, 1.5, value=0.7, step=0.05, label="temperature")
                    c_btn = gr.Button("Generate", variant="primary")
                with gr.Column():
                    c_out_text = gr.Textbox(label="Model output", lines=20)
                    c_info = gr.Textbox(label="Stats", lines=1)
            c_btn.click(run_compare,
                        inputs=[c_img1, c_img2, c_img3, c_img4, c_prompt, c_maxtok, c_sample, c_temp],
                        outputs=[c_out_text, c_info],
                        api_name="predict_compare")


if __name__ == "__main__":
    # Default to a loopback bind with no public tunnel. Set GRADIO_SERVER_NAME=0.0.0.0
    # and/or GRADIO_SHARE=1 to intentionally expose the demo on a trusted network.
    share = os.environ.get("GRADIO_SHARE", "").lower() in ("1", "true", "yes")
    server_name = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
    demo.launch(server_name=server_name, server_port=7860, share=share, show_error=True)
