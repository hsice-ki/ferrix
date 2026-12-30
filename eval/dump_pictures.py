"""Dump what Hugging Face makes of some pictures, for `ferrix picture-test` (test harness, python allowed here only).

usage: dump_pictures.py <model_dir> <out_dir> [<picture> ...]
Without pictures it draws three of its own. Each gets a folder with the file, ids.json (a prompt about it, by the chat template) and grid.json (rows and columns of
patches), and as f32: pixels.bin (the patches), rows.bin (what the picture part gives, in fp32), rows_bf16.bin, and of the whole model logits_last.bin and
logits_last_bf16.bin (at the last token of the prompt), with the next 32 greedy tokens in greedy.json. Needs pillow and torchvision.
"""
import json, os, shutil, sys
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.image_utils import load_image

model_dir, out_dir, files = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(out_dir, exist_ok=True)


def draw(name, w, h):
    im = Image.linear_gradient("L").resize((w, h)).convert("RGB")
    d = ImageDraw.Draw(im)
    d.ellipse([w // 8, h // 6, w // 2, h * 3 // 4], fill=(210, 40, 30), outline=(255, 255, 255), width=3)
    d.rectangle([w * 5 // 9, h // 5, w * 8 // 9, h // 2], fill=(20, 90, 200))
    d.polygon([(w * 5 // 9, h * 8 // 9), (w * 7 // 9, h * 5 // 9), (w * 8 // 9, h * 8 // 9)], fill=(30, 160, 60))
    d.text((w // 10, h * 4 // 5), "Invoice 4711: 38.50 EUR", fill=(255, 255, 0), font=ImageFont.load_default(max(12, h // 14)))
    im.save(name, **({"quality": 92} if name.endswith("jpg") else {}))
    return name


files = files or [draw(f"{out_dir}/small.png", 320, 240), draw(f"{out_dir}/middle.jpg", 1010, 690), draw(f"{out_dir}/large.png", 1900, 1300)]
proc = AutoProcessor.from_pretrained(model_dir)
todo = {}
for f in files:
    d = f"{out_dir}/{os.path.basename(f).split('.')[0]}"
    os.makedirs(d, exist_ok=True)
    (shutil.move if f.startswith(out_dir) else shutil.copy)(f, f"{d}/{os.path.basename(f)}")
    im = load_image(f"{d}/{os.path.basename(f)}")  # turned as the file asks for, which the processor does not do with an open picture
    said = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": "What shapes and what text are in this picture?"}]}]
    x = proc.apply_chat_template(said, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
    json.dump(x["input_ids"][0].tolist(), open(f"{d}/ids.json", "w"))
    json.dump(x["image_grid_thw"][0].tolist()[1:], open(f"{d}/grid.json", "w"))
    x["pixel_values"].float().numpy().astype("<f4").tofile(f"{d}/pixels.bin")
    todo[d] = x
for tail, dt in (("", torch.float32), ("_bf16", torch.bfloat16)):
    m = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=dt).to("cuda").eval()
    for d, x in todo.items():
        x = x.to("cuda")
        with torch.no_grad():
            rows = m.model.get_image_features(x["pixel_values"].to(dt), x["image_grid_thw"], return_dict=True).pooler_output
            torch.cat(tuple(rows)).float().cpu().numpy().astype("<f4").tofile(f"{d}/rows{tail}.bin")
            m(**x, logits_to_keep=1).logits[0, -1].float().cpu().numpy().astype("<f4").tofile(f"{d}/logits_last{tail}.bin")
            if not tail:
                g = m.generate(**x, max_new_tokens=32, do_sample=False)[0, x["input_ids"].shape[1]:].tolist()
                json.dump(g, open(f"{d}/greedy.json", "w"))
                print(d, x["image_grid_thw"][0].tolist(), len(x["input_ids"][0]), "tokens:", proc.decode(g)[:120].replace("\n", " "))
    del m
    torch.cuda.empty_cache()
