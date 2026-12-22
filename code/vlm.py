"""vlm.py - vision-language models, S-inference: yes/no questions on KITTI-MOTS test frames.

    python p1/vlm.py --model llava_next
100 questions: "Is there a pedestrian in this image?" on 50 frames with and 50 frames without pedestrians
(GT instance masks), balanced, so chance = 0.5. An answer counts as yes / no by its first word.
Pass: accuracy > 0.6. Models run through the transformers "image-text-to-text" pipeline (bf16, one GPU).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Run, seed_all  # noqa: E402
from infer import KM  # noqa: E402

MODELS = {
    "blip2": "Salesforce/blip2-opt-2.7b",                       # P1 (inference only)
    "instructblip": "Salesforce/instructblip-vicuna-7b",        # P2 M06
    "llava_next": "llava-hf/llava-v1.6-mistral-7b-hf",          # P2 M06
    "llava_video": "llava-hf/LLaVA-NeXT-Video-7B-hf",           # P2 M06 (single frame here)
    "idefics2": "HuggingFaceM4/idefics2-8b",                    # P2 M06
    "idefics3": "HuggingFaceM4/Idefics3-8B-Llama3",             # P2 M06
    "kosmos2": "microsoft/kosmos-2-patch14-224",                # P2 M06
    "fuyu": "adept/fuyu-8b",
    "blip_vqa": "Salesforce/blip-vqa-base",                     # P1 BLIP (VQA head)
    "vilt": "dandelin/vilt-b32-finetuned-vqa",                  # P1 ViLT (VQA head)                                    # P2 M06
}


def questions(n=50):
    rng = np.random.default_rng(777)
    pos, neg = [], []
    for s in ("0016", "0017", "0018", "0019", "0020"):
        for f in sorted((KM / "training" / "image_02" / s).glob("*.png"))[::5]:
            ins = np.asarray(Image.open(KM / "instances" / s / f.name)).astype(np.int64)
            (pos if ((ins // 1000) == 2).sum() > 400 else neg).append(f)        # a clearly visible pedestrian
    pick = lambda L: [L[i] for i in rng.choice(len(L), min(n, len(L)), replace=False)]
    return [(p, "yes") for p in pick(pos)] + [(p, "no") for p in pick(neg)]


def answer_fn(name, repo):
    from transformers import pipeline
    q = "Is there a pedestrian in this image? Answer yes or no."
    if name in ("blip_vqa", "vilt"):                                       # VQA heads (no pipeline in v5)
        import transformers as T
        proc = T.AutoProcessor.from_pretrained(repo)
        if name == "vilt":
            mv = T.ViltForQuestionAnswering.from_pretrained(repo).to("cuda").eval()

            def run_vilt(img):
                x = proc(images=img, text=q, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    return mv.config.id2label[int(mv(**x).logits.argmax(-1))]
            return run_vilt
        mb = T.BlipForQuestionAnswering.from_pretrained(repo).to("cuda").eval()

        def run_blip(img):
            x = proc(images=img, text=q, return_tensors="pt").to("cuda")
            with torch.no_grad():
                return proc.decode(mb.generate(**x, max_new_tokens=5)[0], skip_special_tokens=True)
        return run_blip
    if name in ("blip2", "instructblip", "kosmos2", "fuyu"):                  # no chat template: direct prompt
        import transformers
        from transformers import AutoProcessor
        Auto = getattr(transformers, "AutoModelForImageTextToText", None) or transformers.AutoModelForVision2Seq
        proc = AutoProcessor.from_pretrained(repo)
        m = Auto.from_pretrained(repo, torch_dtype=torch.bfloat16).to("cuda").eval()
        prompt = {"blip2": f"Question: {q} Answer:", "instructblip": q, "fuyu": q + "\n",
                  "kosmos2": f"<grounding> Question: {q} Answer:"}[name]

        def run(img):
            x = proc(images=img, text=prompt, return_tensors="pt").to("cuda")
            x = {k: (v.to(torch.bfloat16) if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
                 for k, v in x.items()}
            if "pixel_values" in x and x["pixel_values"].dim() == 5:
                x["pixel_values"] = x["pixel_values"][:, 0]
            out = m.generate(**x, max_new_tokens=5)
            n = x["input_ids"].shape[1] if m.config.model_type in ("fuyu", "kosmos-2") else 0
            t = proc.batch_decode(out[:, n:], skip_special_tokens=True)[0]
            return t.split("Answer:")[-1]
        return run
    pipe = pipeline("image-text-to-text", model=repo, torch_dtype=torch.bfloat16, device_map="cuda")

    def run(img):
        msg = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": q}]}]
        out = pipe(text=msg, max_new_tokens=5, return_full_text=False)
        o = out[0]["generated_text"]
        return o if isinstance(o, str) else str(o[-1].get("content", o))
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    a = ap.parse_args()
    seed_all()
    run = Run(f"vlm_{a.model}", "VLM", "S-infer", 90)
    try:
        f = answer_fn(a.model, MODELS[a.model])
        qs = questions()
        right, yes = 0, 0
        for p, gt in qs:
            t = f(Image.open(p).convert("RGB")).strip().lower()
            w = "yes" if t.startswith("yes") or " yes" in t[:12] else ("no" if t.startswith("no") or " no" in t[:12]
                                                                        else "?")
            right += w == gt
            yes += w == "yes"
            run.log(len(qs), answer=t[:20], gt=gt)
    except Exception as e:
        __import__("traceback").print_exc()
        return run.finish("blocked", f"model / package: {type(e).__name__}: {str(e).splitlines()[0][:140]}",
                          notes=MODELS[a.model])
    acc = right / len(qs)
    run.finish("pass" if acc > 0.6 else "fail", "answers above chance" if acc > 0.6 else "answers near chance",
               "yes/no accuracy", acc, 0.5, f"{MODELS[a.model]}; {len(qs)} balanced questions; said yes {yes}")


if __name__ == "__main__":
    main()
