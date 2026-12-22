"""infer.py - S-inference checks with public weights on KITTI-MOTS test sequences (0016-0020).

    python p1/infer.py --task flow  --model raft          # raft | pwcnet | gmflow
    python p1/infer.py --task match --model loftr         # superpoint_lg | disk_lg | loftr | xfeat | superglue
    python p1/infer.py --task depth --model midas         # midas | dpt | depthanythingv2 | zoedepth | metric3dv2
    python p1/infer.py --task ovd   --model owlv2         # groundingdino | owlv2 | yoloworld
S-inference = the weights load, the output has the right form, and it is better than a trivial reference:
  flow   photometric error of frame t+1 warped to t with the predicted flow  <  with zero flow
  match  RANSAC (fundamental matrix) inlier ratio of the matches  >  random correspondences + 0.2, >= 30 inliers
  depth  finite, non-constant; road scenes: predicted distance grows toward the top of the image
         (Spearman correlation of per-row median distance with row index < -0.3; no LiDAR on the server)
  ovd    "car" / "pedestrian" prompts, AP50 against boxes from the GT instance masks  >  0.1
A model whose package or weights cannot be installed / downloaded is recorded as blocked (not tuned).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Run, device, seed_all  # noqa: E402

KM = Path("<data_root>/OD_MOT/home/Physical_AI/datasets/KITTI_MOTS")


def frames(n=60, gap=1):
    """(path_t, path_t+gap) pairs, evenly spread over the test sequences."""
    out = []
    for s in ("0016", "0017", "0018", "0019", "0020"):
        fs = sorted((KM / "training" / "image_02" / s).glob("*.png"))
        out += [(fs[i], fs[i + gap]) for i in range(0, len(fs) - gap, max(1, len(fs) // (n // 5)))][: n // 5]
    return out


def rgb(p, dev, scale=1.0):
    im = Image.open(p).convert("RGB")
    if scale != 1.0:
        im = im.resize((int(im.width * scale) // 8 * 8, int(im.height * scale) // 8 * 8), Image.BILINEAR)
    return torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float().to(dev)[None]          # [1, 3, H, W] 0-255


def warp(img, flow):
    _, _, h, w = img.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=img.device), torch.arange(w, device=img.device), indexing="ij")
    gx = (xx + flow[:, 0]) / (w - 1) * 2 - 1
    gy = (yy + flow[:, 1]) / (h - 1) * 2 - 1
    return F.grid_sample(img, torch.stack([gx, gy], -1), align_corners=True)


# ------------------------------------------------------------------ flow
def flow_model(name, dev):
    if name == "raft":
        from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
        m = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).to(dev).eval()
        return lambda a, b: m(a / 127.5 - 1, b / 127.5 - 1)[-1]
    import ptlflow                                         # pwcnet, gmflow (pip install ptlflow)
    m = ptlflow.get_model(name, ckpt_path="things").to(dev).eval()          # FlyingThings weights (no KITTI ckpt)

    def run(a, b):                                          # ptlflow input: {"images": [B, 2, 3, H, W] in 0-1}
        h, w = a.shape[-2:]
        ph, pw = (64 - h % 64) % 64, (64 - w % 64) % 64
        x = torch.stack([a, b], 1) / 255
        x = F.pad(x.flatten(0, 1), (0, pw, 0, ph), mode="replicate").view(1, 2, 3, h + ph, w + pw)
        return m({"images": x})["flows"][:, 0, :, :h, :w]
    return run


def task_flow(name, dev):
    f = flow_model(name, dev)
    err, zero = [], []
    for p0, p1 in frames(40):
        a, b = rgb(p0, dev, 0.5), rgb(p1, dev, 0.5)
        with torch.no_grad():
            fl = f(a, b)
        assert fl.shape[1] == 2 and torch.isfinite(fl).all()
        err.append((warp(b, fl) - a).abs().mean().item())
        zero.append((b - a).abs().mean().item())
    return "photometric L1", float(np.mean(err)), float(np.mean(zero)), float(np.mean(err)) < float(np.mean(zero)), \
        f"pairs {len(err)}, half resolution"


# ------------------------------------------------------------------ matching
def matcher(name, dev):
    import kornia.feature as KF
    gray = lambda x: (x.mean(1, keepdim=True) / 255)
    if name == "loftr":
        m = KF.LoFTR(pretrained="outdoor").to(dev).eval()
        return lambda a, b: (lambda o: (o["keypoints0"], o["keypoints1"]))(m({"image0": gray(a), "image1": gray(b)}))
    if name == "xfeat":
        xf = torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True, top_k=4096, trust_repo=True)
        return lambda a, b: tuple(torch.as_tensor(v) for v in xf.match_xfeat(a[0], b[0]))
    if name in ("superpoint_lg", "disk_lg"):
        from lightglue import DISK, LightGlue, SuperPoint     # pip install git+https://github.com/cvg/LightGlue
        ext = (SuperPoint(max_num_keypoints=2048) if name == "superpoint_lg" else DISK(max_num_keypoints=2048))
        ext = ext.eval().to(dev)
        lg = LightGlue(features="superpoint" if name == "superpoint_lg" else "disk").eval().to(dev)

        def run(a, b):
            f0, f1 = ext.extract(a[0] / 255), ext.extract(b[0] / 255)
            m = lg({"image0": f0, "image1": f1})["matches"][0]
            return f0["keypoints"][0][m[:, 0]], f1["keypoints"][0][m[:, 1]]
        return run
    if name == "superglue":                                   # magicleap SuperGluePretrainedNetwork (non-commercial)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ext" / "SuperGluePretrainedNetwork"))
        from models.matching import Matching
        m = Matching({"superpoint": {"max_keypoints": 2048}, "superglue": {"weights": "outdoor"}}).eval().to(dev)

        def run(a, b):
            o = m({"image0": gray(a), "image1": gray(b)})
            k0, k1, mt = o["keypoints0"][0], o["keypoints1"][0], o["matches0"][0]
            v = mt > -1
            return k0[v], k1[mt[v]]
        return run
    raise SystemExit(f"unknown matcher {name}")


def inlier_ratio(k0, k1):
    import cv2
    if len(k0) < 8:
        return 0.0, 0
    _, mask = cv2.findFundamentalMat(k0, k1, cv2.USAC_MAGSAC, 1.0, 0.999, 10000)
    if mask is None:
        return 0.0, 0
    return float(mask.mean()), int(mask.sum())


def task_match(name, dev):
    f = matcher(name, dev)
    ratios, inl, rnd = [], [], []
    rng = np.random.default_rng(777)
    for p0, p1 in frames(30, gap=2):
        a, b = rgb(p0, dev), rgb(p1, dev)
        with torch.no_grad():
            k0, k1 = f(a, b)
        k0, k1 = k0.detach().float().cpu().numpy(), k1.detach().float().cpu().numpy()
        r, n = inlier_ratio(k0, k1)
        ratios.append(r)
        inl.append(n)
        h, w = a.shape[-2:]
        rp = lambda: rng.uniform([0, 0], [w, h], (max(len(k0), 100), 2)).astype(np.float32)
        rnd.append(inlier_ratio(rp(), rp())[0])
    ok = np.mean(ratios) > np.mean(rnd) + 0.2 and np.median(inl) >= 30
    return "inlier ratio", float(np.mean(ratios)), float(np.mean(rnd)), ok, \
        f"pairs {len(ratios)} (t, t+2), median inliers {int(np.median(inl))}"


# ------------------------------------------------------------------ depth
def depth_model(name, dev):
    if name == "midas":
        m = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True).to(dev).eval()
        tf = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True).small_transform
        return lambda img: -m(tf(img).to(dev))[0]                        # inverse depth -> distance-like
    if name == "metric3dv2":
        m = torch.hub.load("yvanyin/metric3d", "metric3d_vit_small", pretrain=True, trust_repo=True).to(dev).eval()

        def run(img):
            x = torch.from_numpy(img).permute(2, 0, 1).float()[None].to(dev)
            x = F.interpolate(x, size=(616, 1064), mode="bilinear")
            mean = torch.tensor([123.675, 116.28, 103.53], device=dev).view(1, 3, 1, 1)
            std = torch.tensor([58.395, 57.12, 57.375], device=dev).view(1, 3, 1, 1)
            d, _, _ = m.inference({"input": (x - mean) / std})
            return d[0, 0]
        return run
    from transformers import pipeline
    hf = {"dpt": "Intel/dpt-hybrid-midas", "depthanythingv2": "depth-anything/Depth-Anything-V2-Small-hf",
          "zoedepth": "Intel/zoedepth-kitti"}[name]
    pipe = pipeline("depth-estimation", model=hf, device=0 if dev.type == "cuda" else -1)
    metric = name == "zoedepth"

    def run(img):
        d = pipe(Image.fromarray(img))["predicted_depth"].squeeze().float()
        return d if metric else -d                                       # relative models output inverse depth
    return run


def task_depth(name, dev):
    from scipy.stats import spearmanr
    f = depth_model(name, dev)
    cors = []
    for p0, _ in frames(30):
        img = np.asarray(Image.open(p0).convert("RGB"))
        with torch.no_grad():
            d = f(img).detach().float().cpu().numpy()
        assert np.isfinite(d).all() and d.std() > 0
        cors.append(spearmanr(np.median(d, 1), np.arange(d.shape[0]))[0])
    c = float(np.mean(cors))
    return "row Spearman", c, 0.0, c < -0.3, f"frames {len(cors)}; negative = farther toward the image top"


# ------------------------------------------------------------------ open-vocabulary detection
def gt_boxes(p):
    ins = np.asarray(Image.open(KM / "instances" / p.parent.name / p.name)).astype(np.int64)
    out = []
    for v in np.unique(ins):
        if v // 1000 in (1, 2) and v != 10000:
            ys, xs = np.nonzero(ins == v)
            out.append((int(v // 1000) - 1, [xs.min(), ys.min(), xs.max(), ys.max()]))
    return out


def ap50(dets, gts, cls):
    """dets: list over images of [(score, box)], gts: list of [box]."""
    from torchvision.ops import box_iou
    allp, npos = [], sum(len(g) for g in gts)
    for i, (d, g) in enumerate(zip(dets, gts)):
        used = set()
        gb = torch.tensor(g, dtype=torch.float32) if g else torch.zeros(0, 4)
        for s, b in sorted(d, key=lambda x: -x[0]):
            tp = 0
            if len(gb):
                iou = box_iou(torch.tensor([b], dtype=torch.float32), gb)[0]
                j = int(iou.argmax())
                if iou[j] >= 0.5 and j not in used:
                    used.add(j)
                    tp = 1
            allp.append((s, tp))
    if npos == 0:
        return 0.0
    allp.sort(key=lambda x: -x[0])
    tp = np.cumsum([t for _, t in allp])
    fp = np.cumsum([1 - t for _, t in allp])
    rec, prec = tp / npos, tp / np.maximum(tp + fp, 1)
    return float(np.mean([prec[rec >= r].max() if (rec >= r).any() else 0 for r in np.linspace(0, 1, 11)]))


def detector(name, dev):
    prompts = ["car", "pedestrian"]
    if name == "yoloworld":
        from ultralytics import YOLOWorld
        m = YOLOWorld("yolov8s-worldv2.pt")
        m.set_classes(prompts)

        def run(img):
            r = m.predict(img, conf=0.01, verbose=False)[0]
            return [(int(c), float(s), b.tolist()) for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]
        return run
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    hf = {"groundingdino": "IDEA-Research/grounding-dino-tiny",
          "owlv2": "google/owlv2-base-patch16-ensemble"}[name]
    proc = AutoProcessor.from_pretrained(hf)
    m = AutoModelForZeroShotObjectDetection.from_pretrained(hf).to(dev).eval()

    def run(img):
        im = Image.fromarray(img)
        if name == "groundingdino":
            inp = proc(images=im, text="car. pedestrian.", return_tensors="pt").to(dev)
            out = m(**inp)
            r = proc.post_process_grounded_object_detection(out, inp.input_ids, threshold=0.05, text_threshold=0.05,
                                                            target_sizes=[im.size[::-1]])[0]
            labs = r.get("text_labels", r.get("labels"))
            return [(0 if "car" in str(l) else 1, float(s), b.tolist()) for l, s, b in zip(labs, r["scores"], r["boxes"])]
        inp = proc(text=[prompts], images=im, return_tensors="pt").to(dev)
        out = m(**inp)
        side = max(im.size)                                       # OWLv2 pads to a square
        pp = getattr(proc, "post_process_object_detection", None) or proc.post_process_grounded_object_detection
        r = pp(out, threshold=0.01, target_sizes=torch.tensor([[side, side]]))[0]
        return [(int(l), float(s), b.tolist()) for l, s, b in zip(r["labels"], r["scores"], r["boxes"])]
    return run


def task_ovd(name, dev):
    f = detector(name, dev)
    dets, gts = {0: [], 1: []}, {0: [], 1: []}
    for p0, _ in frames(50):
        img = np.asarray(Image.open(p0).convert("RGB"))
        with torch.no_grad():
            d = f(img)
        g = gt_boxes(p0)
        for c in (0, 1):
            dets[c].append([(s, b) for cc, s, b in d if cc == c])
            gts[c].append([b for cc, b in g if cc == c])
    aps = [ap50(dets[c], gts[c], c) for c in (0, 1)]
    return "AP50 (11-pt)", float(np.mean(aps)), 0.0, float(np.mean(aps)) > 0.1, \
        f"car {aps[0]:.3f}, pedestrian {aps[1]:.3f}; 50 test frames; boxes from GT instance masks"


# ------------------------------------------------------------------ pose (ViTPose) and COCO instance segmentation
def ped_boxes(n=60):
    out = []
    for p0, _ in frames(200):
        for c, b in gt_boxes(p0):
            if c == 1 and (b[3] - b[1]) > 60:                     # pedestrians at least 60 px tall
                out.append((p0, b))
    return out[:n]


def task_pose(name, dev):
    from transformers import AutoProcessor, VitPoseForPoseEstimation
    repo = {"vitpose": "usyd-community/vitpose-base-simple"}[name]
    proc = AutoProcessor.from_pretrained(repo)
    m = VitPoseForPoseEstimation.from_pretrained(repo).to(dev).eval()
    good = n = 0
    for p, b in ped_boxes():
        im = Image.open(p).convert("RGB")
        box = [[b[0], b[1], b[2] - b[0], b[3] - b[1]]]                 # COCO xywh
        x = proc(im, boxes=[box], return_tensors="pt").to(dev)
        with torch.no_grad():
            out = m(**x)
        r = proc.post_process_pose_estimation(out, boxes=[box])[0][0]
        kp, sc = r["keypoints"].cpu().numpy(), r["scores"].cpu().numpy()
        inside = ((kp[:, 0] >= b[0] - 5) & (kp[:, 0] <= b[2] + 5) & (kp[:, 1] >= b[1] - 5) & (kp[:, 1] <= b[3] + 5))
        upright = kp[0, 1] < min(kp[15, 1], kp[16, 1])                  # nose above both ankles (COCO order)
        good += (inside & (sc > 0.3)).sum() >= 10 and upright
        n += 1
    v = good / max(n, 1)
    return "plausible poses", v, 0.0, v > 0.6, f"{n} pedestrian boxes from GT masks (>= 60 px); plausible = >= 10 " \
        "confident keypoints inside the box and nose above the ankles"


def task_pano(name, dev):
    from transformers import pipeline
    repo = {"mask2former": "facebook/mask2former-swin-small-coco-instance",
            "oneformer": "shi-labs/oneformer_coco_swin_large"}[name]
    pipe = pipeline("image-segmentation", model=repo, device=0 if dev.type == "cuda" else -1)
    dets, gts = {0: [], 1: []}, {0: [], 1: []}
    for p0, _ in frames(50):
        im = Image.open(p0).convert("RGB")
        segs = pipe(im, subtask="instance") if name == "oneformer" else pipe(im)
        d = []
        for sgm in segs:
            lab = {"car": 0, "person": 1}.get(sgm["label"])
            if lab is None:
                continue
            mk = np.asarray(sgm["mask"]) > 0
            ys, xs = np.nonzero(mk)
            if len(xs):
                d.append((lab, float(sgm.get("score") or 1.0), [xs.min(), ys.min(), xs.max(), ys.max()]))
        g = gt_boxes(p0)
        for c in (0, 1):
            dets[c].append([(s_, b_) for cc, s_, b_ in d if cc == c])
            gts[c].append([b_ for cc, b_ in g if cc == c])
    aps = [ap50(dets[c], gts[c], c) for c in (0, 1)]
    return "AP50 (11-pt)", float(np.mean(aps)), 0.0, float(np.mean(aps)) > 0.1, \
        f"car {aps[0]:.3f}, pedestrian {aps[1]:.3f} (COCO 'car' / 'person'); boxes from predicted instance masks"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["flow", "match", "depth", "ovd", "pose", "pano"])
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    seed_all()
    dev = device()
    run = Run(f"{a.task}_{a.model}", a.task.upper(), "S-infer", 60)
    try:
        metric, value, ref, ok, notes = {"flow": task_flow, "match": task_match, "depth": task_depth,
                                         "ovd": task_ovd, "pose": task_pose, "pano": task_pano}[a.task](a.model, dev)
    except (ImportError, ModuleNotFoundError, OSError, RuntimeError, AssertionError) as e:
        msg = f"{type(e).__name__}: {str(e).splitlines()[0][:140] if str(e) else ''}"
        if isinstance(e, AssertionError):
            return run.finish("fail", "output not valid (non-finite / constant / wrong shape)", notes=msg)
        return run.finish("blocked", "install / weights / runtime: " + msg)
    run.finish("pass" if ok else "fail", "better than the trivial reference" if ok else
               "not better than the trivial reference", metric, value, ref, notes)


if __name__ == "__main__":
    main()
