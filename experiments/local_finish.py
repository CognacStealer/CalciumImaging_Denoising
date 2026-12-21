"""Finish the main Kaggle run locally on CPU (it died at the 6000-frame scalability step).

Loads the main run's results.json + checkpoints, then adds: cost (params/FLOPs), Neurofinder 00.00
(streamed in frame chunks so it fits in a few GB of RAM), cross-file statistics and the figures.
Neurofinder runtimes are not recorded: CPU timings are not comparable with the T4 numbers.

usage: python local_finish.py <main results dir> <neurofinder.00.00 dir> <out dir> [n_frames]
"""
import ast, glob, json, math, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import tifffile
from scipy import stats, ndimage
from skimage.metrics import structural_similarity as sk_ssim
from skimage.filters import threshold_otsu

MAIN, NF, OUT = sys.argv[1:4]
NMAX = int(sys.argv[4]) if len(sys.argv) > 4 else None
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(os.cpu_count())

# reuse the exact class/function definitions of the Kaggle notebook
SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stau_revision.py")).read()
tree = ast.parse(SRC)
ns = dict(np=np, torch=torch, nn=nn, F=F, math=math, os=os, json=json, glob=glob, time=time, tifffile=tifffile,
          stats=stats, ndimage=ndimage, sk_ssim=sk_ssim, threshold_otsu=threshold_otsu)
cfg_src = ast.get_source_segment(SRC, next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CFG"))
exec(cfg_src, ns)
ns["CFG"].out = OUT
ns.update(DEV=torch.device("cpu"), HALF=5, CTX=10, SMOKE=False)
for n in tree.body:
    if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name != "CFG":
        exec(ast.get_source_segment(SRC, n), ns)
CFG = ns["CFG"]

RESULTS = json.load(open(os.path.join(MAIN, "results.json")))
ns["RESULTS"] = RESULTS
for f in ("qual_frames.npy", "qual_traces.npy"):
    if os.path.exists(os.path.join(MAIN, f)):
        os.system(f'cp "{os.path.join(MAIN, f)}" "{OUT}/"')


def save():
    json.dump(RESULTS, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)


BUILD = {"STAU-Net": lambda: ns["STAUNet"](), "ViT-UNet": lambda: ns["ViTUNet"](),
         "DeepCAD (reimpl.)": lambda: ns["DeepCAD3D"](), "DnCNN": lambda: ns["DnCNN25D"](),
         "STAU-Net w/o LSTM": lambda: ns["STAUNet"](use_lstm=False), "STAU-Net w/o AG": lambda: ns["STAUNet"](use_ag=False)}
MODELS = {}
for name, mk in BUILD.items():
    m = mk()
    m.load_state_dict(torch.load(os.path.join(MAIN, f"{name.replace(' ', '_').replace('/', '')}_s0.pth"), map_location="cpu"))
    MODELS[name] = m.eval()

# ---- cost (architecture only; exact) --------------------------------------------------------------
RESULTS["cost"] = {n: {"params": int(sum(p.numel() for p in m.parameters())),
                       "gflops_per_490x490_frame": ns["flops_per_frame"](m) / 1e9} for n, m in MODELS.items()}
print(json.dumps(RESULTS["cost"], indent=1)); save()

# ---- cross-file statistics ------------------------------------------------------------------------
RESULTS["cross_file"] = ns["cross_file"](); save()

# ---- Neurofinder 00.00, streamed ------------------------------------------------------------------
files = sorted(glob.glob(os.path.join(NF, "images", "*.tif*")))[:NMAX]
raw = np.stack([tifffile.imread(f) for f in files])           # uint16, ~1.6 GB for 3024 frames
T, H, W = raw.shape
scale = np.float32(1.0 / (float(raw.max()) + 1e-8))
ns["P"] = {"nf_regions": os.path.join(NF, "regions", "regions.json")}
mean_raw = raw.mean(0, dtype=np.float64).astype(np.float32) * scale
orient = {sw: ns["contrast"](mean_raw, ns["nf_masks"]((H, W), sw))[0] for sw in (False, True)}
swap = max(orient, key=orient.get)
masks = ns["nf_masks"]((H, W), swap)
flat_idx = [np.flatnonzero(mk.ravel()) for mk in masks]
RESULTS["neurofinder_roi_check"] = {"contrast_rowcol": orient[False], "contrast_swapped": orient[True],
                                    "chosen": "swapped (x,y)" if swap else "as stored (row,col)", "n_rois": len(masks),
                                    "frames": int(T)}
print(RESULTS["neurofinder_roi_check"]); save()


@torch.no_grad()
def frames_out(m, ts):
    x = torch.from_numpy(np.stack([raw[ns["ctx_index"](t, T)] for t in ts]).astype(np.float32) * scale)
    ts_ = CFG.tile
    Hp, Wp = math.ceil(H / ts_) * ts_, math.ceil(W / ts_) * ts_
    x = F.pad(x, (0, Wp - W, 0, Hp - H))
    b = x.shape[0]
    tiles = x.unfold(2, ts_, ts_).unfold(3, ts_, ts_)
    nh, nw = tiles.shape[2], tiles.shape[3]
    y = m(tiles.permute(0, 2, 3, 1, 4, 5).reshape(-1, 10, ts_, ts_))
    y = y.reshape(b, nh, nw, ts_, ts_).permute(0, 1, 3, 2, 4).reshape(b, Hp, Wp)
    return y[:, :H, :W].numpy()


def stream_eval(name, m, chunk=8):
    s_img = np.zeros((H, W), np.float64); traces = np.zeros((len(masks), T), np.float32)
    sb = sn = tc = 0.0; prev = None; mid = None; t0 = time.time()
    for a in range(0, T, chunk):
        ts = list(range(a, min(T, a + chunk)))
        o = raw[ts].astype(np.float32) * scale if m is None else frames_out(m, ts)
        s_img += o.sum(0)
        flat = o.reshape(len(ts), -1)
        for r, idx in enumerate(flat_idx):
            traces[r, a:a + len(ts)] = flat[:, idx].mean(1)
        base = ndimage.gaussian_filter(o, (0, 2, 2))
        sb += float((base.astype(np.float64) ** 2).sum()); sn += float(((o - base).astype(np.float64) ** 2).sum())
        seq = o if prev is None else np.concatenate([prev[None], o])
        tc += float(np.abs(np.diff(seq, axis=0)).sum()); prev = o[-1]
        if a <= T // 2 < a + len(ts): mid = o[T // 2 - a].copy()
        if a % (chunk * 25) == 0: print(f"  {name}: frame {a}/{T}  {time.time() - t0:.0f}s", flush=True)
    return s_img / T, traces, 10 * math.log10(sb / sn), tc / ((T - 1) * H * W), mid


raw_tr = None
res = RESULTS.get("neurofinder", {})
frames = {"masks": np.any(masks, 0)}
for name in ["Noisy input", "STAU-Net", "ViT-UNet", "DeepCAD (reimpl.)", "DnCNN"]:
    if name in res and name != "Noisy input":
        continue
    mean_img, tr, snr, tcons, mid = stream_eval(name, None if name == "Noisy input" else MODELS[name])
    if name == "Noisy input":
        raw_tr = tr; frames["mean"] = mean_img
    c_glob, c_local = ns["contrast"](mean_img, masks)
    tf = ns["trace_fidelity"](tr, raw_tr)
    res[name] = {"snr_proxy_db": snr, "temporal_consistency": tcons, "contrast_global": c_glob, "contrast_local": c_local,
                 "trace_r_vs_raw_median": tf["trace_r_median"], "event_f1_vs_raw": tf["event_f1_mean"],
                 "amp_ratio_vs_raw": tf["amp_ratio_median"]}
    frames[name] = mid
    RESULTS["neurofinder"] = res; save()
    np.save(os.path.join(OUT, "nf_frames.npy"), frames)
    print(name, res[name], flush=True)

# ---- figures (same code as the notebook) ------------------------------------------------------------
fig_src = SRC[SRC.index('import matplotlib; matplotlib.use("Agg")'):]
fig_src = fig_src[:fig_src.index("save_results()\nprint(\"DONE")]
ns.update(RESULTS=RESULTS)
exec(fig_src, ns)
save(); print("DONE ->", OUT)
