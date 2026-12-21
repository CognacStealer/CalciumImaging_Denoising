# %% [markdown]
# # STAU-Net revision: official DeepCAD-RT follow-up run v2, reduced 2000x3 (FTNCT-09, paper 358)
# One notebook that retrains every model under a single documented protocol and
# produces every number the reviewers asked for. Output: /kaggle/working/results/
#   results.json  (all numbers; send this file back)
#   fig_*.png, trained *.pth
# Kaggle settings: GPU T4, Internet ON (AI4Life + DeepCAD-RT are downloaded from Zenodo,
# ~23 GB into /kaggle/temp; Neurofinder 00.00 is downloaded too, or attach it at CFG.nf_root).
# Runtime on one T4: roughly 5-8 h; set OFFICIAL_DEEPCAD=False to save ~2-3 h.
# If the session might time out, run once with TRAIN_ABLATIONS=False and send results.json.

# %%
import os, sys, json, time, glob, math, random, subprocess
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import tifffile
from scipy import stats, ndimage
from skimage.metrics import structural_similarity as sk_ssim
from skimage.filters import threshold_otsu

SMOKE = os.environ.get("STAU_SMOKE") == "1"   # tiny synthetic run for local testing


class CFG:
    root = os.environ.get("STAU_ROOT", "/kaggle/temp/stau-data")   # Zenodo data is downloaded here
    nf_root = os.environ.get("STAU_NF", "/kaggle/input/neurofinder-0000")  # attach Neurofinder 00.00 here (optional)
    out = os.environ.get("STAU_OUT", "/kaggle/working/results")
    K = 11                      # window; centre frame is the target and is NOT in the input
    patch = 64
    patches_per_stack = 1500
    epochs = 40
    lr = 1e-4
    alpha = 0.8                 # loss = a*MSE + (1-a)*(1-SSIM)
    holdout_frac = 0.10         # last 10% of every training volume -> validation (checkpoint selection)
    tile = 128
    runtime_repeats = 3
    boot = 1000
    block = 50                  # block length (frames) for block bootstrap
    seeds = [0]                 # add more seeds if time allows: [0, 1, 2]
    TRAIN_ABLATIONS = True      # STAU-Net without LSTM / without attention gates
    ONLY_OFFICIAL = os.environ.get("STAU_ONLY_OFFICIAL", "1") == "1"   # follow-up run: official DeepCAD-RT only
    OFFICIAL_DEEPCAD = True     # pip install deepcad and run the original DeepCAD-RT code
    deepcad_epochs = 3          # official default 10; reduced so training fits Kaggle's 12 h limit on a T4
    deepcad_train_size = 2000   # official default 6000 (defaults need ~37 h on a T4)
    deepcad_test_overlap = 0.4  # official demo uses 0.6
    dcrt_ssim_stride = 2
    dcrt_levels = ["-5.52", "-2.51", "2.88", "7.31", "12.56"]   # dB; independent noisy recordings
    dcrt_frames = 1500          # first 1500 frames of each level (same length as AI4Life)
    scal_level = "-2.51"        # full 6000-frame run for the scalability table


if SMOKE:
    CFG.patches_per_stack, CFG.epochs, CFG.runtime_repeats, CFG.boot = 64, 2, 1, 50
    CFG.OFFICIAL_DEEPCAD = os.environ.get("STAU_SMOKE_OFFICIAL") == "1"
    CFG.deepcad_epochs, CFG.deepcad_train_size = 1, 4

os.makedirs(CFG.out, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HALF = CFG.K // 2
CTX = CFG.K - 1
print("device", DEV, "| torch", torch.__version__)
RESULTS = {"config": {k: v for k, v in vars(CFG).items() if not k.startswith("_")}}


def save_results():
    with open(os.path.join(CFG.out, "results.json"), "w") as f:
        json.dump(RESULTS, f, indent=1, default=float)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# %% [markdown]
# ## Data

# %%
def read_stack(path, n=None):
    if os.path.isdir(path):  # neurofinder: folder of single-frame tiffs
        files = sorted(glob.glob(os.path.join(path, "*.tif*")))
        return np.stack([tifffile.imread(f) for f in files]).astype(np.float32)
    if n is not None:
        with tifffile.TiffFile(path) as tf:
            if len(tf.pages) > 1:
                return np.stack([tf.pages[i].asarray() for i in range(min(n, len(tf.pages)))]).astype(np.float32)
        return tifffile.imread(path)[:n].astype(np.float32)
    return tifffile.imread(path).astype(np.float32)


def norm_max(a):
    return a / (a.max() + 1e-8)


SZ = 160 if os.environ.get("STAU_SMOKE_OFFICIAL") == "1" else 96


def make_smoke_data():
    """Small synthetic calcium-like movies so the whole pipeline can be tested on CPU."""
    rng = np.random.default_rng(0)
    root = os.path.join(CFG.out, "smoke_data")

    def movie(T, H, seed):
        r = np.random.default_rng(seed)
        clean = np.full((T, H, H), 0.1, np.float32)
        yy, xx = np.mgrid[:H, :H]
        for _ in range(12):
            cy, cx = r.integers(6, H - 6, 2)
            m = ((yy - cy) ** 2 + (xx - cx) ** 2) < 16
            sp = (r.random(T) < 0.03).astype(np.float32)
            tr = np.convolve(sp, np.exp(-np.arange(30) / 6.0))[:T]
            clean[:, m] += 0.3 + tr[:, None]
        return clean

    def noisy(c, s):
        return (rng.poisson(c * s) / s + rng.normal(0, 0.05, c.shape)).astype(np.float32)

    for sub in ["ai4life/train", "ai4life/val", "deepcadrt", "neurofinder/00.00/images", "neurofinder/00.00/regions"]:
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    for i, n in enumerate(["A1", "B1"]):
        tifffile.imwrite(f"{root}/ai4life/train/{n}.tif", noisy(movie(160, SZ, i), 20))
    c = movie(160, SZ, 9)
    tifffile.imwrite(f"{root}/ai4life/val/F0.tif", c)
    for i, s in enumerate([40, 15, 5]):
        tifffile.imwrite(f"{root}/ai4life/val/F{i+1}.tif", noisy(c, s))
    c2 = movie(160, SZ, 11)
    tifffile.imwrite(f"{root}/deepcadrt/sim_clean.tif", c2)
    tifffile.imwrite(f"{root}/deepcadrt/sim_noisy.tif", noisy(c2, 4))
    c3 = movie(60, 96, 12)
    n3 = noisy(c3, 10)
    for t in range(len(n3)):
        tifffile.imwrite(f"{root}/neurofinder/00.00/images/image{t:05d}.tiff", n3[t])
    lab, n = ndimage.label(c3.std(0) > 0.05)
    regions = [{"id": i, "coordinates": np.argwhere(lab == i + 1).tolist()} for i in range(n)]
    json.dump(regions, open(f"{root}/neurofinder/00.00/regions/regions.json", "w"))
    return root


ZENODO = {"ai4life/train": (15799507, ["A1.tif", "B1.tif", "C2.tif", "D2.tif"]),
          "ai4life/val": (15807610, ["F0.tif", "F1.tif", "F2.tif", "F3.tif"])}


def download_data():
    import urllib.request
    rec = json.load(urllib.request.urlopen("https://zenodo.org/api/records/6254739"))
    names = [f["key"] for f in rec["files"]]
    want = ["clean_30Hz_490x490x6000.tif"] + [n for n in names if any(f"_{l}dBSNR" in n for l in CFG.dcrt_levels)]
    jobs = [(sub, rid, fn) for sub, (rid, fns) in ZENODO.items() for fn in fns] + [("deepcadrt", 6254739, fn) for fn in want]
    for sub, rid, fn in jobs:
        dst = os.path.join(CFG.root, sub, fn)
        if os.path.exists(dst): continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        print("downloading", fn)
        subprocess.run(["wget", "-q", "-O", dst, f"https://zenodo.org/records/{rid}/files/{fn}?download=1"], check=True)
    nf = os.path.join(CFG.root, "neurofinder")
    if not CFG.ONLY_OFFICIAL and not os.path.isdir(os.path.join(CFG.nf_root, "images")) and not os.path.isdir(os.path.join(nf, "00.00")):
        try:  # public mirror of the Neurofinder challenge data
            os.makedirs(nf, exist_ok=True)
            subprocess.run(["wget", "-q", "-O", f"{nf}/nf.zip",
                            "https://s3.amazonaws.com/neuro.datasets/challenges/neurofinder/neurofinder.00.00.zip"], check=True)
            subprocess.run(["unzip", "-q", "-o", f"{nf}/nf.zip", "-d", nf], check=True)
            os.rename(os.path.join(nf, "neurofinder.00.00"), os.path.join(nf, "00.00"))
        except Exception as e:
            print("Neurofinder download failed; attach it as a dataset at CFG.nf_root:", e)


if SMOKE:
    CFG.root = make_smoke_data()
    CFG.dcrt_levels, CFG.dcrt_frames, CFG.scal_level = ["4"], 60, "4"
else:
    download_data()

P = {
    "train": sorted(glob.glob(f"{CFG.root}/ai4life/train/*.tif")),
    "val_gt": f"{CFG.root}/ai4life/val/F0.tif",
    "val": sorted(f for f in glob.glob(f"{CFG.root}/ai4life/val/F*.tif") if not f.endswith("F0.tif")),
    "dcrt": sorted(glob.glob(f"{CFG.root}/deepcadrt/*.tif")),
    "nf_images": next((d for d in [f"{CFG.nf_root}/images", f"{CFG.root}/neurofinder/00.00/images"] if os.path.isdir(d)), ""),
    "nf_regions": next((f for f in [f"{CFG.nf_root}/regions/regions.json", f"{CFG.root}/neurofinder/00.00/regions/regions.json"] if os.path.exists(f)), ""),
}
dcrt_gt = [f for f in P["dcrt"] if any(k in os.path.basename(f).lower() for k in ("clean", "gt", "ground"))]
dcrt_noisy = [f for f in P["dcrt"] if f not in dcrt_gt and any(f"_{l}dBSNR" in f or f"sim_noisy" in f for l in CFG.dcrt_levels)]
dcrt_scal = [f for f in dcrt_noisy if f"_{CFG.scal_level}dBSNR" in f or "sim_noisy" in f]
print(json.dumps(P, indent=1), "\nDeepCAD-RT GT:", dcrt_gt, "noisy:", dcrt_noisy)
assert P["train"] and P["val"], "check CFG.root / dataset layout"

# Training volumes kept in RAM; split each in time: train part | gap of K frames | held-out part.
TRAIN, HOLD = [], []
for f in P["train"]:
    a = norm_max(read_stack(f))
    T = a.shape[0]
    cut = int(T * (1 - CFG.holdout_frac))
    TRAIN.append(a[:cut - CFG.K])   # K-frame gap so no window straddles the split
    HOLD.append(a[cut:])
RESULTS["data_split"] = {
    "train_files": [os.path.basename(f) for f in P["train"]],
    "test_files_ai4life": [os.path.basename(f) for f in P["val"]],
    "frames_train_per_volume": [int(a.shape[0]) for a in TRAIN],
    "frames_holdout_per_volume": [int(a.shape[0]) for a in HOLD],
    "gap_frames": CFG.K,
}


def sample_batch(vols, n, rng):
    """Window of K frames; input = the 10 neighbours, target = noisy centre frame."""
    xs, ys = [], []
    for _ in range(n):
        a = vols[rng.integers(len(vols))]
        T, H, W = a.shape
        t = rng.integers(HALF, T - HALF)
        y = rng.integers(0, H - CFG.patch + 1); x = rng.integers(0, W - CFG.patch + 1)
        win = a[t - HALF:t + HALF + 1, y:y + CFG.patch, x:x + CFG.patch]
        inp = np.concatenate([win[:HALF], win[HALF + 1:]], 0)
        tgt = win[HALF:HALF + 1]
        if rng.random() < 0.5: inp, tgt = inp[:, :, ::-1], tgt[:, :, ::-1]
        if rng.random() < 0.5: inp, tgt = inp[:, ::-1], tgt[:, ::-1]
        xs.append(inp.copy()); ys.append(tgt.copy())
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


# %% [markdown]
# ## Models (all take (B, 10, H, W) and return (B, 1, H, W))

# %%
def cbr(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))


class AttentionGate(nn.Module):
    def __init__(self, fg, fx, fi):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(fg, fi, 1), nn.BatchNorm2d(fi))
        self.wx = nn.Sequential(nn.Conv2d(fx, fi, 1), nn.BatchNorm2d(fi))
        self.psi = nn.Sequential(nn.Conv2d(fi, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        return x * self.psi(F.relu(self.wg(g) + self.wx(x)))


class STAUNet(nn.Module):
    """Early fusion of the 10-frame context as channels -> 2-level encoder -> single-layer
    unidirectional LSTM (hidden 64) over the HW spatial tokens of the pooled e2 features ->
    attention-gated decoder -> centre frame. Matches Fig. 1 of the paper."""

    def __init__(self, cin=CTX, w=32, use_lstm=True, use_ag=True):
        super().__init__()
        self.use_lstm, self.use_ag = use_lstm, use_ag
        self.e1, self.e2 = cbr(cin, w), cbr(w, 2 * w)
        if use_lstm:
            self.lstm = nn.LSTM(2 * w, 2 * w, batch_first=True)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * w, 2 * w, 2, 2), cbr(4 * w, 2 * w)
        self.u2, self.d2 = nn.ConvTranspose2d(2 * w, w, 2, 2), cbr(2 * w, w)
        if use_ag:
            self.ag1, self.ag2 = AttentionGate(2 * w, 2 * w, w), AttentionGate(w, w, w // 2)
        self.out = nn.Conv2d(w, 1, 1)

    def forward(self, x):
        s1 = self.e1(x)
        s2 = self.e2(F.max_pool2d(s1, 2))
        b = F.max_pool2d(s2, 2)
        if self.use_lstm:
            B, C, H, W = b.shape
            seq = b.flatten(2).transpose(1, 2)            # (B, HW, C): spatial-token sequence
            b = self.lstm(seq)[0].transpose(1, 2).reshape(B, C, H, W)
        g1 = self.u1(b)
        s2 = self.ag1(g1, s2) if self.use_ag else s2
        d1 = self.d1(torch.cat([g1, s2], 1))
        g2 = self.u2(d1)
        s1 = self.ag2(g2, s1) if self.use_ag else s1
        return self.out(self.d2(torch.cat([g2, s1], 1)))


class ViTUNet(nn.Module):
    """Re-implementation: 2-stage conv encoder/decoder, 4-layer transformer bottleneck (256-d tokens)."""

    def __init__(self, cin=CTX, w=64, d=256, layers=4, heads=8):
        super().__init__()
        self.e1, self.e2 = cbr(cin, w), cbr(w, 2 * w)
        self.proj_in, self.proj_out = nn.Conv2d(2 * w, d, 1), nn.Conv2d(d, 2 * w, 1)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)
        self.d = d
        self.u2, self.d2 = nn.ConvTranspose2d(2 * w, 2 * w, 2, 2), cbr(4 * w, 2 * w)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * w, w, 2, 2), cbr(2 * w, w)
        self.out = nn.Conv2d(w, 1, 1)

    def pe(self, H, W, dev):
        def enc(n, dim):
            pos = torch.arange(n, device=dev)[:, None].float()
            div = torch.exp(torch.arange(0, dim, 2, device=dev).float() * (-math.log(10000.0) / dim))
            e = torch.zeros(n, dim, device=dev); e[:, 0::2] = torch.sin(pos * div); e[:, 1::2] = torch.cos(pos * div)
            return e
        h, w = enc(H, self.d // 2), enc(W, self.d // 2)
        return torch.cat([h[:, None].expand(H, W, -1), w[None].expand(H, W, -1)], -1).reshape(H * W, self.d)

    def forward(self, x):
        s1 = self.e1(x)
        s2 = self.e2(F.max_pool2d(s1, 2))
        b = self.proj_in(F.max_pool2d(s2, 2))
        B, C, H, W = b.shape
        t = self.tf(b.flatten(2).transpose(1, 2) + self.pe(H, W, b.device))
        b = self.proj_out(t.transpose(1, 2).reshape(B, C, H, W))
        d2 = self.d2(torch.cat([self.u2(b), s2], 1))
        return self.out(self.d1(torch.cat([self.u1(d2), s1], 1)))


class DeepCAD3D(nn.Module):
    """Re-implementation of the DeepCAD idea: 3-stage 3D U-Net (base 16) on (1, 10, H, W);
    output volume averaged over time to give the centre-frame estimate."""

    def __init__(self, w=16):
        super().__init__()
        def c3(i, o):
            return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.BatchNorm3d(o), nn.ReLU(True),
                                 nn.Conv3d(o, o, 3, padding=1), nn.BatchNorm3d(o), nn.ReLU(True))
        self.e = nn.ModuleList([c3(1, w), c3(w, 2 * w), c3(2 * w, 4 * w)])
        self.b = c3(4 * w, 8 * w)
        self.u = nn.ModuleList([nn.ConvTranspose3d(8 * w, 4 * w, 2, 2), nn.ConvTranspose3d(4 * w, 2 * w, 2, 2),
                                nn.ConvTranspose3d(2 * w, w, 2, 2)])
        self.d = nn.ModuleList([c3(8 * w, 4 * w), c3(4 * w, 2 * w), c3(2 * w, w)])
        self.out = nn.Conv3d(w, 1, 1)

    def forward(self, x):
        h = x[:, None]
        skips = []
        for e in self.e:
            h = e(h); skips.append(h); h = F.max_pool3d(h, 2, ceil_mode=True)
        h = self.b(h)
        for u, d, s in zip(self.u, self.d, reversed(skips)):
            h = u(h)
            h = F.interpolate(h, size=s.shape[2:], mode="trilinear", align_corners=False) if h.shape[2:] != s.shape[2:] else h
            h = d(torch.cat([h, s], 1))
        return self.out(h).mean(2)


class DnCNN25D(nn.Module):
    """17-layer DnCNN, 64 features; 10 context frames in, centre frame out (no residual: centre not in input)."""

    def __init__(self, cin=CTX, w=64, depth=17):
        super().__init__()
        L = [nn.Conv2d(cin, w, 3, padding=1), nn.ReLU(True)]
        for _ in range(depth - 2):
            L += [nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(True)]
        L += [nn.Conv2d(w, 1, 3, padding=1)]
        self.net = nn.Sequential(*L)

    def forward(self, x):
        return self.net(x)


MODELS = {
    "STAU-Net": lambda: STAUNet(),
    "ViT-UNet": lambda: ViTUNet(),
    "DeepCAD (reimpl.)": lambda: DeepCAD3D(),
    "DnCNN": lambda: DnCNN25D(),
}
if CFG.ONLY_OFFICIAL:
    MODELS = {}
    CFG.TRAIN_ABLATIONS = False
if CFG.TRAIN_ABLATIONS:
    MODELS["STAU-Net w/o LSTM"] = lambda: STAUNet(use_lstm=False)
    MODELS["STAU-Net w/o AG"] = lambda: STAUNet(use_ag=False)
BATCH = {"DeepCAD (reimpl.)": 32}


# %% [markdown]
# ## Loss, training with held-out checkpoint selection

# %%
def gauss_win(size=11, sigma=1.5, dev="cpu"):
    g = torch.exp(-(torch.arange(size, device=dev).float() - size // 2) ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None])[None, None]


def ssim_t(x, y, win):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    p = win.shape[-1] // 2
    mx, my = F.conv2d(x, win, padding=p), F.conv2d(y, win, padding=p)
    sxx = F.conv2d(x * x, win, padding=p) - mx ** 2
    syy = F.conv2d(y * y, win, padding=p) - my ** 2
    sxy = F.conv2d(x * y, win, padding=p) - mx * my
    return (((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))).mean()


def loss_fn(p, t, win):
    p, t = p.float(), t.float()
    return CFG.alpha * F.mse_loss(p, t) + (1 - CFG.alpha) * (1 - ssim_t(p, t, win))


def train(name, seed):
    seed_all(seed)
    m = MODELS[name]().to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=CFG.lr, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=DEV.type == "cuda")
    win = gauss_win(dev=DEV)
    bs = BATCH.get(name, 128) if not SMOKE else 8
    steps = max(1, CFG.patches_per_stack * len(TRAIN) // bs)
    rng = np.random.default_rng(seed)
    vrng = np.random.default_rng(1234)            # fixed held-out batches, same for every model
    vb = [sample_batch(HOLD, bs, vrng) for _ in range(max(2, 512 // bs))]
    best, hist, ck = 1e9, [], os.path.join(CFG.out, f"{name.replace(' ', '_').replace('/', '')}_s{seed}.pth")
    t0 = time.time()
    for ep in range(CFG.epochs):
        m.train(); tl = 0
        for _ in range(steps):
            x, y = sample_batch(TRAIN, bs, rng)
            x, y = x.to(DEV), y.to(DEV)
            with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
                l = loss_fn(m(x), y, win)
            opt.zero_grad(set_to_none=True); scaler.scale(l).backward(); scaler.step(opt); scaler.update()
            tl += l.item()
        m.eval(); vl = 0
        with torch.no_grad(), torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
            for x, y in vb:
                vl += loss_fn(m(x.to(DEV)), y.to(DEV), win).item()
        vl /= len(vb); tl /= steps
        hist.append({"epoch": ep + 1, "train_loss": tl, "holdout_loss": vl})
        if vl < best:
            best = vl; torch.save(m.state_dict(), ck); best_ep = ep + 1
        print(f"[{name} s{seed}] ep {ep+1}/{CFG.epochs} train {tl:.5f} holdout {vl:.5f}")
    m.load_state_dict(torch.load(ck, map_location=DEV))
    return m.eval(), {"best_epoch": best_ep, "best_holdout_loss": best, "train_time_s": time.time() - t0, "history": hist}


TRAINED = {}
RESULTS["training"] = {}
for name in MODELS:
    for s in CFG.seeds:
        m, info = train(name, s)
        TRAINED[(name, s)] = m
        RESULTS["training"][f"{name}|s{s}"] = info
        save_results()
del TRAIN, HOLD   # free RAM before evaluation


# %% [markdown]
# ## Inference (temporal reflect padding at sequence boundaries), cost metrics

# %%
def ctx_index(t, T):
    """Indices of the 10 neighbours of frame t with reflect padding; never returns t itself."""
    idx = []
    for k in list(range(-HALF, 0)) + list(range(1, HALF + 1)):
        j = t + k
        if j < 0: j = -j
        if j > T - 1: j = 2 * (T - 1) - j
        idx.append(j)
    return idx


@torch.no_grad()
def denoise(m, vol, frames_per_batch=4):
    """vol normalised (T,H,W). Non-overlapping 128x128 tiles over a zero-padded frame."""
    T, H, W = vol.shape
    ts = CFG.tile
    Hp, Wp = math.ceil(H / ts) * ts, math.ceil(W / ts) * ts
    out = np.empty((T, H, W), np.float32)
    v = torch.from_numpy(vol)
    for t0 in range(0, T, frames_per_batch):
        tt = range(t0, min(T, t0 + frames_per_batch))
        x = torch.stack([v[ctx_index(t, T)] for t in tt])                     # (b,10,H,W)
        x = F.pad(x, (0, Wp - W, 0, Hp - H))
        b = x.shape[0]
        tiles = x.unfold(2, ts, ts).unfold(3, ts, ts)                          # b,10,nh,nw,ts,ts
        nh, nw = tiles.shape[2], tiles.shape[3]
        tiles = tiles.permute(0, 2, 3, 1, 4, 5).reshape(-1, CTX, ts, ts).to(DEV, non_blocking=True)
        with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
            y = m(tiles).float()
        y = y.reshape(b, nh, nw, ts, ts).permute(0, 1, 3, 2, 4).reshape(b, Hp, Wp)
        out[t0:t0 + b] = y[:, :H, :W].cpu().numpy()
    return out


def timed_denoise(m, vol, repeats):
    denoise(m, vol[:CFG.K + 4])                       # warm-up
    times = []
    for _ in range(repeats):
        if DEV.type == "cuda": torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        out = denoise(m, vol)
        if DEV.type == "cuda": torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    mem = torch.cuda.max_memory_allocated() / 2 ** 20 if DEV.type == "cuda" else float("nan")
    return out, times, mem


def flops_per_frame(m, H=490, W=490):
    """FLOPs (= 2 x MACs) per output frame, counted on one tile and scaled to the padded frame."""
    from torch.utils.flop_counter import FlopCounterMode
    ts = CFG.tile
    m_cpu = __import__("copy").deepcopy(m).float().cpu().eval()
    x = torch.zeros(1, CTX, ts, ts)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        m_cpu(x)
    fl = fc.get_total_flops()
    if isinstance(m_cpu, STAUNet) and m_cpu.use_lstm:   # LSTM kernels are not counted by FlopCounterMode
        L = m_cpu.lstm; n_tok = (ts // 4) ** 2
        fl += n_tok * 2 * 4 * (L.input_size * L.hidden_size + L.hidden_size * L.hidden_size)
    tiles = math.ceil(H / ts) * math.ceil(W / ts)
    return fl * tiles


# %% [markdown]
# ## Metrics

# %%
def affine_match(pred, gt):
    """Least-squares a*pred+b to the GT intensity scale (applied identically to Raw and every model)."""
    p = pred[::7, ::4, ::4].ravel().astype(np.float64); g = gt[::7, ::4, ::4].ravel().astype(np.float64)
    A = np.vstack([p, np.ones_like(p)]).T
    a, b = np.linalg.lstsq(A, g, rcond=None)[0]
    return (a * pred + b).astype(np.float32)


def per_frame(pred, gt, ssim_stride=1):
    mse = ((pred - gt) ** 2).reshape(len(gt), -1).mean(1)
    psnr = 10 * np.log10(1.0 / np.maximum(mse, 1e-12))
    nrmse = np.sqrt(mse) / np.sqrt((gt ** 2).reshape(len(gt), -1).mean(1))
    ss = np.array([sk_ssim(gt[t], pred[t], data_range=1.0) for t in range(0, len(gt), ssim_stride)])
    return psnr, ss, nrmse


def block_boot_ci(x, stat=np.mean, B=None, block=None, seed=0):
    """Moving-block bootstrap 95% CI (frames are temporally correlated, so resample blocks)."""
    B = B or CFG.boot; block = min(block or CFG.block, len(x))
    rng = np.random.default_rng(seed); n = len(x); nb = math.ceil(n / block)
    reps = []
    for _ in range(B):
        st = rng.integers(0, n - block + 1, nb)
        reps.append(stat(np.concatenate([x[s:s + block] for s in st])[:n]))
    return [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]


def t_ci(x):
    x = np.asarray(x, float)
    if len(x) < 2: return [float("nan")] * 2
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return [float(x.mean() - h), float(x.mean() + h)]


def dff(tr):
    f0 = np.percentile(tr, 20)
    return (tr - f0) / (abs(f0) + 1e-8)


def events(tr, k=3.0, refractory=10):
    """Rising threshold crossings of dF/F at median + k*MAD."""
    d = dff(tr); med = np.median(d); mad = np.median(np.abs(d - med)) * 1.4826 + 1e-12
    above = d > med + k * mad
    on = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    keep, last = [], -10 ** 9
    for o in on:
        if o - last >= refractory: keep.append(o); last = o
    return np.array(keep, int)


def match_events(ref, det, tol=2):
    used, tp, lags = set(), 0, []
    for r in ref:
        c = [d for d in det if abs(d - r) <= tol and d not in used]
        if c:
            d = min(c, key=lambda d: abs(d - r)); used.add(d); tp += 1; lags.append(d - r)
    fp, fn = len(det) - tp, len(ref) - tp
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    return f1, (float(np.mean(np.abs(lags))) if lags else float("nan"))


def roi_traces(vol, masks):
    flat = vol.reshape(len(vol), -1)
    return np.stack([flat[:, mk.ravel()].mean(1) for mk in masks])


def trace_fidelity(traces, ref_traces):
    """Pearson r, peak-amplitude ratio, event F1 and timing error vs reference traces (per ROI)."""
    r, amp, f1, lag = [], [], [], []
    for a, g in zip(traces, ref_traces):
        r.append(np.corrcoef(a, g)[0, 1])
        amp.append(np.percentile(dff(a), 99) / (np.percentile(dff(g), 99) + 1e-8))
        e1, e2 = match_events(events(g), events(a))
        f1.append(e1); lag.append(e2)
    r, amp, f1, lag = map(np.asarray, (r, amp, f1, lag))
    return {"trace_r_median": float(np.nanmedian(r)), "trace_r_iqr": [float(np.nanpercentile(r, 25)), float(np.nanpercentile(r, 75))],
            "amp_ratio_median": float(np.nanmedian(amp)), "event_f1_mean": float(np.nanmean(f1)),
            "event_lag_frames_mean": float(np.nanmean(lag)) if np.isfinite(lag).any() else float("nan"), "n_rois": int(len(r)),
            "_r": r.tolist()}


def gt_rois(gt, min_area=20, max_area=1500):
    """ROIs from the clean movie: Otsu threshold on the temporal-std image, connected components."""
    s = ndimage.gaussian_filter(gt.std(0), 1)
    lab, n = ndimage.label(s > threshold_otsu(s))
    masks = [lab == i for i in range(1, n + 1)]
    return [mk for mk in masks if min_area <= mk.sum() <= max_area]


# %% [markdown]
# ## Official DeepCAD-RT (original code), trained on the same AI4Life training volumes

# %%
OFFICIAL = {}


def run_official_deepcad(test_files, tag):
    """Returns {basename: denoised array} or {} on failure. Uses the deepcad pip package."""
    # the PyPI "deepcad" 1.3.0 sdist ships no modules, so use the authors' GitHub source
    src = "/kaggle/temp/DeepCAD-RT" if not SMOKE else os.path.join(CFG.out, "DeepCAD-RT")
    if not os.path.isdir(src):
        subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/cabooster/DeepCAD-RT", src], check=False)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "csbdeep", "gdown"], check=False)
    sys.path.insert(0, os.path.join(src, "DeepCAD_RT_pytorch"))
    try:
        from deepcad.train_collection import training_class
        from deepcad.test_collection import testing_class
    except Exception as e:
        RESULTS.setdefault("official_deepcad_error", []).append(repr(e)); return {}
    wd = os.path.join(CFG.out, "deepcad_rt"); tr_dir = os.path.join(wd, "train"); te_dir = os.path.join(wd, f"test_{tag}")
    os.makedirs(tr_dir, exist_ok=True); os.makedirs(te_dir, exist_ok=True)
    for f in P["train"]:
        dst = os.path.join(tr_dir, os.path.basename(f))
        if not os.path.exists(dst): os.symlink(f, dst)
    for f in test_files:
        dst = os.path.join(te_dir, os.path.basename(f))
        if not os.path.exists(dst): os.symlink(f, dst)
    try:
        pth = os.path.join(wd, "pth")
        if not glob.glob(os.path.join(pth, "*", "*.pth")):
            t0 = time.time()
            training_class({"patch_x": 150, "patch_y": 150, "patch_t": 150, "overlap_factor": 0.25, "scale_factor": 1,
                            "select_img_num": 100000, "train_datasets_size": CFG.deepcad_train_size, "datasets_path": tr_dir,
                            "pth_dir": pth, "onnx_dir": os.path.join(wd, "onnx"), "batch_size": 1,
                            "n_epochs": CFG.deepcad_epochs, "num_workers": 0, "fmap": 16, "GPU": "0", "lr": 5e-5,
                            "b1": 0.5, "b2": 0.999, "visualize_images_per_epoch": False,
                            "save_test_images_per_epoch": False, "colab_display": False, "result_display": ""}).run()
            RESULTS["official_deepcad_train_time_s"] = time.time() - t0
        model_dir = sorted(glob.glob(os.path.join(pth, "*")))[-1]
        out_dir = os.path.join(wd, f"out_{tag}")
        t0 = time.time()
        testing_class({"patch_x": 150, "patch_y": 150, "patch_t": 150, "overlap_factor": CFG.deepcad_test_overlap, "scale_factor": 1,
                       "test_datasize": 10 ** 6, "datasets_path": te_dir, "pth_dir": pth, "output_dir": out_dir,
                       "fmap": 16, "GPU": "0", "num_workers": 0, "visualize_images_per_epoch": False,
                       "save_test_images_per_epoch": True, "colab_display": False,
                       "denoise_model": os.path.basename(model_dir)}).run()
        RESULTS.setdefault("official_deepcad_test_time_s", {})[tag] = time.time() - t0
        res = {}
        for f in test_files:
            hits = sorted(glob.glob(os.path.join(out_dir, "**", f"*{os.path.splitext(os.path.basename(f))[0]}*.tif"), recursive=True))
            if hits: res[os.path.basename(f)] = tifffile.imread(hits[-1]).astype(np.float32)
        return res
    except Exception as e:
        RESULTS.setdefault("official_deepcad_error", []).append(repr(e)); save_results(); return {}


# %% [markdown]
# ## Evaluation on synthetic data with ground truth (AI4Life F1-F3 and DeepCAD-RT)

# %%
def eval_gt_set(tag, noisy_files, gt_file, ssim_stride=1, official=None, nmax=None, only=None):
    gt = norm_max(read_stack(gt_file, nmax))
    masks = gt_rois(gt)
    gt_tr = roi_traces(gt, masks)
    per = {}
    PF = {}  # per-frame PSNR for paired block-bootstrap differences
    for f in noisy_files:
        fn = os.path.basename(f)
        noisy = norm_max(read_stack(f, nmax))
        n = min(len(gt), len(noisy)); g = gt[:n]; noisy = noisy[:n]
        # one output volume in memory at a time (6000-frame volumes are ~6 GB each)
        runs = [("Raw", None)] + [(f"{nm}|s{s}", m) for (nm, s), m in TRAINED.items() if only is None or nm in only]
        if official and fn in official:
            runs.append(("DeepCAD-RT (official)", "official"))
        qual = tag == "ai4life" and fn == os.path.basename(noisy_files[-1])
        qf, qt = {"GT": g[n // 2]}, {"gt": gt_tr[:5]}
        for key, m in runs:
            if m is None:
                o, times, mem = noisy, [0.0], float("nan")
            elif m == "official":
                o, times, mem = official.pop(fn)[:n], [RESULTS["official_deepcad_test_time_s"][tag] / len(noisy_files)], float("nan")
            else:
                reps = CFG.runtime_repeats if f == noisy_files[0] else 1   # repeated timing on the first file only
                o, times, mem = timed_denoise(m, noisy, reps)
            o = affine_match(o, g)
            ps, ss, nr = per_frame(o, g, ssim_stride)
            bd = np.r_[0:HALF, n - HALF:n]
            inner = np.setdiff1d(np.arange(n), bd)
            tr = trace_fidelity(roi_traces(o, masks), gt_tr)
            per.setdefault(key, {})[fn] = {
                "psnr": float(ps.mean()), "psnr_ci": block_boot_ci(ps), "ssim": float(ss.mean()),
                "ssim_ci": block_boot_ci(ss, block=max(2, CFG.block // ssim_stride)), "nrmse": float(nr.mean()),
                "psnr_boundary_frames": float(ps[bd].mean()), "psnr_interior_frames": float(ps[inner].mean()),
                "runtime_s_mean": float(np.mean(times)), "runtime_s_all": [float(t) for t in times],
                "fps": float(n / np.mean(times)) if np.mean(times) > 0 else float("nan"), "peak_mem_MiB": mem,
                "frames": int(n), **{k: v for k, v in tr.items() if not k.startswith("_")}}
            PF.setdefault(key, {})[fn] = ps
            if qual:
                qf[key] = o[n // 2].copy(); qt[key] = roi_traces(o, masks[:5])
            print(tag, fn, key, f"PSNR {ps.mean():.2f} SSIM {ss.mean():.4f} r {tr['trace_r_median']:.3f} F1 {tr['event_f1_mean']:.3f}")
            del o
        if qual:
            np.save(os.path.join(CFG.out, "qual_frames.npy"), qf)
            np.save(os.path.join(CFG.out, "qual_traces.npy"), qt)
        del noisy
    # paired per-frame PSNR difference STAU-Net minus each other model, block-bootstrap CI, per file
    stau = f"STAU-Net|s{CFG.seeds[0]}"
    diffs = {}
    for key in PF:
        if key == stau or stau not in PF: continue
        diffs[key] = {fn: {"delta_psnr": float((PF[stau][fn] - PF[key][fn]).mean()),
                           "ci": block_boot_ci(PF[stau][fn] - PF[key][fn])} for fn in PF[key]}
    return {"per_file": per, "paired_delta_psnr_vs_stau": diffs, "n_gt_rois": len(masks)}


official_ai = run_official_deepcad(P["val"], "ai4life") if CFG.OFFICIAL_DEEPCAD else {}
RESULTS["ai4life"] = eval_gt_set("ai4life", P["val"], P["val_gt"], 1, official_ai); save_results()

if dcrt_gt and dcrt_noisy:
    official_dc = {}
    if CFG.OFFICIAL_DEEPCAD:   # official code reads whole files, so give it truncated copies
        tdir = os.path.join(CFG.root, "deepcadrt_trunc"); os.makedirs(tdir, exist_ok=True)
        trunc = []
        for f in dcrt_noisy:
            dst = os.path.join(tdir, os.path.basename(f))
            if not os.path.exists(dst): tifffile.imwrite(dst, read_stack(f, CFG.dcrt_frames).astype(np.uint16) if not SMOKE else read_stack(f, CFG.dcrt_frames))
            trunc.append(dst)
        official_dc = run_official_deepcad(trunc, "dcrt")
    RESULTS["deepcadrt"] = eval_gt_set("dcrt", dcrt_noisy, dcrt_gt[0], CFG.dcrt_ssim_stride, official_dc, CFG.dcrt_frames); save_results()
    # scalability: full-length volume, STAU-Net vs the two heavier re-implementations (single timed pass)
    if dcrt_scal and not CFG.ONLY_OFFICIAL:
        rr = CFG.runtime_repeats; CFG.runtime_repeats = 1
        RESULTS["scalability"] = eval_gt_set("scal", dcrt_scal[:1], dcrt_gt[0], 8, None, None,
                                             only=("STAU-Net", "ViT-UNet", "DeepCAD (reimpl.)"))["per_file"]
        CFG.runtime_repeats = rr; save_results()


# %% [markdown]
# ## Cross-file statistics: paired tests over all independent test files, t-based 95% CIs

# %%
def cross_file():
    files = {}
    for tag in ("ai4life", "deepcadrt"):
        if tag in RESULTS:
            for key, d in RESULTS[tag]["per_file"].items():
                for fn, v in d.items():
                    files.setdefault(key, {})[f"{tag}/{fn}"] = v
    stau = f"STAU-Net|s{CFG.seeds[0]}"
    out = {}
    for key, d in files.items():
        ps = [v["psnr"] for v in d.values()]; ss = [v["ssim"] for v in d.values()]
        out[key] = {"n_files": len(ps), "psnr_mean": float(np.mean(ps)), "psnr_ci95": t_ci(ps),
                    "ssim_mean": float(np.mean(ss)), "ssim_ci95": t_ci(ss)}
        if key != stau and stau in files:
            common = sorted(set(d) & set(files[stau]))
            a = np.array([files[stau][c]["psnr"] for c in common]); b = np.array([d[c]["psnr"] for c in common])
            if len(common) >= 2:
                out[key]["paired_t_p"] = float(stats.ttest_rel(a, b).pvalue)
                out[key]["wilcoxon_p"] = float(stats.wilcoxon(a, b).pvalue) if len(common) >= 2 and np.any(a != b) else float("nan")
                out[key]["mean_delta_psnr_stau_minus_model"] = float((a - b).mean())
                out[key]["delta_ci95"] = t_ci(a - b)
                # smallest detectable effect at 80% power (paired t, alpha .05): d * sd
                sd = (a - b).std(ddof=1)
                from scipy.stats import nct
                def power(d):
                    df = len(a) - 1; tc = stats.t.ppf(0.975, df); nc = d * math.sqrt(len(a))
                    return 1 - nct.cdf(tc, df, nc) + nct.cdf(-tc, df, nc)
                dmin = next((d for d in np.arange(0.05, 20, 0.05) if power(d) >= 0.8), float("nan"))
                out[key]["min_detectable_delta_psnr_80pct_power"] = float(dmin * sd)
    return out


RESULTS["cross_file"] = cross_file(); save_results()


# %% [markdown]
# ## Cost: parameters, FLOPs, FPS

# %%
RESULTS["cost"] = {}
for (name, s), m in TRAINED.items():
    if s != CFG.seeds[0]: continue
    RESULTS["cost"][name] = {"params": int(sum(p.numel() for p in m.parameters())),
                             "gflops_per_490x490_frame": flops_per_frame(m) / 1e9}
if CFG.OFFICIAL_DEEPCAD:
    try:  # official DeepCAD-RT network as configured above (fmap 16); FLOPs per voxel x frame area (no tile overlap)
        from deepcad.network import Network_3D_Unet
        from torch.utils.flop_counter import FlopCounterMode
        net = Network_3D_Unet(in_channels=1, out_channels=1, f_maps=16, final_sigmoid=True).eval()
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            net(torch.zeros(1, 1, 32, 64, 64))
        RESULTS["cost"]["DeepCAD-RT (official)"] = {"params": int(sum(p.numel() for p in net.parameters())),
                                                    "gflops_per_490x490_frame": fc.get_total_flops() / (32 * 64 * 64) * 490 * 490 / 1e9}
    except Exception as e:
        RESULTS.setdefault("official_deepcad_error", []).append("cost: " + repr(e))
save_results(); print(json.dumps(RESULTS["cost"], indent=1))


# %% [markdown]
# ## Real recording: Neurofinder 00.00 (models trained on AI4Life only; zero-shot)

# %%
def nf_masks(shape, swap):
    regions = json.load(open(P["nf_regions"]))
    masks = []
    for r in regions:
        c = np.asarray(r["coordinates"])
        rr, cc = (c[:, 1], c[:, 0]) if swap else (c[:, 0], c[:, 1])
        ok = (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1])
        mk = np.zeros(shape, bool); mk[rr[ok], cc[ok]] = True; masks.append(mk)
    return masks


def contrast(img, masks):
    inside = np.any(masks, 0)
    ring = ndimage.binary_dilation(inside, iterations=6) & ~inside   # local background annulus
    return float(img[inside].mean() / img[~inside].mean()), float(img[inside].mean() / img[ring].mean())


def snr_proxy(v):
    base = ndimage.gaussian_filter(v, (0, 2, 2))
    return float(10 * np.log10((base ** 2).mean() / ((v - base) ** 2).mean()))


if os.path.isdir(P["nf_images"]) and not CFG.ONLY_OFFICIAL:
    nf = norm_max(read_stack(P["nf_images"]))
    T, H, W = nf.shape
    mean_img = nf.mean(0)
    orient = {}
    for swap in (False, True):
        orient[swap] = contrast(mean_img, nf_masks((H, W), swap))[0]
    swap = max(orient, key=orient.get)          # the orientation whose ROIs sit on bright somata
    masks = nf_masks((H, W), swap)
    RESULTS["neurofinder_roi_check"] = {"contrast_rowcol": orient[False], "contrast_swapped": orient[True],
                                        "chosen": "swapped (x,y)" if swap else "as stored (row,col)", "n_rois": len(masks)}
    raw_tr = roi_traces(nf, masks)
    runs = [("Noisy input", None)] + [(nm, m) for (nm, s), m in TRAINED.items() if s == CFG.seeds[0]]
    res, frames = {}, {"mean": mean_img, "masks": np.any(masks, 0)}
    for key, m in runs:
        if m is None:
            o, times = nf, [0.0]
        else:
            o, times, _ = timed_denoise(m, nf, 1)
        c_glob, c_local = contrast(o.mean(0), masks)
        tf = trace_fidelity(roi_traces(o, masks), raw_tr)
        res[key] = {"snr_proxy_db": snr_proxy(o), "temporal_consistency": float(np.abs(np.diff(o, axis=0)).mean()),
                    "contrast_global": c_glob, "contrast_local": c_local,
                    "trace_r_vs_raw_median": tf["trace_r_median"], "event_f1_vs_raw": tf["event_f1_mean"],
                    "amp_ratio_vs_raw": tf["amp_ratio_median"], "runtime_s_mean": float(np.mean(times)),
                    "fps": float(T / np.mean(times)) if np.mean(times) > 0 else float("nan")}
        frames[key] = o[T // 2].copy()
        print("neurofinder", key, res[key])
        del o
    RESULTS["neurofinder"] = res
    np.save(os.path.join(CFG.out, "nf_frames.npy"), frames)
    save_results()


# %% [markdown]
# ## Figures (Pareto, qualitative F3, traces, Neurofinder overlay)

# %%
if CFG.ONLY_OFFICIAL:
    save_results(); print("DONE (official DeepCAD-RT only) ->", CFG.out); raise SystemExit
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 8})
S0 = f"|s{CFG.seeds[0]}"
show = ["Raw", "DnCNN", "DeepCAD (reimpl.)", "DeepCAD-RT (official)", "ViT-UNet", "STAU-Net"]


def lab(k): return k.replace(S0, "")


cf = RESULTS["cross_file"]; ai = RESULTS["ai4life"]["per_file"]
fig, ax = plt.subplots(figsize=(3.4, 2.4), dpi=300)
for k in ai:
    if lab(k) == "Raw" or "w/o" in lab(k): continue
    rt = np.mean([v["runtime_s_mean"] for v in ai[k].values()]); ps = np.mean([v["psnr"] for v in ai[k].values()])
    ax.scatter(rt, ps, s=18); ax.annotate(lab(k), (rt, ps), fontsize=6, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("Mean runtime per 1500-frame volume (s)"); ax.set_ylabel("Mean PSNR (dB)"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(CFG.out, "fig_pareto.png")); plt.close(fig)

q = np.load(os.path.join(CFG.out, "qual_frames.npy"), allow_pickle=True).item()
keys = ["Raw"] + [k for k in q if lab(k) in show[1:]] + ["GT"]
fig, axs = plt.subplots(1, len(keys), figsize=(7.0, 1.6), dpi=300)
lo, hi = np.percentile(q["GT"], [1, 99.7])
for a, k in zip(axs, keys):
    a.imshow(q[k], cmap="gray", vmin=lo, vmax=hi); a.set_title(lab(k), fontsize=6); a.axis("off")
fig.tight_layout(); fig.savefig(os.path.join(CFG.out, "fig_qual_f3.png")); plt.close(fig)

qt = np.load(os.path.join(CFG.out, "qual_traces.npy"), allow_pickle=True).item()
fig, ax = plt.subplots(figsize=(3.4, 2.2), dpi=300)
i = 0
for k in ["Raw", f"STAU-Net{S0}", f"ViT-UNet{S0}", f"DeepCAD (reimpl.){S0}"]:
    if k in qt: ax.plot(dff(qt[k][i]), lw=.6, label=lab(k))
ax.plot(dff(qt["gt"][i]), "k", lw=.8, label="Ground truth")
ax.set_xlabel("Frame"); ax.set_ylabel("ΔF/F"); ax.legend(fontsize=5, ncol=2); fig.tight_layout()
fig.savefig(os.path.join(CFG.out, "fig_traces.png")); plt.close(fig)

if "neurofinder" in RESULTS:
    nfq = np.load(os.path.join(CFG.out, "nf_frames.npy"), allow_pickle=True).item()
    keys = ["Noisy input", "DeepCAD (reimpl.)", "ViT-UNet", "STAU-Net"]
    fig, axs = plt.subplots(1, len(keys) + 1, figsize=(7.0, 1.6), dpi=300)
    for a, k in zip(axs, keys):
        im = nfq[k]; lo, hi = np.percentile(im, [1, 99.7]); a.imshow(im, cmap="gray", vmin=lo, vmax=hi); a.set_title(k, fontsize=6); a.axis("off")
    axs[-1].imshow(nfq["mean"], cmap="gray"); axs[-1].contour(nfq["masks"], [0.5], colors="r", linewidths=.3)
    axs[-1].set_title("Mean image + ROIs", fontsize=6); axs[-1].axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(CFG.out, "fig_neurofinder.png")); plt.close(fig)

save_results()
print("DONE ->", CFG.out)
