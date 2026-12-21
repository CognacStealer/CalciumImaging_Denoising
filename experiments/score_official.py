"""Score the official DeepCAD-RT outputs (Kaggle follow-up run) with the same metric code as the main run.

The official code saves its output in the input dtype (uint16), so slightly negative values wrapped to ~65535.
They are unwrapped here (v > 60000 -> v - 65536); no legitimate output value exceeds ~45000.
Training stopped after epoch 1 of 3 (ONNX export failed: missing onnxscript), so the model is undertrained.

usage: python score_official.py <official output zip> <official results.json> <clean_30Hz tif> <main results.json> <out json>
"""
import ast, io, json, math, os, sys, zipfile
import numpy as np, tifffile
from scipy import stats, ndimage
from skimage.metrics import structural_similarity as sk_ssim
from skimage.filters import threshold_otsu

ZIP, OFFJ, GT, MAIN, OUT = sys.argv[1:6]
SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stau_revision.py")).read()
tree = ast.parse(SRC)
ns = dict(np=np, stats=stats, ndimage=ndimage, sk_ssim=sk_ssim, threshold_otsu=threshold_otsu, math=math, os=os)
exec(ast.get_source_segment(SRC, next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CFG")), ns)
ns.update(HALF=5)
for n in tree.body:
    if isinstance(n, ast.FunctionDef):
        exec(ast.get_source_segment(SRC, n), ns)
CFG = ns["CFG"]

R = json.load(open(MAIN))
O = json.load(open(OFFJ))
N = 1500
with tifffile.TiffFile(GT) as tf:
    gt = ns["norm_max"](np.stack([tf.pages[i].asarray() for i in range(N)]).astype(np.float32))
masks = ns["gt_rois"](gt)
gt_tr = ns["roi_traces"](gt, masks)
assert len(masks) == R["deepcadrt"]["n_gt_rois"], (len(masks), R["deepcadrt"]["n_gt_rois"])

z = zipfile.ZipFile(ZIP)
t_per = O["official_deepcad_test_time_s"]["dcrt"] / 5
per = {}
for fn in R["deepcadrt"]["per_file"]["Raw"]:
    stem = fn.replace(".tif", "")
    name = next(x for x in z.namelist() if stem in x and x.endswith("_output.tif"))
    with tifffile.TiffFile(io.BytesIO(z.read(name))) as tf:
        o = np.stack([p.asarray() for p in tf.pages[:N]]).astype(np.int32)
    wrapped = float((o > 60000).mean())
    o = np.where(o > 60000, o - 65536, o).astype(np.float32)
    o = ns["affine_match"](o, gt)
    ps, ss, nr = ns["per_frame"](o, gt, CFG.dcrt_ssim_stride)
    bd = np.r_[0:5, N - 5:N]; inner = np.setdiff1d(np.arange(N), bd)
    tr = ns["trace_fidelity"](ns["roi_traces"](o, masks), gt_tr)
    per[fn] = {"psnr": float(ps.mean()), "psnr_ci": ns["block_boot_ci"](ps), "ssim": float(ss.mean()),
               "ssim_ci": ns["block_boot_ci"](ss, block=max(2, CFG.block // CFG.dcrt_ssim_stride)), "nrmse": float(nr.mean()),
               "psnr_boundary_frames": float(ps[bd].mean()), "psnr_interior_frames": float(ps[inner].mean()),
               "runtime_s_mean": t_per, "runtime_s_all": [t_per], "fps": N / t_per, "peak_mem_MiB": float("nan"),
               "frames": N, "wrapped_pixel_fraction": wrapped, **{k: v for k, v in tr.items() if not k.startswith("_")}}
    print(fn, f"PSNR {ps.mean():.2f} SSIM {ss.mean():.4f} r {tr['trace_r_median']:.3f} amp {tr['amp_ratio_median']:.2f} "
              f"F1 {tr['event_f1_mean']:.3f} wrapped {wrapped:.4f}", flush=True)
    del o

K = "DeepCAD-RT (official)"
R["deepcadrt"]["per_file"][K] = per
R.setdefault("cost", {})[K] = O["cost"][K]
R["official_deepcad"] = {"train_patches": 2000, "epochs_planned": 3, "epochs_completed": 1, "test_overlap": 0.4,
                         "test_time_s_5_files": O["official_deepcad_test_time_s"]["dcrt"],
                         "stop_reason": O.get("official_deepcad_error"), "evaluated_on": "DeepCAD-RT only (AI4Life step aborted)"}
ns["RESULTS"] = R
R["cross_file"] = ns["cross_file"]()
json.dump(R, open(OUT, "w"), indent=1, default=float)
print("saved", OUT)
