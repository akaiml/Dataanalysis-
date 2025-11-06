#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov  4 23:36:59 2025

@author: akaimal
"""

# --- Cell 0: overlay + labels ---
import os, json
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from matplotlib.path import Path

# paths
ROOT = "/Users/akaimal/Downloads/"
SPATIAL = f"{ROOT}/KC1_10x_Visium/10x_Visium/spatial"
RESULTS = f"{ROOT}/results"
os.makedirs(RESULTS, exist_ok=True)

# load hires image + scalefactors + spot positions
img = np.array(Image.open(f"{SPATIAL}/tissue_hires_image.png").convert("RGB"))
with open(f"{SPATIAL}/scalefactors_json.json") as f:
    scalef = json.load(f)
spot_diam = float(scalef.get("spot_diameter_fullres", 30.0))

pos = pd.read_csv(f"{SPATIAL}/tissue_positions.csv")
# normalize column names if needed
if "pxl_row" not in pos.columns and "pxl_row_in_fullres" in pos.columns:
    pos = pos.rename(columns={"pxl_row_in_fullres":"pxl_row","pxl_col_in_fullres":"pxl_col"})
assert {"barcode","in_tissue","pxl_row","pxl_col"}.issubset(pos.columns)

# define a temporary TLS rectangle in pixel coords (tweak these 4 numbers after you view the overlay)
H, W = img.shape[:2]
x0, y0 = int(W*0.58), int(H*0.32)   # left, top
x1, y1 = int(W*0.88), int(H*0.62)   # right, bottom
tls_poly = np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
tls_path = Path(tls_poly)

def assign_region(r):
    if int(r["in_tissue"]) != 1:
        return "outside"
    pt = (float(r["pxl_col"]), float(r["pxl_row"]))
    return "TLS" if tls_path.contains_point(pt) else "nonTLS"

pos["region"] = pos.apply(assign_region, axis=1)
labels_path = f"{RESULTS}/spot_labels.csv"
pos[["barcode","pxl_row","pxl_col","in_tissue","region"]].to_csv(labels_path, index=False)

# draw overlay
fig, ax = plt.subplots(figsize=(8,8), dpi=200)
ax.imshow(img)
ax.add_patch(Polygon(tls_poly, fill=False, linewidth=2))
r = spot_diam/2.0
for _, rr in pos.iterrows():
    if rr["region"] == "outside":
        continue
    cx, cy = float(rr["pxl_col"]), float(rr["pxl_row"])
    col = "red" if rr["region"]=="TLS" else "cyan"
    ax.add_patch(Circle((cx, cy), r, fill=False, linewidth=0.5, color=col))
ax.set_axis_off()
out_png = f"{RESULTS}/fig1_overlay.png"
plt.savefig(out_png, bbox_inches="tight", pad_inches=0.05, dpi=200)
plt.close(fig)

print("Saved:", out_png)
print("Saved:", labels_path)
print("Counts → TLS:", (pos.region=="TLS").sum(),
      "non-TLS:", (pos.region=="nonTLS").sum(),
      "outside:", (pos.region=="outside").sum())
# --- Step 1: feature extraction ---
# --- Step 1: robust feature extraction ---
import os, json
import numpy as np
import pandas as pd
from PIL import Image
from skimage import color, filters, feature, util
from skimage.color import rgb2hed

ROOT    = "/Users/akaimal/Downloads/"
SPATIAL = f"{ROOT}/KC1_10x_Visium/10x_Visium/spatial"
RESULTS = f"{ROOT}/results"
os.makedirs(RESULTS, exist_ok=True)

# load image + scalefactor + labels from previous step
img = np.array(Image.open(f"{SPATIAL}/tissue_hires_image.png").convert("RGB"))
with open(f"{SPATIAL}/scalefactors_json.json") as f:
    scalef = json.load(f)
spot_diam = float(scalef.get("spot_diameter_fullres", 30.0))

labels = pd.read_csv(f"{RESULTS}/spot_labels.csv")

# keep only on-tissue TLS/nonTLS and valid centroids inside image
H, W = img.shape[:2]
labels = labels[
    (labels["in_tissue"]==1) &
    (labels["region"].isin(["TLS","nonTLS"])) &
    (labels["pxl_row"].between(0, H-1)) &
    (labels["pxl_col"].between(0, W-1))
].copy()


def extract_patch(img, cy, cx, size):
    H, W = img.shape[:2]
    cy = int(cy); cx = int(cx)

    # if center is outside image, skip by returning None
    if cx < 0 or cy < 0 or cx >= W or cy >= H:
        return None

    half = size // 2
    r0 = max(cy - half, 0)
    r1 = min(cy + half, H)
    c0 = max(cx - half, 0)
    c1 = min(cx + half, W)

    # if window collapsed (empty), fallback to a 1x1 window at nearest valid pixel
    if r0 >= r1 or c0 >= c1:
        r0 = min(max(cy, 0), H-1)
        c0 = min(max(cx, 0), W-1)
        r1, c1 = r0 + 1, c0 + 1

    patch = img[r0:r1, c0:c1, :]

    # pad to fixed size using 'edge' (safe for tiny patches)
    pad_r = max(0, size - patch.shape[0])
    pad_c = max(0, size - patch.shape[1])
    patch = np.pad(patch,
                   ((0, pad_r), (0, pad_c), (0, 0)),
                   mode="edge")

    # enforce 3-channel RGB
    if patch.ndim == 2:
        patch = np.stack([patch]*3, axis=-1)
    elif patch.shape[-1] == 4:
        patch = patch[:, :, :3]
    elif patch.shape[-1] != 3:
        ch0 = patch[..., 0]
        patch = np.stack([ch0, ch0, ch0], axis=-1)

    return patch


def patch_features(patch_rgb):
    # skimage color ops are happier with float in [0,1]
    patch_rgb = util.img_as_float(patch_rgb)

    hed = rgb2hed(patch_rgb)
    Hc, Ec = hed[:,:,0], hed[:,:,1]
    feats = {
        "h_mean": float(Hc.mean()), "h_std": float(Hc.std()),
        "e_mean": float(Ec.mean()), "e_std": float(Ec.std()),
    }
    gray = color.rgb2gray(patch_rgb)
    gray_u8 = util.img_as_ubyte(gray)
    glcm = feature.graycomatrix(gray_u8, distances=[1,2,4],
                                angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                                symmetric=True, normed=True)
    feats["glcm_contrast"]    = float(feature.graycoprops(glcm, "contrast").mean())
    feats["glcm_homogeneity"] = float(feature.graycoprops(glcm, "homogeneity").mean())
    feats["glcm_energy"]      = float(feature.graycoprops(glcm, "energy").mean())
    feats["lap_var"]          = float(filters.laplace(gray).var())
    return feats

PATCH_SIZE = int(round(spot_diam * 1.5))
rows = []
for _, r in labels.iterrows():
    patch = extract_patch(img, r.pxl_row, r.pxl_col, PATCH_SIZE)
    if patch is None:
        continue
    feats = patch_features(patch)
    feats.update({"barcode": r.barcode, "region": r.region,
                  "pxl_row": r.pxl_row, "pxl_col": r.pxl_col})
    rows.append(feats)

feat_df = pd.DataFrame(rows)
out_csv = f"{RESULTS}/spot_features.csv"
feat_df.to_csv(out_csv, index=False)
print("Saved:", out_csv, "| shape:", feat_df.shape)
print("TLS:", (feat_df.region=="TLS").sum(), "| non-TLS:", (feat_df.region=="nonTLS").sum())



# --- Step 2: distributions + classifier ---
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_curve, roc_auc_score

ROOT    = "/Users/akaimal/Downloads/"
RESULTS = f"{ROOT}/results"

df = pd.read_csv(f"{RESULTS}/spot_features.csv")
df = df[df["region"].isin(["TLS","nonTLS"])].copy()

y = (df["region"]=="TLS").astype(int).values
feat_cols = ["h_mean","h_std","e_mean","e_std",
             "glcm_contrast","glcm_homogeneity","glcm_energy","lap_var"]
X = df[feat_cols].values

# Fig 2: feature distributions (3 key features)
fig = plt.figure(figsize=(9,7), dpi=150)
for i, f in enumerate(["glcm_contrast","lap_var","h_mean"], start=1):
    ax = plt.subplot(3,1,i)
    ax.boxplot([df.loc[df.region=="TLS", f].values,
                df.loc[df.region=="nonTLS", f].values],
               labels=["TLS","non-TLS"], showfliers=True)
    ax.set_ylabel(f)
    if i==1: ax.set_title("TLS vs non-TLS — feature distributions")
plt.tight_layout()
plt.savefig(f"{RESULTS}/fig2_feature_distributions.png", bbox_inches="tight", dpi=200)
plt.close(fig)

# Classifier: LR (balanced) with 5-fold stratified CV
pipe = make_pipeline(StandardScaler(),
                     LogisticRegression(max_iter=200, class_weight="balanced", solver="lbfgs"))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:,1]
auc = roc_auc_score(y, y_proba)
fpr, tpr, _ = roc_curve(y, y_proba)

fig = plt.figure(figsize=(6,6), dpi=150)
plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
plt.plot([0,1],[0,1],'--', linewidth=1)
plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.title("TLS vs non-TLS — ROC (5-fold CV)"); plt.legend(loc="lower right")
plt.savefig(f"{RESULTS}/fig3_classification.png", bbox_inches="tight", dpi=200)
plt.close(fig)
print("AUC:", auc)

# Coefficients for interpretability
pipe.fit(X, y)
coef_df = pd.DataFrame({"feature": feat_cols,
                        "coef": pipe.named_steps["logisticregression"].coef_[0]}).sort_values("coef", ascending=False)
coef_df.to_csv(f"{RESULTS}/clf_report.csv", index=False)
print("Saved:", f"{RESULTS}/clf_report.csv")


# --- Step 3: spatial statistics (Ripley-like, Moran's I, kNN clustering) ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import os

ROOT    = "/Users/akaimal/Downloads/"
RESULTS = f"{ROOT}/results"

df = pd.read_csv(f"{RESULTS}/spot_features.csv")
df = df[df["region"].isin(["TLS","nonTLS"])].copy()

# --- Ripley-like neighbor summary (simple, unnormalized counts) ---
tls_xy = df.loc[df.region=="TLS",    ["pxl_col","pxl_row"]].values
non_xy = df.loc[df.region=="nonTLS", ["pxl_col","pxl_row"]].values

def neighbor_counts_within_radii(xy, radii):
    if xy.shape[0] < 2:
        return np.zeros_like(radii, dtype=float)
    tree = cKDTree(xy)
    counts = []
    for r in radii:
        n = 0
        for p in xy:
            # minus 1 to remove self
            n += len(tree.query_ball_point(p, r)) - 1
        counts.append(n)
    return np.array(counts, dtype=float)

# Subsample non-TLS for readability/speed
rng = np.random.default_rng(42)
if non_xy.shape[0] > 1500:
    idx = rng.choice(non_xy.shape[0], 1500, replace=False)
    non_xy_plot = non_xy[idx]
else:
    non_xy_plot = non_xy

radii = np.arange(40, 321, 40)  # pixels (tweak if you like)
tls_counts = neighbor_counts_within_radii(tls_xy, radii)
non_counts = neighbor_counts_within_radii(non_xy_plot, radii)

plt.figure(figsize=(6,5), dpi=150)
plt.plot(radii, tls_counts, label="TLS")
plt.plot(radii, non_counts, label="non-TLS (subsampled)")
plt.xlabel("Radius (pixels)")
plt.ylabel("Neighbor count (unnormalized)")
plt.title("Ripley-like neighbor summary (spot centroids)")
plt.legend()
plt.savefig(f"{RESULTS}/fig4_ripleysK.png", bbox_inches="tight", dpi=200)
plt.close()

# --- Moran's I on a texture feature + kNN graph clustering coeff ---
feat_name = "glcm_contrast"  # change to another feature to compare

def morans_I_knn(xy, vals, k=6):
    n = xy.shape[0]
    if n <= k or n < 3:
        return np.nan
    tree = cKDTree(xy)
    d, idxs = tree.query(xy, k=k+1)
    idxs = idxs[:,1:]  # drop self
    x = vals.astype(float)
    xb = x.mean()
    den = ((x - xb)**2).sum()
    if den == 0:
        return np.nan
    num = 0.0
    W = 0
    for i in range(n):
        for j in idxs[i]:
            num += (x[i] - xb) * (x[j] - xb)
            W += 1
    return (n / W) * (num / den)

def knn_clustering_coeff(xy, k=6):
    n = xy.shape[0]
    if n <= k or n < 3:
        return np.nan
    tree = cKDTree(xy)
    _, idxs = tree.query(xy, k=k+1)
    idxs = idxs[:,1:]
    neigh_sets = [set(neis) for neis in idxs]
    coeffs = []
    for i, neigh in enumerate(neigh_sets):
        deg = len(neigh)
        if deg < 2:
            coeffs.append(0.0); continue
        lst = list(neigh)
        links = 0; poss = deg*(deg-1)/2
        for a in range(deg):
            for b in range(a+1, deg):
                if lst[b] in neigh_sets[lst[a]]:
                    links += 1
        coeffs.append(links/poss)
    return float(np.mean(coeffs)) if len(coeffs) else np.nan

tls_vals  = df.loc[df.region=="TLS",    feat_name].values
non_vals  = df.loc[df.region=="nonTLS", feat_name].values

tls_I  = morans_I_knn(tls_xy, tls_vals, k=6)
non_I  = morans_I_knn(non_xy, non_vals, k=6)
tls_cc = knn_clustering_coeff(tls_xy, k=6)
non_cc = knn_clustering_coeff(non_xy, k=6)

plt.figure(figsize=(6,5), dpi=150)
x = np.arange(2); w = 0.35
plt.bar(x - w/2, [tls_I, tls_cc], width=w, label="TLS")
plt.bar(x + w/2, [non_I, non_cc], width=w, label="non-TLS")
plt.xticks(x, ["Moran's I\n(texture)", "kNN clustering\ncoefficient"])
plt.ylabel("Value")
plt.title(f"Spatial stats on image feature ({feat_name})")
plt.legend()
plt.savefig(f"{RESULTS}/fig5_spatial_stats.png", bbox_inches="tight", dpi=200)
plt.close()

print({"tls_MoransI": tls_I, "non_MoransI": non_I,
       "tls_kNNclust": tls_cc, "non_kNNclust": non_cc,
       "saved": ["fig4_ripleysK.png","fig5_spatial_stats.png"]})


from scipy.spatial import cKDTree, ConvexHull
import numpy as np
import matplotlib.pyplot as plt

def hull_area(xy):
    if xy.shape[0] < 3: return np.nan
    return ConvexHull(xy).area  # 2D hull perimeter? On some SciPy versions use .volume for area
    # If .area returns perimeter on your SciPy, switch to:
    # return ConvexHull(xy).volume

def normalized_K(xy, radii):
    n = xy.shape[0]
    if n < 5: 
        return np.full_like(radii, np.nan, dtype=float)
    # hull 'area' in 2D is ConvexHull(...).volume for many SciPy versions:
    A = ConvexHull(xy).volume if hasattr(ConvexHull(xy),'volume') else ConvexHull(xy).area
    rho = n / A
    tree = cKDTree(xy)
    vals = []
    for r in radii:
        # per-point neighbor count (exclude self), average across points
        cnts = np.array([len(tree.query_ball_point(p, r)) - 1 for p in xy], dtype=float)
        exp = rho * np.pi * (r**2) + 1e-12
        vals.append((cnts.mean()) / exp)
    return np.array(vals)

radii = np.arange(40, 321, 40)
tls_K  = normalized_K(tls_xy, radii)
non_K  = normalized_K(non_xy_plot, radii)

plt.figure(figsize=(6,5), dpi=150)
plt.plot(radii, tls_K, label="TLS")
plt.plot(radii, non_K, label="non-TLS (subsampled)")
plt.axhline(1.0, linestyle="--", linewidth=1)
plt.xlabel("Radius (pixels)"); plt.ylabel("K_norm (avg count / CSR expectation)")
plt.title("Ripley K (normalized to CSR)")
plt.legend(); plt.savefig(f"{RESULTS}/fig4_ripleysK_normalized.png", bbox_inches="tight", dpi=200); plt.close()


from scipy.spatial import cKDTree
import numpy as np

rng = np.random.default_rng(0)
feat_name = "lap_var"  # try lap_var or glcm_homogeneity
k_nn = 6
reps = 999  # permutations

def morans_I_knn(xy, vals, k=6):
    n = xy.shape[0]
    tree = cKDTree(xy)
    _, idxs = tree.query(xy, k=k+1); idxs = idxs[:,1:]
    x = (vals - vals.mean()) / (vals.std()+1e-12)
    xb = 0.0
    den = (x**2).sum()
    num, W = 0.0, 0
    for i in range(n):
        for j in idxs[i]:
            num += (x[i] - xb) * (x[j] - xb); W += 1
    return (n / W) * (num / den)

def perm_pvalue(xy, vals, k=6, reps=999):
    obs = morans_I_knn(xy, vals, k=k)
    greater = 0
    for _ in range(reps):
        perm = rng.permutation(vals)
        mi = morans_I_knn(xy, perm, k=k)
        if mi >= obs: greater += 1
    p = (greater + 1) / (reps + 1)
    return obs, p

# balance sizes
tls_idx = df.index[df.region=="TLS"].to_numpy()
non_idx = df.index[df.region=="nonTLS"].to_numpy()
m = len(tls_idx)
non_samp = rng.choice(non_idx, size=min(3*m, len(non_idx)), replace=False)  # 3x as many as TLS

for region, idx in [("TLS", tls_idx), ("non-TLS (balanced)", non_samp)]:
    xy = df.loc[idx, ["pxl_col","pxl_row"]].values
    vals = df.loc[idx, feat_name].values.astype(float)
    # z-score within region
    vals = (vals - vals.mean()) / (vals.std()+1e-12)
    I, p = perm_pvalue(xy, vals, k=k_nn, reps=reps)
    print(region, "Moran's I:", round(I,3), "perm p:", round(p,4))
    
# 4444444
import os, numpy as np, pandas as pd
import scanpy as sc

ROOT = "/Users/akaimal/Downloads/"
RESULTS = f"{ROOT}/results"
H5AD = f"{ROOT}/KC1_10x_Visium/h5ad_preprocessed/KC1.h5ad"
os.makedirs(RESULTS, exist_ok=True)

adata = sc.read_h5ad(H5AD)

# bring in your image-derived labels
lab = pd.read_csv(f"{RESULTS}/spot_labels.csv")  # columns: barcode, region, pxl_row, pxl_col, in_tissue
lab["barcode_norm"] = lab["barcode"].str.replace("-1","", regex=False)

# normalize adata barcodes too
adata.obs["barcode_norm"] = [s.replace("-1","") for s in adata.obs_names]

# map to adata
m = dict(zip(lab["barcode_norm"], lab["region"]))
adata.obs["region"] = adata.obs["barcode_norm"].map(m)
print(adata.obs["region"].value_counts(dropna=False))



# choose a small TLS signature
tls_genes = ["CXCL13","CCL19","LTA","LTB","CD3D","MS4A1"]
present = [g for g in tls_genes if g in adata.var_names]
missing = [g for g in tls_genes if g not in adata.var_names]
print("Present:", present, "| Missing:", missing)

# compute module score
sc.tl.score_genes(adata, gene_list=present, score_name="tls_module")

# summary by region + save
qc = adata.obs.groupby("region", dropna=False)["tls_module"].describe()
qc.to_csv(f"{RESULTS}/tls_module_describe_by_region.csv")
print(qc)


import matplotlib.pyplot as plt

dfp = adata.obs.dropna(subset=["region"])
fig = plt.figure(figsize=(6,5), dpi=150)
vals = [dfp.loc[dfp.region=="TLS","tls_module"].values,
        dfp.loc[dfp.region=="nonTLS","tls_module"].values]
plt.boxplot(vals, labels=["TLS","non-TLS"], showfliers=True)
plt.ylabel("TLS module score")
plt.title("TLS gene module score by region")
plt.savefig(f"{RESULTS}/fig_tls_module_by_region.png", bbox_inches="tight", dpi=200); plt.close()


from scipy.stats import mannwhitneyu
import numpy as np

dfp = adata.obs.dropna(subset=["region"]).copy()
a = dfp.loc[dfp.region=="TLS","tls_module"].values
b = dfp.loc[dfp.region=="nonTLS","tls_module"].values

U, p = mannwhitneyu(a, b, alternative="two-sided")

def cohens_d(x,y):
    nx, ny = len(x), len(y)
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    s = np.sqrt(((nx-1)*vx + (ny-1)*vy) / (nx+ny-2))
    return (x.mean()-y.mean())/s

def cliffs_delta(x,y):
    # O(n log n) version
    x_sorted, y_sorted = np.sort(x), np.sort(y)
    i=j=0; n1=len(x_sorted); n2=len(y_sorted); more=less=0
    while i<n1 and j<n2:
        if x_sorted[i] > y_sorted[j]:
            more += n1 - i; j += 1
        elif x_sorted[i] < y_sorted[j]:
            less += n2 - j; i += 1
        else:
            xi=x_sorted[i]
            while i<n1 and x_sorted[i]==xi: i+=1
            while j<n2 and y_sorted[j]==xi: j+=1
    return (more - less) / (n1*n2)

out = pd.DataFrame([{
    "test":"TLS module (RNA)",
    "n_TLS":len(a), "n_nonTLS":len(b),
    "U":U, "p":p,
    "cohens_d":cohens_d(a,b),
    "cliffs_delta":cliffs_delta(a,b)
}])
out.to_csv(f"{RESULTS}/tls_module_stats.csv", index=False)
print(out)

imgf = pd.read_csv(f"{RESULTS}/spot_features.csv")   # your earlier output
imgf["barcode_norm"] = imgf["barcode"].str.replace("-1","", regex=False)

# align by barcode_norm to adata rows
imgf_aligned = imgf.set_index("barcode_norm").reindex(adata.obs["barcode_norm"])
imgf_cols = ["h_mean","h_std","e_mean","e_std","glcm_contrast","glcm_homogeneity","glcm_energy","lap_var"]
adata.obsm["img_features"] = imgf_aligned[imgf_cols].to_numpy()
adata.uns["img_feature_names"] = imgf_cols


from scipy.stats import spearmanr

rows = []
tls_vec = adata.obs["tls_module"].to_numpy()
img_mat = adata.obsm["img_features"]

for i, fname in enumerate(adata.uns["img_feature_names"]):
    x = tls_vec
    y = img_mat[:, i]
    # drop NaNs safely
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        r, p = np.nan, np.nan
    else:
        r, p = spearmanr(x[m], y[m])
    rows.append({"feature": fname, "spearman_r": r, "p": p})

corr_df = pd.DataFrame(rows)
corr_df.to_csv(f"{RESULTS}/rna_image_spearman_tls_module.csv", index=False)
print(corr_df.sort_values("spearman_r", ascending=False))


import squidpy as sq

# make sure spatial coords exist
if "spatial" not in adata.obsm:
    pos = pd.read_csv(f"{RESULTS}/spot_labels.csv")
    pos["barcode_norm"] = pos["barcode"].str.replace("-1","", regex=False)
    xy = pos.set_index("barcode_norm").loc[adata.obs["barcode_norm"], ["pxl_col","pxl_row"]].to_numpy()
    adata.obsm["spatial"] = xy

# make clusters if missing (you already did most of this above)
if "leiden" not in adata.obs.columns:
    sc.pp.normalize_total(adata, inplace=False)
    sc.pp.log1p(adata)
    sc.pp.pca(adata, n_comps=30)
    sc.pp.neighbors(adata)
    sc.tl.leiden(adata, key_added="leiden", resolution=0.5)

# --- Squidpy spatial graph (fix: use n_neighs) ---
try:
    sq.gr.spatial_neighbors(adata, coord_type="generic", n_neighs=6)
except TypeError:
    # fallback for older/newer signatures – just use defaults
    sq.gr.spatial_neighbors(adata, coord_type="generic")

# Neighborhood enrichment
sq.gr.nhood_enrichment(adata, cluster_key="leiden")

enr = adata.uns["leiden_nhood_enrichment"]["zscore"]
import pandas as pd
key = "leiden"  # your cluster key

# Pull outputs from squidpy
enrich = adata.uns[f"{key}_nhood_enrichment"]

# z-score matrix (numpy) -> DataFrame with cluster labels
z = enrich["zscore"]
# try to get labels from squidpy; otherwise derive from obs
clusters = enrich.get("clusters", None)
if clusters is None:
    # ensure categorical to keep stable ordering
    clusters = adata.obs[key].astype("category").cat.categories
# handle bytes -> str if needed
clusters = [c.decode() if isinstance(c, (bytes, bytearray)) else str(c) for c in clusters]

z_df = pd.DataFrame(z, index=clusters, columns=clusters)
z_df.to_csv(f"{RESULTS}/nhood_enrichment_leiden_zscores.csv")

# p-values and counts if available
if "pvalues" in enrich:
    p_df = pd.DataFrame(enrich["pvalues"], index=clusters, columns=clusters)
    p_df.to_csv(f"{RESULTS}/nhood_enrichment_leiden_pvalues.csv")

if "counts" in enrich:
    c_df = pd.DataFrame(enrich["counts"], index=clusters, columns=clusters)
    c_df.to_csv(f"{RESULTS}/nhood_enrichment_leiden_counts.csv")

print("Saved neighborhood enrichment CSVs to results/")
import matplotlib.pyplot as plt
fig = plt.figure(figsize=(6,5), dpi=150)
plt.imshow(z_df.values, aspect="auto")
plt.xticks(range(len(clusters)), clusters, rotation=90)
plt.yticks(range(len(clusters)), clusters)
plt.colorbar(label="Z-score")
plt.title("Neighborhood enrichment (leiden)")
plt.tight_layout()
plt.savefig(f"{RESULTS}/fig_nhood_enrichment_leiden.png", bbox_inches="tight", dpi=200)
plt.close(fig)
