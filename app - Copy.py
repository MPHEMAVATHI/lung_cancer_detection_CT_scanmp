"""
Lung CT Decision Support — research prototype dashboard
Run:  streamlit run app.py
Needs the folder ./lung_cancer_project/ produced by the training notebooks.
"""
import base64
import io
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import timm
import torch
from PIL import Image
from torchvision import transforms

st.set_page_config(page_title="Lung CT Review", page_icon="🫁", layout="wide",
                   initial_sidebar_state="collapsed")

# ------------------------------------------------------------------ paths & config
BASE = Path(__file__).parent / "lung_cancer_project"
WEIGHTS, RESULTS, PLOTS = BASE / "weights", BASE / "results", BASE / "plots"
IMG_SIZE, SEG_SIZE = 224, 256
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

MODEL_LABELS = {"efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet-50",
                "convnext_tiny": "ConvNeXt-Tiny", "regnety_008": "RegNetY-008"}

CLASS_INFO = {
    "adenocarcinoma": ("Adenocarcinoma", "The most common non-small cell lung cancer; often found in the outer lung."),
    "large.cell.carcinoma": ("Large cell carcinoma", "A less common non-small cell type that tends to grow quickly."),
    "squamous.cell.carcinoma": ("Squamous cell carcinoma", "A non-small cell type that often arises near the central airways."),
    "normal": ("No malignant pattern", "The slice resembles the normal scans in the training data."),
}

T_STAGES = [(10, "T1a", "Tumour up to 1 cm"), (20, "T1b", "Tumour over 1 cm, up to 2 cm"),
            (30, "T1c", "Tumour over 2 cm, up to 3 cm"), (40, "T2a", "Tumour over 3 cm, up to 4 cm"),
            (50, "T2b", "Tumour over 4 cm, up to 5 cm"), (70, "T3", "Tumour over 5 cm, up to 7 cm"),
            (float("inf"), "T4", "Tumour over 7 cm")]

clf_tf = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
seg_tf = transforms.Compose([transforms.Resize((SEG_SIZE, SEG_SIZE)), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root { --ink:#1D2733; --muted:#5B6B7C; --line:#DCE3EA; --paper:#FFFFFF; --page:#F4F6F8;
        --view:#0E1216; --accent:#2457A6; --ok:#2F7D4F; --warn:#B45309; --alert:#B42318; }
html, body, [class*="css"], .stMarkdown, button, input { font-family:'IBM Plex Sans', system-ui, sans-serif; }
.stApp { background: var(--page); }
#MainMenu, footer, header [data-testid="stToolbar"] { visibility: hidden; }
.block-container { padding-top: 1.6rem; max-width: 1240px; }
.topbar { display:flex; justify-content:space-between; align-items:flex-end; border-bottom:1px solid var(--line);
          padding-bottom:.9rem; margin-bottom:1.2rem; }
.topbar h1 { font-size:1.55rem; font-weight:600; color:var(--ink); margin:0; letter-spacing:-.01em; }
.topbar p { color:var(--muted); margin:.2rem 0 0; font-size:.93rem; }
.modelchip { font-size:.82rem; color:var(--muted); text-align:right; line-height:1.4; }
.modelchip b { color:var(--ink); font-weight:500; }
.viewport { background:var(--view); border-radius:10px; padding:12px; }
.viewport img { width:100%; border-radius:4px; display:block; }
.viewport .cap { color:#9AA7B4; font-size:.78rem; margin-top:8px; }
.report { background:var(--paper); border:1px solid var(--line); border-radius:10px; padding:1.3rem 1.4rem; }
.report h3 { font-size:.95rem; font-weight:600; color:var(--muted); margin:0 0 .35rem; }
.impression { font-size:1.6rem; font-weight:600; color:var(--ink); line-height:1.25; margin:0 0 .3rem; }
.explain { color:var(--muted); font-size:.93rem; margin:0 0 1rem; }
.conf { display:inline-block; font-size:.85rem; font-weight:500; padding:3px 10px; border-radius:999px; }
.conf.high { background:#E7F3EC; color:var(--ok); } .conf.mid { background:#FDF1E3; color:var(--warn); }
.conf.low { background:#FDECEA; color:var(--alert); }
.bars { margin-top:1.1rem; }
.bar { display:grid; grid-template-columns: 11.5rem 1fr 3.4rem; gap:.7rem; align-items:center; margin:.45rem 0;
       font-size:.9rem; color:var(--ink); }
.bar .track { background:#EDF1F5; height:9px; border-radius:5px; overflow:hidden; }
.bar .fill { background:#9FB3C8; height:100%; }
.bar.top .fill { background:var(--accent); } .bar.top { font-weight:500; }
.bar .pct { text-align:right; color:var(--muted); font-variant-numeric: tabular-nums; }
.measures { display:grid; grid-template-columns: repeat(3, 1fr); gap:.8rem; margin:.4rem 0 .9rem; }
.measure { border:1px solid var(--line); border-radius:8px; padding:.7rem .85rem; }
.measure .v { font-size:1.35rem; font-weight:600; color:var(--ink); font-variant-numeric: tabular-nums; }
.measure .k { font-size:.8rem; color:var(--muted); }
.flag { border-left:4px solid var(--warn); background:#FFF8EE; padding:.75rem 1rem; border-radius:0 8px 8px 0;
        color:#6B3A06; font-size:.92rem; margin:.8rem 0; }
.flag.alert { border-left-color:var(--alert); background:#FEF3F2; color:#7A1A12; }
.note { color:var(--muted); font-size:.82rem; line-height:1.5; }
.empty { background:var(--paper); border:1px dashed #C4CFDA; border-radius:10px; padding:2rem 2.2rem; }
.empty h2 { font-size:1.2rem; font-weight:600; color:var(--ink); margin:0 0 1rem; }
.steps { display:grid; grid-template-columns: repeat(3, 1fr); gap:1.4rem; }
.step b { display:block; color:var(--ink); font-weight:500; margin-bottom:.2rem; }
.step span { color:var(--muted); font-size:.9rem; }
.step .n { color:var(--accent); font-weight:600; margin-right:.3rem; }
@media (max-width: 800px) { .steps, .measures { grid-template-columns: 1fr; } .bar { grid-template-columns: 8rem 1fr 3rem; } }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ loading
@st.cache_data
def load_classes():
    p = RESULTS / "classes.json"
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_resource
def load_classifier(name, n):
    m = timm.create_model(name, pretrained=False, num_classes=n)
    m.load_state_dict(torch.load(WEIGHTS / f"{name}.pth", map_location="cpu"))
    return m.to(DEVICE).eval()


@st.cache_resource
def load_unet():
    import segmentation_models_pytorch as smp
    ckpt = torch.load(WEIGHTS / "unet_seg.pth", map_location="cpu")
    m = smp.Unet(encoder_name=ckpt["encoder"], encoder_weights=None, in_channels=3, classes=1)
    m.load_state_dict(ckpt["state_dict"])
    return m.to(DEVICE).eval()


def pick_best_model(available):
    p = RESULTS / "model_comparison.csv"
    if p.exists():
        r = pd.read_csv(p)
        r = r[r["model"].isin(available)].sort_values("f1_macro", ascending=False)
        if len(r):
            return r.iloc[0]["model"], float(r.iloc[0]["f1_macro"])
    if "regnety_008" in available:
        return "regnety_008", None
    return (available[0], None) if available else (None, None)


# ------------------------------------------------------------------ inference helpers
@torch.no_grad()
def classify(model, img):
    return torch.softmax(model(clf_tf(img).unsqueeze(0).to(DEVICE)), 1)[0].cpu().numpy()


@torch.no_grad()
def segment(model, img, thr):
    prob = torch.sigmoid(model(seg_tf(img).unsqueeze(0).to(DEVICE)))[0, 0].cpu().numpy()
    prob = Image.fromarray((prob * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
    return (np.array(prob) / 255.0) > thr


def largest_lesion(mask):
    from skimage.measure import label, regionprops
    lab = label(mask)
    return None if lab.max() == 0 else max(regionprops(lab), key=lambda r: r.area)


def t_stage(mm):
    for limit, code, text in T_STAGES:
        if mm <= limit:
            return code, text


def overlay(img, mask, alpha=0.45):
    base = np.array(img.convert("RGB")).astype(np.float32)
    out = base.copy()
    out[mask] = (1 - alpha) * base[mask] + alpha * np.array([235, 60, 45], dtype=np.float32)
    return Image.fromarray(out.astype(np.uint8))


def img_to_b64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def viewport(img, caption):
    st.markdown(f'<div class="viewport"><img src="data:image/png;base64,{img_to_b64(img)}"/>'
                f'<div class="cap">{caption}</div></div>', unsafe_allow_html=True)


def confidence_badge(p):
    if p >= 0.80:
        return '<span class="conf high">High confidence</span>'
    if p >= 0.60:
        return '<span class="conf mid">Moderate confidence</span>'
    return '<span class="conf low">Low confidence — inconclusive</span>'


# ------------------------------------------------------------------ input quality checks
def find_train_dir():
    base = Path.home() / ".cache/kagglehub/datasets/mohamedhanyyy/chest-ctscan-images/versions"
    hits = sorted(base.glob("*/Data/train")) if base.exists() else []
    return hits[-1] if hits else None


@torch.no_grad()
def embed(model, imgs):
    x = torch.stack([clf_tf(i) for i in imgs]).to(DEVICE)
    feats = model.forward_head(model.forward_features(x), pre_logits=True)
    return feats.float().cpu().numpy()


def _image_paths(folder):
    return [p for p in Path(folder).rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]


@st.cache_resource(show_spinner="Preparing the image check (one time, about a minute)...")
def ood_reference(name, n_classes):
    """Feature statistics of the training images, used to spot uploads unlike the training data."""
    cache = RESULTS / f"ood_stats_{name}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["mu"], d["sd"], float(d["thr"])
    train_dir = find_train_dir()
    if train_dir is None:
        return None
    model = load_classifier(name, n_classes)

    def feats_of(paths):
        out = []
        for i in range(0, len(paths), 32):
            out.append(embed(model, [Image.open(p).convert("RGB") for p in paths[i:i + 32]]))
        return np.concatenate(out)

    train_f = feats_of(_image_paths(train_dir))
    mu, sd = train_f.mean(0), train_f.std(0) + 1e-6
    dist = lambda f: np.sqrt((((f - mu) / sd) ** 2).mean(1))
    ref = [dist(train_f)]
    valid_dir = train_dir.parent / "valid"
    if valid_dir.exists():
        ref.append(dist(feats_of(_image_paths(valid_dir))))
    thr = float(np.percentile(np.concatenate(ref), 99) * 1.1)
    np.savez(cache, mu=mu, sd=sd, thr=thr)
    return mu, sd, thr


def ood_score(model, img, ref):
    mu, sd, thr = ref
    f = embed(model, [img])[0]
    return float(np.sqrt((((f - mu) / sd) ** 2).mean())), thr


def has_colour_markings(img):
    a = np.asarray(img.convert("RGB").resize((256, 256))).astype(np.int16)
    spread = a.max(2) - a.min(2)
    return (spread > 40).mean() > 0.005


def grow_region(img, x, y, tol):
    """Semi-automatic segmentation: grow a region from the clicked seed point."""
    from scipy import ndimage as ndi
    from skimage.filters import gaussian
    from skimage.morphology import disk
    from skimage.segmentation import flood
    g = gaussian(np.asarray(img.convert("L")).astype(np.float32) / 255.0, sigma=1.5)
    h, w = g.shape
    x, y = int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))
    region = flood(g, (y, x), tolerance=tol)
    region = ndi.binary_opening(region, structure=disk(2))   # cut thin bridges to vessels / chest wall
    labels, _ = ndi.label(region)
    if labels[y, x] == 0:
        return None, "The clicked point is too small or thin to outline. Click nearer the centre of the tumour."
    region = ndi.binary_fill_holes(labels == labels[y, x])
    if region.mean() > 0.15:
        return None, ("The outline spread beyond the tumour (it covers more than 15% of the image). "
                      "Lower the region tolerance in Measurement settings, or click nearer the centre.")
    return region, None


def mark_point(img, x, y):
    from PIL import ImageDraw
    out = img.copy()
    d = ImageDraw.Draw(out)
    r = max(4, img.size[0] // 120)
    d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 214, 0), width=max(2, r // 2))
    return out


# ------------------------------------------------------------------ state
classes = load_classes()
available = [m for m in MODEL_LABELS if (WEIGHTS / f"{m}.pth").exists()]
has_unet = (WEIGHTS / "unet_seg.pth").exists()
model_name, best_f1 = pick_best_model(available)

f1_text = f"macro F1 {best_f1:.3f} on the test set" if best_f1 is not None else "selected automatically"
st.markdown(f"""
<div class="topbar">
  <div><h1>Lung CT review</h1>
  <p>Subtype prediction and size-based T-stage estimate from a single CT slice</p></div>
  <div class="modelchip">Classifier: <b>{MODEL_LABELS.get(model_name, '—')}</b><br>{f1_text}</div>
</div>""", unsafe_allow_html=True)

if not classes or not model_name:
    st.error("No trained models were found. Run the classification notebook first; it creates "
             "lung_cancer_project/weights/*.pth and results/classes.json next to this app.")
    st.stop()

tab_scan, tab_perf, tab_about = st.tabs(["Analyse a scan", "Model performance", "About and limitations"])

# ------------------------------------------------------------------ Analyse tab
with tab_scan:
    upload = st.file_uploader("Upload an axial chest CT slice without annotations (PNG or JPG)", type=["png", "jpg", "jpeg"],
                              label_visibility="collapsed")

    with st.expander("Measurement settings"):
        c1, c2, c3 = st.columns(3)
        pixel_spacing = c1.number_input(
            "Pixel spacing (mm per pixel)", 0.1, 2.0, 0.70, 0.05,
            help="PNG and JPG slices carry no scanner metadata, so physical size is estimated from this "
                 "value. 0.6–0.8 mm is typical for a 512×512 chest CT.")
        seg_threshold = c2.slider("Tumour detection sensitivity", 0.1, 0.9, 0.5, 0.05,
                                  help="Automatic mode. Lower values mark more pixels as tumour; higher values are stricter.")
        region_tol = c3.slider("Region tolerance (click mode)", 0.03, 0.25, 0.10, 0.01,
                               help="How different a neighbouring pixel can be and still join the outlined "
                                    "region. Lower it if the outline spills outside the tumour.")

    if upload is None:
        st.markdown("""
<div class="empty">
  <h2>Upload a CT slice to begin</h2>
  <div class="steps">
    <div class="step"><b><span class="n">1</span>Upload</b><span>Drag an axial chest CT slice (PNG or JPG, without arrows or text) into the box above.</span></div>
    <div class="step"><b><span class="n">2</span>Review the impression</b><span>See the likely subtype, how confident the model is, and the tumour size.</span></div>
    <div class="step"><b><span class="n">3</span>Check the flags</b><span>Conflicting or uncertain results are highlighted for manual review.</span></div>
  </div>
</div>""", unsafe_allow_html=True)
        st.stop()

    img = Image.open(upload).convert("RGB")
    clf_model = load_classifier(model_name, len(classes))
    probs = classify(clf_model, img)

    ref = ood_reference(model_name, len(classes))
    unfamiliar = False
    if ref is not None:
        score, thr = ood_score(clf_model, img, ref)
        unfamiliar = score > thr
    coloured = has_colour_markings(img)

    order = np.argsort(probs)[::-1]
    pred = classes[order[0]]
    conf = float(probs[order[0]])
    title, explanation = CLASS_INFO.get(pred, (pred, ""))

    # ---- automatic segmentation (U-Net) and the safety rule for showing it
    auto_lesion, auto_mask = None, None
    if has_unet:
        auto_mask = segment(load_unet(), img, seg_threshold)
        auto_lesion = largest_lesion(auto_mask)
    withheld_reasons = []
    if pred == "normal":
        withheld_reasons.append("the classifier predicts a normal slice")
    if conf < 0.60:
        withheld_reasons.append("the classifier is not confident")
    if unfamiliar:
        withheld_reasons.append("the image is unlike the training data")
    auto_trusted = auto_lesion is not None and not withheld_reasons

    left, right = st.columns([5, 6], gap="large")

    with left:
        method = st.radio("Tumour measurement", ["Automatic", "Click on the tumour"], horizontal=True,
                          help="Automatic uses the U-Net model. Click on the tumour outlines the region you "
                               "point to, which works even when the automatic result is withheld.")
        click_key = f"click_{upload.name}_{upload.size}"
        manual_mask, manual_msg = None, None

        if method == "Automatic":
            show_overlay = auto_trusted and st.toggle("Show detected tumour region", value=True)
            viewport(overlay(img, auto_mask) if show_overlay else img,
                     f"{upload.name} · {img.size[0]} × {img.size[1]} px"
                     + (" · tumour region in red" if show_overlay else ""))
        else:
            from streamlit_image_coordinates import streamlit_image_coordinates
            click = st.session_state.get(click_key)
            shown = img
            if click:
                sx = img.size[0] / click.get("width", img.size[0])
                sy = img.size[1] / click.get("height", img.size[1])
                cx, cy = int(click["x"] * sx), int(click["y"] * sy)
                manual_mask, manual_msg = grow_region(img, cx, cy, region_tol)
                shown = overlay(img, manual_mask) if manual_mask is not None else img
                shown = mark_point(shown, cx, cy)
            st.caption("Click the centre of the tumour. Click again to choose a different spot.")
            streamlit_image_coordinates(shown, key=click_key, use_column_width=True)
            if manual_msg:
                st.markdown(f'<div class="flag">{manual_msg}</div>', unsafe_allow_html=True)

    with right:
        bars = "".join(
            f'<div class="bar {"top" if i == 0 else ""}"><span>{CLASS_INFO.get(classes[k], (classes[k],))[0]}</span>'
            f'<div class="track"><div class="fill" style="width:{probs[k] * 100:.1f}%"></div></div>'
            f'<span class="pct">{probs[k]:.0%}</span></div>'
            for i, k in enumerate(order))
        badge = ('<span class="conf low">Unreliable — image is unlike the training data</span>'
                 if unfamiliar else confidence_badge(conf))
        st.markdown(f"""
<div class="report">
  <h3>Impression</h3>
  <div class="impression">{title}</div>
  <p class="explain">{explanation}</p>
  {badge}
  <div class="bars">{bars}</div>
</div>""", unsafe_allow_html=True)

        flags = []
        if unfamiliar:
            flags.append(("alert", "This image looks different from the CT slices the model was trained on "
                                   "(for example a different scanner, a screenshot, annotations, or not a chest CT). "
                                   "The prediction above should not be trusted. Upload an unannotated axial chest CT slice."))
        if coloured:
            flags.append(("warn", "Coloured markings were found on the image, such as arrows, text or measurement "
                                  "overlays. The model was trained on plain greyscale slices, so these can change "
                                  "its prediction. Use the original image without annotations if possible."))
        if conf < 0.60 and not unfamiliar:
            flags.append(("alert", "The model is uncertain about this slice. Treat the subtype as inconclusive."))

        st.markdown('<div style="height:.9rem"></div>', unsafe_allow_html=True)

        # ---- decide which measurement (if any) to show
        region, source = None, None
        if method == "Click on the tumour":
            if manual_mask is not None:
                region, source = largest_lesion(manual_mask), "Outlined from your click (region growing)"
        elif auto_trusted:
            region, source = auto_lesion, "Automatic (U-Net)"

        if region is not None:
            diameter = region.feret_diameter_max * pixel_spacing
            area = region.area * pixel_spacing ** 2
            code, desc = t_stage(diameter)
            st.markdown(f"""
<div class="report">
  <h3>Findings</h3>
  <p class="note" style="margin:-.1rem 0 .6rem">Measurement method: {source}</p>
  <div class="measures">
    <div class="measure"><div class="v">{diameter:.1f} mm</div><div class="k">Longest diameter</div></div>
    <div class="measure"><div class="v">{area:.0f} mm²</div><div class="k">Area on this slice</div></div>
    <div class="measure"><div class="v">{code}</div><div class="k">{desc}</div></div>
  </div>
  <p class="note">The T category is estimated from tumour size only, using AJCC 8th edition cut-offs. It does not
  assess invasion, lymph nodes or metastasis, so it is not a full TNM stage.</p>
</div>""", unsafe_allow_html=True)
            stage_line = f"{code} ({desc})"
            size_line = f"{diameter:.1f} mm longest diameter, {area:.0f} mm² area ({source})"
        else:
            if method == "Click on the tumour":
                body = "Click the centre of the tumour on the image to outline and measure it."
                stage_line, size_line = "Not measured", "Not measured"
            elif not has_unet:
                body = ("Automatic measurement is unavailable because the segmentation model "
                        "(weights/unet_seg.pth) has not been added. Use Click on the tumour instead.")
                stage_line, size_line = "Not available", "Not available"
            elif auto_lesion is None:
                body = ("No tumour region was detected automatically. If you can see a tumour, choose "
                        "Click on the tumour to measure it.")
                if pred != "normal":
                    flags.append(("warn", "The classifier suggests a malignant subtype, but no tumour region was "
                                          "detected automatically. Review this slice manually."))
                stage_line, size_line = "No region detected", "—"
            else:
                body = ("Automatic measurement withheld because " + " and ".join(withheld_reasons) +
                        ". Showing a size here could be misleading. If you can see a tumour, choose "
                        "Click on the tumour to measure it.")
                if pred == "normal":
                    flags.append(("warn", "The segmentation model found a possible tumour region, but the "
                                          "classifier predicts a normal slice. These results disagree; review "
                                          "this slice manually."))
                stage_line, size_line = "Withheld", "Withheld"
            st.markdown(f'<div class="report"><h3>Findings</h3><p class="explain" style="margin:0">{body}</p></div>',
                        unsafe_allow_html=True)

        for kind, text in flags:
            st.markdown(f'<div class="flag {"alert" if kind == "alert" else ""}">{text}</div>',
                        unsafe_allow_html=True)

        report = "\n".join([
            "LUNG CT REVIEW — RESEARCH PROTOTYPE (not for clinical diagnosis)",
            f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
            f"File: {upload.name}",
            f"Classifier: {MODEL_LABELS[model_name]}",
            "",
            f"Impression: {title} ({conf:.0%} confidence)"
            + (" — UNRELIABLE: image is unlike the training data" if unfamiliar else ""),
            "Class probabilities: " + ", ".join(
                f"{CLASS_INFO.get(classes[k], (classes[k],))[0]} {probs[k]:.0%}" for k in order),
            f"Tumour size: {size_line}",
            f"Size-based T category: {stage_line}",
            f"Assumed pixel spacing: {pixel_spacing:.2f} mm",
            "",
            "Review flags: " + ("; ".join(t for _, t in flags) if flags else "none"),
            "All outputs require review by a qualified radiologist.",
        ])
        st.download_button("Download summary", report, file_name=f"{Path(upload.name).stem}_summary.txt",
                           mime="text/plain")

    st.markdown('<p class="note" style="margin-top:1.2rem">Research prototype. Not validated for clinical '
                'diagnosis. All outputs require review by a qualified radiologist.</p>', unsafe_allow_html=True)

# ------------------------------------------------------------------ Performance tab
with tab_perf:
    res_path = RESULTS / "model_comparison.csv"
    if res_path.exists():
        res = pd.read_csv(res_path).sort_values("f1_macro", ascending=False)
        show = pd.DataFrame({
            "Model": res["model"].map(lambda m: MODEL_LABELS.get(m, m)),
            "Parameters (M)": res["params_M"].round(1),
            "Accuracy": (res["accuracy"] * 100).round(1).astype(str) + "%",
            "Precision": res["precision_macro"].round(3),
            "Recall": res["recall_macro"].round(3),
            "Macro F1": res["f1_macro"].round(3),
        })
        st.markdown(f"#### Classification on the 315-image test set")
        st.caption(f"The dashboard uses {MODEL_LABELS[model_name]}, the model with the highest macro F1.")
        st.dataframe(show, hide_index=True, width="stretch")
    else:
        st.info("results/model_comparison.csv has not been created yet.")

    seg_path = RESULTS / "segmentation_metrics.csv"
    if seg_path.exists():
        st.markdown("#### Tumour segmentation")
        st.dataframe(pd.read_csv(seg_path).round(3), hide_index=True, width="stretch")

    cms = [m for m in MODEL_LABELS if (PLOTS / f"{m}_confusion.png").exists()]
    if cms:
        st.markdown("#### Where each model makes mistakes")
        st.caption("Rows are the true class, columns the predicted class. Off-diagonal cells are errors.")
        for i in range(0, len(cms), 2):
            cols = st.columns(2)
            for col, m in zip(cols, cms[i:i + 2]):
                col.image(str(PLOTS / f"{m}_confusion.png"), caption=MODEL_LABELS[m], width="stretch")

# ------------------------------------------------------------------ About tab
with tab_about:
    st.markdown("""
#### What this tool does
It combines two models. A classifier looks at the whole slice and estimates the lung cancer subtype
(adenocarcinoma, large cell carcinoma, squamous cell carcinoma, or normal). A U-Net segmentation model outlines
the tumour, and its longest diameter is converted to a size-based T category.

#### How the classifier was chosen
Four ImageNet-pretrained networks were fine-tuned under an identical pipeline: EfficientNet-B0 and ResNet-50 as
established baselines, and ConvNeXt-Tiny and RegNetY-008 as less-explored architectures for this task. The model
with the highest macro F1 on the held-out test set is used here.

#### Limitations
- Works on single 2D slices, not full 3D scans.
- Physical size depends on an assumed pixel spacing because PNG and JPG files carry no scanner metadata.
- The classifier and the segmentation model were trained on different public datasets.
- The T category uses size only; full TNM staging needs lymph node and metastasis information.
- Not validated for clinical use.

#### Tumour measurement
Automatic mode uses the U-Net, but its result is shown only when the classifier predicts a cancer subtype with at
least moderate confidence and the image passes the input check; otherwise the measurement is withheld. In
click mode, the user points to the tumour and a region-growing algorithm outlines it from that seed point
(Gaussian smoothing, intensity flood fill, morphological opening and hole filling).

#### Input check
Each upload is compared with the training images in the classifier's feature space. If it is further from them
than 99% of the training and validation images (with a 10% margin), the result is marked unreliable. Coloured
overlays such as arrows or measurement text are also detected and flagged.
""")