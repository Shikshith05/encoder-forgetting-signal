"""Local Streamlit project for training and auditing CLIP updates."""
from io import BytesIO
import json
import os
from pathlib import Path

import pandas as pd
from PIL import Image
from safetensors import SafetensorError
import streamlit as st
import torch

from clip_retention.backbone import Backbone
from clip_retention.bundle import decode, encode
from clip_retention.core import Settings
from clip_retention.project import classify, compare, extend

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "results" / "boundary-adaptation" / "demo.json"
METHODS = {"protected": "Protected update", "no-update": "Keep current model",
           "unrestricted": "Unrestricted update", "text-frozen": "Text frozen",
           "joint-distillation": "Joint distillation"}
ERRORS = (OSError, ValueError, ArithmeticError, RuntimeError, KeyError, TypeError, SafetensorError)

st.set_page_config(page_title="CLIP Retention Lab", page_icon="◈", layout="wide")
st.markdown("""
<style>
  .block-container {max-width: 1170px; padding-top: 3.1rem;}
  div[data-testid="stMetric"] {border: 1px solid rgba(124,135,155,.25); border-radius: .65rem; padding: .85rem 1rem;}
  div[data-testid="stMetricValue"] {font-family: "IBM Plex Mono", monospace; font-size: 1.9rem;}
  [data-testid="stSidebar"] {border-right: 1px solid rgba(124,135,155,.18);}
  .stTabs [role="tab"] {font-weight: 600;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def model(weights):
    torch.set_num_threads(4)
    return Backbone(weights)


def report(methods):
    if not set(METHODS) <= methods.keys():
        raise ValueError("This report needs the five comparison methods.")
    reference = methods["no-update"]
    chosen = methods["protected"]
    protected = chosen["source_audit"]
    summary = st.columns(3)
    summary[0].metric("New-task accuracy", f"{chosen['target_accuracy']:.1f}%",
                      f"{chosen['target_accuracy'] - reference['target_accuracy']:+.1f} pp vs current")
    old_delta = -protected["old_loss_pp"] or 0.0
    summary[1].metric("Old-task accuracy", f"{protected['accuracies']['ff']:.1f}%",
                      f"{old_delta:+.1f} pp vs current")
    summary[2].metric("Old predictions changed",
                      f"{protected['changed_predictions']['ff']} of {protected['samples']}")
    if protected["changed_predictions"]["ff"] == 0:
        st.success("The protected update preserved every old prediction in this test set.")
    table = []
    for key, name in METHODS.items():
        method = methods[key]
        old = method["source_audit"]
        table.append({"Method": name, "Old accuracy (%)": old["accuracies"]["ff"],
                      "New accuracy (%)": method["target_accuracy"],
                      "Vision contribution (pp)": old["vision_pp"], "Text contribution (pp)": old["text_pp"],
                      "Old predictions broken": old["newly_wrong"]["ff"]})
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch",
                 column_config={column: st.column_config.NumberColumn(format="%.2f")
                                for column in table[0] if column.endswith(("(%)", "(pp)"))})
    left, right = st.columns((1.1, 1))
    with left:
        st.subheader("Encoder swaps")
        selected = st.selectbox("Method to inspect", list(METHODS), format_func=METHODS.get, key="inspect-" + page)
        audit = methods[selected]["source_audit"]
        labels = {"pp": "Both old", "pf": "Old vision · updated text",
                  "fp": "Updated vision · old text", "ff": "Both updated"}
        st.bar_chart(pd.DataFrame([
            {"Hybrid": labels[k], "Old-task accuracy (%)": value}
            for k, value in audit["accuracies"].items()
        ]).set_index("Hybrid"), height=245, color="#526EE8")
        st.caption(f"Vision minus text contribution {audit['signed_pp']:+.2f} percentage points.")
        if "confidence" in audit:
            c = audit["confidence"]["ff"]
            st.caption(f"Updated expected calibration error {c['ece_pp']:.2f} pp. Confident and wrong {c['confident_wrong_pp']:.2f}%.")
    with right:
        st.subheader("Room to adapt")
        preview = chosen["preview"]
        st.write(f"{preview['free_dimensions']} of {preview['protected_rank'] + preview['free_dimensions']} embedding directions remain available.")
        for modality in ("vision", "text"):
            retained = preview.get(f"{modality}_gradient_retained")
            if retained is not None:
                st.progress(min(1.0, retained), text=f"{modality.title()} starting gradient retained · {retained:.0%}")
        st.caption("Measured before the first update. This shows available gradient, without predicting held-out gains.")
    st.download_button("Download audit JSON", json.dumps(methods, indent=2), "clip-audit.json",
                       "application/json", key="download-" + page)


page = st.sidebar.radio("Workspace", ("Benchmark demo", "Train an update", "Add another task", "Predict"))
weights = st.sidebar.text_input("OpenAI ViT-B/32 weights file", value=os.environ.get("CLIP_WEIGHTS_PATH", ""),
                                placeholder="/path/to/open_clip_model.safetensors")
st.sidebar.caption("Use the pinned OpenCLIP-format weights to train or predict. The benchmark demo opens without them.")
st.title("CLIP Retention Lab")

if page == "Benchmark demo":
    st.write("Compare how five updates retain an old task while learning a new one.")
    if DEMO.exists():
        cases = json.loads(DEMO.read_text())["cases"]
        chosen = st.selectbox("Benchmark run", range(len(cases)),
                              format_func=lambda i: f"{cases[i]['O']} → {cases[i]['N']} / Seed {cases[i]['seed']}")
        sample = cases[chosen]
        st.subheader(f"{sample['O']} → {sample['N']}")
        st.caption(f"Real benchmark images from each official test partition. Seed {sample['seed']}.")
        report(sample["methods"])
    else:
        st.info("The benchmark demo appears when its held-out report is available.")
elif page == "Train an update":
    st.write("Each data folder needs separate train and test directories, with a subfolder for each class.")
    with st.form("train"):
        old = st.text_input("Old task folder")
        new = st.text_input("New task folder")
        epochs = st.number_input("Training epochs per method", 1, 50, 12)
        submitted = st.form_submit_button("Train and compare", type="primary")
    if submitted:
        if not all((weights.strip(), old.strip(), new.strip())):
            st.error("Enter a weights file and both task folders.")
        else:
            st.session_state.pop("trained", None)
            try:
                with st.spinner("Extracting image features and fitting all updates…"):
                    st.session_state.trained = compare(old, new, model(weights), settings=Settings(epochs=epochs))
            except ERRORS as exc:
                st.error(str(exc))
    if "trained" in st.session_state:
        metrics, bundles = st.session_state.trained
        report(metrics)
        st.download_button("Export protected adapter", encode(bundles["protected"]),
                           "protected.safetensors", "application/octet-stream", type="primary")
elif page == "Add another task":
    st.write("Extend a saved adapter using only the new task’s images. The saved vocabularies define which decisions to preserve.")
    with st.form("extend"):
        upload = st.file_uploader("Saved adapter bundle", type=["safetensors"])
        folder = st.text_input("New task folder")
        title = st.text_input("New task name")
        submitted = st.form_submit_button("Train protected update", type="primary")
    if submitted:
        if not (upload and folder.strip() and title.strip() and weights.strip()):
            st.error("Provide the adapter, weights, and new task details.")
        else:
            st.session_state.pop("extended", None)
            try:
                with st.spinner("Fitting the new vocabulary…"):
                    st.session_state.extended = extend(decode(upload.getvalue()), title, folder, model(weights))
            except ERRORS as exc:
                st.error(str(exc))
    if "extended" in st.session_state:
        result, saved = st.session_state.extended
        if not result["preview"]["free_dimensions"]:
            st.info("The registered vocabularies occupy the entire embedding space. The model maps stayed fixed.")
        st.metric("New-task accuracy", f"{result['new_after']:.1f}%",
                  f"{result['new_after'] - result['new_before']:+.1f} pp")
        st.dataframe(pd.DataFrame([{"Preserved task": task, "Maximum centered-score coefficient change": value}
                                  for task, value in result["max_centered_coefficient_change"].items()]),
                     hide_index=True, width="stretch")
        st.download_button("Export extended adapter", encode(saved), "extended.safetensors", "application/octet-stream")
else:
    checkpoint = st.file_uploader("Adapter bundle", type=["safetensors"])
    image = st.file_uploader("Image to classify", type=["jpg", "jpeg", "png", "webp"])
    if checkpoint:
        try:
            bundle = decode(checkpoint.getvalue())
            task = st.selectbox("Task vocabulary", [v.name for v in bundle.vocabularies])
            if st.button("Classify image", type="primary"):
                if not (image and weights.strip()):
                    st.error("Provide the image and weights file.")
                else:
                    with Image.open(BytesIO(image.getvalue())) as img:
                        st.image(img, width=280)
                        st.dataframe(pd.DataFrame(classify(bundle, task, img, model(weights))),
                                     hide_index=True, width="stretch")
        except ERRORS as exc:
            st.error(str(exc))
