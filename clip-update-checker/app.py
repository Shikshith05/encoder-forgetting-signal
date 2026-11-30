"""Local Streamlit report for the CLIP update pilot."""
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from decision import compare, meets_limits, select

ROOT = Path(__file__).resolve().parent
LABELS = {"0/0": "Current model", "1/1": "Full update", "text-frozen": "Trained with text frozen"}


def name(candidate_id):
    return LABELS.get(candidate_id, candidate_id)


def table(rows):
    return pd.DataFrame([{
        "Candidate": name(row["id"]),
        "Old accuracy (%)": row["old_accuracy"],
        "Old drop (pp)": row["old_drop"],
        "New accuracy (%)": row["new_accuracy"],
        "New gain (pp)": row["new_gain"],
        "Broken predictions": len(row["flips"]),
        "Broken among previously correct (%)": row["flip_rate"],
    } for row in rows])


st.set_page_config(page_title="CLIP Update Checker", layout="wide")
st.title("CLIP Update Checker")
results_root = Path(os.environ.get("CLIP_RESULTS_DIR", ROOT / "runs"))
files = sorted(results_root.glob("*/predictions.json"))
if not files:
    st.info("Run the benchmark to generate comparisons on real images. See README.md for the commands.")
    st.stop()

file = st.selectbox("Benchmark run", files, format_func=lambda path: path.parent.name)
result = json.loads(file.read_text())
candidates = {candidate["id"]: candidate for candidate in result["candidates"]}
old, new = result["datasets"]["test"]
st.subheader(f"{old['domain']} → {new['domain']}")
st.caption(result["provenance"])
st.write("Set the limits for releasing an update. The checker chooses on validation images and verifies the choice on held-out images.")

columns = st.columns(3)
limits = (
    columns[0].number_input("Maximum old accuracy drop (pp)", 0.0, 100.0, 1.0, 0.5),
    columns[1].number_input("Minimum new accuracy gain (pp)", 0.1, 100.0, 5.0, 0.5),
    columns[2].number_input("Maximum broken predictions (%)", 0.0, 100.0, 5.0, 0.5),
)
validation = [compare(result, candidate, "validation") for candidate in candidates.values()]
chosen = select(validation, candidates, limits)
shared_ids = {key for key, candidate in candidates.items() if candidate["kind"] == "shared"}
baseline = select(validation, shared_ids, limits)

if chosen is None:
    st.warning("Keep the current model. No candidate met all three limits on validation images.")
else:
    held_out = compare(result, candidates[chosen["id"]], "test")
    if meets_limits(held_out, *limits):
        st.success(f"Use {name(chosen['id'])}. It met your limits on the held-out images.")
        if st.button("Export this checkpoint"):
            from benchmark import export_checkpoint
            destination = file.parent / ("release-" + chosen["id"].replace("/", "-") + ".pt")
            try:
                with st.spinner("Writing checkpoint"):
                    export_checkpoint(result, candidates[chosen["id"]], destination)
                st.success(f"Saved to {destination}")
            except (OSError, ValueError, RuntimeError) as exc:
                st.error(f"Could not export the checkpoint. {exc}")
    else:
        st.warning(f"Keep the current model. The validation choice ({name(chosen['id'])}) failed a limit on the held-out images.")
    metrics = st.columns(3)
    metrics[0].metric("New-task gain", f"{held_out['new_gain']:+.2f} pp")
    metrics[1].metric("Old-task accuracy change", f"{-held_out['old_drop']:+.2f} pp")
    metrics[2].metric("Old predictions broken", f"{len(held_out['flips'])} / {held_out['old_correct_before']}")
    ids = list(dict.fromkeys([chosen["id"], baseline["id"] if baseline else "0/0", "text-frozen"]))
    st.dataframe(table([compare(result, candidates[key], "test") for key in ids]),
                 hide_index=True, width="stretch")

with st.expander("Compare candidates on validation data", expanded=chosen is None):
    st.caption("Two-number labels show the fraction of updated weights in the image and text encoders.")
    st.dataframe(table(validation), hide_index=True, width="stretch")
    st.download_button("Download validation results", table(validation).to_csv(index=False),
                       file_name="validation-results.csv", mime="text/csv")

st.subheader("Old predictions the update broke")
inspect_options = [key for key in candidates if key != "0/0"]
inspect_default = chosen["id"] if chosen else "1/1"
candidate_id = st.selectbox("Inspect candidate", inspect_options,
                            index=inspect_options.index(inspect_default), format_func=name)
audit_split = st.radio("Image partition", ["test", "validation"], horizontal=True)
candidate = candidates[candidate_id]
audit = compare(result, candidate, audit_split)
audit_domain = result["datasets"][audit_split][0]
st.caption(
    f"{len(audit['flips'])} of {audit['old_correct_before']} previously correct predictions broke. "
    f"Old-task accuracy changed by {-audit['old_drop']:+.2f} pp. "
    f"New-task accuracy changed by {audit['new_gain']:+.2f} pp."
)
classes = audit_domain["classes"]
predictions = candidate["predictions"][audit_split]["0"]
classes_with_flips = sorted({classes[audit_domain["labels"][i]] for i in audit["flips"]})
selected_class = st.selectbox("True class", ["All classes", *classes_with_flips])
indices = [i for i in audit["flips"]
           if selected_class == "All classes" or classes[audit_domain["labels"][i]] == selected_class]
if indices:
    st.caption(f"Showing up to 12 of {len(indices)} broken predictions.")
    gallery = st.columns(3)
    for j, i in enumerate(indices[:12]):
        with gallery[j % 3]:
            path = Path(audit_domain["paths"][i])
            if path.is_file():
                st.image(str(path), width=180)
            st.write(f"**Correct:** {classes[audit_domain['labels'][i]]}")
            st.write(f"**Updated:** {classes[predictions[i]]}")
else:
    st.info("No broken predictions in the selected partition.")
