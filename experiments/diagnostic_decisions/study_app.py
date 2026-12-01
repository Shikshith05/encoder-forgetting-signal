"""Blinded UI for randomized CLIP update decisions."""
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from experiments.diagnostic_decisions.policy import FAMILIES, POINTS, candidate_ids
from experiments.diagnostic_decisions.study_store import Study

FAMILY_NAMES = {"shared": "Reduce vision and text equally",
                "vision-damped": "Reduce vision more",
                "text-damped": "Reduce text more"}


def option_label(action):
    if action == "keep":
        return "Keep the current model"
    if action == "full":
        return "Release the full update"
    if action in ("vision-only", "text-only"):
        return "Only vision updated" if action == "vision-only" else "Only text updated"
    v, t = POINTS[action]
    return f"Keep {v:.0%} of vision change and {t:.0%} of text change"


def show_metrics(data, actions):
    frame = pd.DataFrame([
        {"Option": option_label(action), "Old accuracy loss (pp)": data[action]["old_loss"],
         "Previously correct old predictions broken (%)": data[action]["flips"],
         "New accuracy gain (pp)": data[action]["new_gain"]}
        for action in actions
    ])
    st.dataframe(frame, hide_index=True, width="stretch",
                 column_config={name: st.column_config.NumberColumn(format="%.2f")
                                for name in frame.columns if name != "Option"})


st.set_page_config(page_title="CLIP update decision study", layout="wide")
st.title("CLIP update decision study")
mode = os.environ.get("CLIP_STUDY_MODE", "dry-run")
directory = Path(os.environ.get("CLIP_STUDY_INPUT", ".run/study-bank"))
store_path = Path(os.environ.get("CLIP_STUDY_DB", ".run/study-dry-run.sqlite"))
consent = os.environ.get("CLIP_STUDY_CONSENT")
if not (directory / "cases.json").is_file():
    st.info("The study coordinator needs to prepare the case bank.")
    st.stop()
if mode == "confirmatory" and (not consent or not Path(consent).is_file() or
                                 store_path.name == "study-dry-run.sqlite"):
    st.error("Confirmatory setup requires approved participant information and a separate study database.")
    st.stop()

study = Study(directory / "cases.json", store_path, mode)
if mode == "dry-run":
    st.caption("Dry run. Decisions recorded here are excluded from the research analysis.")

if "person" not in st.session_state:
    st.write("Choose a CLIP update for each of 12 cases. Your decisions will be evaluated on unseen examples.")
    if mode == "confirmatory":
        st.markdown(Path(consent).read_text())
    with st.form("enroll"):
        accepted = st.checkbox("I consent to participate.") if mode == "confirmatory" else True
        started = st.form_submit_button("Start")
        if started and accepted:
            try:
                st.session_state.person = study.enroll()
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        elif started:
            st.error("Consent is required to start.")
    with st.form("resume"):
        code = st.text_input("Existing anonymous session code")
        if st.form_submit_button("Resume"):
            try:
                st.session_state.person = study.resume(code)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    st.stop()

person = st.session_state.person
tab = study.next_trial(person)
if tab is None:
    st.success("All 12 decisions have been recorded.")
    st.stop()
position, case, selected = tab
st.sidebar.write("Save your anonymous session code to resume later.")
st.sidebar.code(person.code)
st.progress(position / 12)
st.subheader(f"Decision {position + 1} of 12")
st.write("Get as much new-task accuracy as you can. The old task may lose up to 5 percentage points of "
         "accuracy, and at most 10% of previously correct old predictions may break.")
data = study.bank["cases"][case]
st.caption("Calibration results")
show_metrics(data, ("keep", "full"))

if person.arm == "diagnostic":
    pp, pf, fp, ff = (data[k]["old_loss"] for k in ("keep", "text-only", "vision-only", "full"))
    vision = .5 * (fp - pp + ff - pf)
    text = .5 * (pf - pp + ff - fp)
    st.subheader("Encoder diagnostic")
    left, right = st.columns(2)
    left.metric("Vision share of old accuracy loss", f"{vision:+.2f} pp")
    right.metric("Text share of old accuracy loss", f"{text:+.2f} pp")
    st.caption("These crossed endpoints isolate the changes to one encoder at a time.")
    show_metrics(data, ("vision-only", "text-only"))

if selected is None:
    offset = (person.playlist + position) % len(FAMILIES)
    options = FAMILIES[offset:] + FAMILIES[:offset]
    with st.form(f"family-{position}"):
        proposed = st.radio("Which family do you want to validate?", options, format_func=FAMILY_NAMES.get, index=None)
        if st.form_submit_button("Reveal four options", type="primary"):
            if proposed:
                try:
                    study.set_family(person, position, proposed)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
            else:
                st.error("Select a family.")
else:
    st.subheader(FAMILY_NAMES[selected])
    allowed = candidate_ids(selected)
    show_metrics(data, allowed[2:])
    with st.form(f"action-{position}"):
        action = st.radio("Which update will you release?", allowed, format_func=option_label, index=None)
        if st.form_submit_button("Record decision", type="primary"):
            if action:
                try:
                    study.submit(person, position, action)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
            else:
                st.error("Select an action.")
