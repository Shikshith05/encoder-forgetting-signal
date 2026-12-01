"""Analyse a closed, authorized confirmatory study using its private test key."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sqlite3

import numpy as np

from experiments.diagnostic_decisions.policy import candidate_ids, utility, violates
from experiments.diagnostic_decisions.study_store import Study, TARGET


def analysis(db, bank_path, key_path):
    reader = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True)
    try:
        metadata = dict(reader.execute("SELECT key,value FROM metadata"))
        if metadata.get("mode") != "confirmatory":
            raise ValueError("Dry-run responses are excluded from confirmatory analysis.")
    finally:
        reader.close()
    study = Study(bank_path, db, "confirmatory")
    answers = json.loads(Path(key_path).read_text())
    if answers["case_bank_sha256"] != study.digest:
        raise ValueError("The test key does not match the randomized calibration bank.")
    key = answers["test"]
    with study.connect() as conn:
        people = list(conn.execute("SELECT * FROM participants ORDER BY pairing, arm"))
        trials = {(row["code"], row["position"]): row
                  for row in conn.execute("SELECT * FROM trials WHERE action IS NOT NULL")}
    if len(people) != TARGET:
        raise ValueError("Close data collection after the locked enrollment target before running the primary analysis.")
    actual, bounds, arms = {}, {}, {"metrics": [], "diagnostic": []}
    for person in people:
        ids = study.bank["playlists"][person["playlist"]]
        token, arm, pair = person["code"], person["arm"], person["pairing"]
        participant_rows, lower, upper = [], [], []
        for i, code in enumerate(ids):
            record = trials.get((token, i))
            oracle = max(map(utility, key[code].values()))
            if record is None:
                lower.append(min(map(utility, key[code].values())))
                upper.append(oracle)
                continue
            choice = record["action"]
            if record["case_id"] != code or choice not in candidate_ids(record["family"]):
                raise ValueError("An action does not match the frozen case or selected family.")
            score = key[code][choice]
            value = utility(score)
            lower.append(value)
            upper.append(value)
            participant_rows.append({"utility": value, "new_gain": score["new_gain"],
                                     "violated": violates(score), "time": record["elapsed"],
                                     "regret": oracle - value, "case": code, "family": record["family"]})
        bounds[(pair, arm)] = (np.mean(lower), np.mean(upper))
        if len(participant_rows) == len(ids):
            actual[(pair, arm)] = np.mean([r["utility"] for r in participant_rows])
        arms[arm].append(participant_rows)

    pairs = list(range(TARGET // 2))
    contrast = np.array([actual[(p, "diagnostic")] - actual[(p, "metrics")]
                         for p in pairs if (p, "diagnostic") in actual and (p, "metrics") in actual])
    worst = float(np.mean([bounds[(p, "diagnostic")][0] - bounds[(p, "metrics")][1] for p in pairs]))
    best = float(np.mean([bounds[(p, "diagnostic")][1] - bounds[(p, "metrics")][0] for p in pairs]))
    inference = None
    if len(contrast) >= 2:
        rng = np.random.default_rng(73133)
        bootstrap = rng.choice(contrast, size=(20000, len(contrast))).mean(axis=1)
        flips = rng.choice((-1, 1), size=(100000, len(contrast)))
        permuted = (flips @ contrast) / len(contrast)
        observed = float(contrast.mean())
        ci = np.quantile(bootstrap, (.025, .975)).tolist()
        p_value = float((1 + np.count_nonzero(np.abs(permuted) >= abs(observed) - 1e-10)) / 100001)
        inference = {"contrast_pp": observed, "ci_95": ci, "randomization_p": p_value,
                     "qualified": ci[0] > 0 and p_value < .05}

    def measurements(flattened):
        return {"answered": len(flattened),
                "family_counts": dict(Counter(row["family"] for row in flattened)),
                **{name: float(np.mean([outcome[name] for outcome in flattened])) if flattened else None
                   for name in ("utility", "new_gain", "violated", "time", "regret")}}

    def summaries(rows):
        flattened = [trial for person in rows for trial in person]
        return {"enrolled": len(rows), "complete": sum(len(person) == 12 for person in rows),
                **measurements(flattened)}

    cases = {code: {arm: measurements([row for user in users for row in user if row["case"] == code])
                    for arm, users in arms.items()} for code in key}
    return {"complete_pairs": len(contrast), "inference": inference,
            "attrition_bounds_pp": [worst, best], "arms": {arm: summaries(rows) for arm, rows in arms.items()},
            "by_case": cases}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("scoring_key", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--collection-closed", action="store_true", required=True)
    args = parser.parse_args()
    result = analysis(args.database, args.bank, args.scoring_key)
    with args.report.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
