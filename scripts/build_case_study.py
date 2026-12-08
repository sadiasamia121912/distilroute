"""Fill the case-study page with the current numbers (roadmap 6.8).

    python scripts/build_case_study.py      # docs/case-study/template.html -> index.html

Every figure on the page comes from a file in results/ (or data/labels/ for the teacher), so
the write-up cannot drift from the experiments: re-run this after any experiment and the page
follows. Sections whose results do not exist yet (robustness, the second dataset) render as
"in progress" instead of guessing.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distilroute.data import DOCS, RESULTS, ROOT, load_labels, load_split, rel  # noqa: E402

PAGE = DOCS / "case-study"
STUDENTS = {  # run -> display name, parameter count
    "tfidf_lr_teacher": ("TF-IDF + LR", None),
    "tinybert_ft_teacher": ("TinyBERT", "14M"),
    "minilm_ft_teacher": ("MiniLM, fine-tuned, 3k labels", "22M"),
    "minilm_ft_oe_10k_teacher": ("MiniLM, fine-tuned, 10k labels", "22M"),
    "minilm_frozen_teacher": ("MiniLM, frozen", "22M"),
    "distilbert_ft_teacher": ("DistilBERT", "67M"),
}
SERVED = "minilm_ft_oe_10k_teacher"  # model-v3, 2026-10-17; minilm_ft_teacher (3,000 labels) before


def mean_by_n(curve: dict) -> list[list[float]]:
    by: dict[int, list[float]] = {}
    for r in curve["rows"]:
        by.setdefault(r["n"], []).append(r["accuracy"])
    return [[n, float(np.mean(v)), float((max(v) - min(v)) / 2)] for n, v in sorted(by.items())]


def teacher_accuracy(name: str) -> float:
    lab = load_labels(name)
    return float((lab.teacher == lab.gold).mean())


DOMAIN_RUNS = ["tfidf_lr_gold", "minilm_frozen_gold", "tfidf_lr_teacher", "minilm_frozen_teacher"]


def domain(name: str, results: Path, labels: Path, raw: Path, prompt: str) -> dict:
    """One dataset's row in the two-dataset comparison: teacher, and the same two students on
    human labels and on teacher labels (whichever runs exist yet)."""
    lab = [json.loads(x) for x in (labels / "test.jsonl").open(encoding="utf-8")]
    runs = {}
    for run in DOMAIN_RUNS:
        path = results / f"{run}.json"
        if path.exists():
            m = json.loads(path.read_text())
            runs[run] = {"acc": m["accuracy"], "n_train": m.get("n_train")}
    return {
        "name": name,
        "prompt": prompt,
        "intents": len(json.loads((raw / "categories.json").read_text(encoding="utf-8"))),
        "n_test": sum(1 for _ in csv.reader((raw / "test.csv").open(encoding="utf-8")))
        - 1,  # quoted newlines
        "teacher": float(np.mean([x["teacher"] == x["gold"] for x in lab])),
        "n_teacher": len(lab),
        "runs": runs,
        "complete": all(r in runs for r in DOMAIN_RUNS),
    }


def main() -> None:
    cost = json.loads((RESULTS / "cost.json").read_text())
    latency = json.loads((RESULTS / "latency.json").read_text())
    cascade = json.loads((RESULTS / "cascade.json").read_text())
    vm_per_s = cost["prices"]["vm"]["usd_per_hour"] / 3600
    llm_usd = cost["rows"]["teacher_single"]["usd_per_1m"]
    teacher = teacher_accuracy("test")

    students = []
    for run, (label, params) in STUDENTS.items():
        m = json.loads((RESULTS / f"{run}.json").read_text())
        students.append(
            {
                "run": run,
                "label": label,
                "params": params,
                "acc": m["accuracy"],
                "p50": latency[run]["p50_ms"],
                "usd": 1e6 * latency[run]["mean_ms"] / 1000 * vm_per_s,
            }
        )
    served = next(s for s in students if s["run"] == SERVED)

    systems = {tuple(s["tiers"]): s for s in cascade["systems"]}
    two = systems[(SERVED,)]
    three = systems[("tfidf_lr_teacher", SERVED)]
    cascade_curve = [
        {"budget": float(b), "llm": v["llm"], "acc": v["acc"], "usd": v["usd"]}
        for b, v in two["budgets"].items()
    ]
    best = max(cascade_curve, key=lambda r: r["acc"])
    # The TF-IDF first tier against the served chain alone, on identical halves.
    folds = zip(three["match_llm"]["folds"], two["match_llm"]["folds"], strict=True)
    first_tier_cheaper = [a["usd"] < b["usd"] for a, b in folds]

    curves = {p.stem: json.loads(p.read_text()) for p in (RESULTS / "curves").glob("*.json")}
    oos = json.loads((RESULTS / "oos.json").read_text())
    oos_by = {r["model"]: r for r in oos}
    others = [oos_by[r] for r in STUDENTS if r != SERVED and r in oos_by]
    weakest = min(others, key=lambda r: r["caught_entropy_at_10pct"])
    frozen_all = ROOT / "results" / "teacher10003" / "minilm_frozen_teacher.json"

    data = {
        "teacher": {
            "acc": teacher,
            "usd": llm_usd,
            "batched_usd": cost["rows"]["teacher_batched"]["usd_per_1m"],
        },
        "leak": {"sorted": teacher_accuracy("test.sorted_batches"), "shuffled": teacher},
        "n_test": len(load_split("test")),
        "n_train_labels": int(json.loads((RESULTS / f"{SERVED}.json").read_text())["n_train"]),
        "n_labels_bought": sum(1 for _ in (ROOT / "data" / "labels" / "train.jsonl").open()),
        "frozen_all_labels": (
            json.loads(frozen_all.read_text())["accuracy"] if frozen_all.exists() else None
        ),
        "students": students,
        "served": served,
        "gold_reference": json.loads((RESULTS / "minilm_ft_gold.json").read_text())["accuracy"],
        "cascade": {
            "curve": cascade_curve,
            "best": best,
            "two_tier_match": {k: two["match_llm"][k] for k in ("acc", "llm", "usd")},
            "three_tier_match": {
                k: three["match_llm"][k] for k in ("acc", "llm", "usd", "ms", "first")
            },
            "seeds": cascade["seeds"],
            "first_tier_cheaper": sum(first_tier_cheaper),
            "halves": len(first_tier_cheaper),
        },
        "data_curve": {
            "gold": mean_by_n(curves["minilm_gold"]),
            "teacher": mean_by_n(curves["minilm_teacher"]),
        },
        "active": {
            "random": mean_by_n(curves["active_random"]),
            "diverse": mean_by_n(curves["active_diverse"]),
            "uncertainty": mean_by_n(curves["active_uncertainty"]),
        },
        "oos": {
            "caught_min": min(r["caught_entropy_at_10pct"] for r in oos),
            "caught_max": max(r["caught_entropy_at_10pct"] for r in oos),
            "auroc_min": min(r["auroc_entropy"] for r in oos),
            "auroc_max": max(r["auroc_entropy"] for r in oos),
            "served_caught": oos_by[SERVED]["caught_entropy_at_10pct"],
            "served_auroc": oos_by[SERVED]["auroc_entropy"],
            "others_min": weakest["caught_entropy_at_10pct"],
            "others_min_label": STUDENTS[weakest["model"]][0],
            "others_max": max(r["caught_entropy_at_10pct"] for r in others),
        },
        "robustness": None,
        "spellfix": None,
        "second_domain": None,
        "domain_check": None,
    }

    rob = RESULTS / "robustness.json"
    if rob.exists():
        r = json.loads(rob.read_text())
        # The headline quotes the served int8 graph (clean text, serving code path), not fp32.
        for row in r["students"]:
            if row["model"] == SERVED:
                data["served"]["acc_int8"] = row["kinds"]["clean"]["acc"]
        if len(r["students"]) >= len(STUDENTS):  # a finished run, not a partial one
            data["robustness"] = r

    sf = RESULTS / "spellfix.json"
    if sf.exists():
        k = json.loads(sf.read_text())["models"][SERVED]["kinds"]
        data["spellfix"] = {
            "clean": k["clean"]["spell"]["acc"],
            "typo3": k["typo3"]["spell"]["acc"],
            "esc_typo3": k["typo3"]["spell"]["escalated"],
            "cascade_typo3": k["typo3"]["spell"].get("cascade_acc"),
            "teacher_typo3": k["typo3"]["spell"].get("teacher_acc"),
        }

    # The second dataset lives under its own subdirectories (DISTILROUTE_DATASET=clinc150).
    # Shown as soon as its teacher has labelled the test split; student cells stay empty
    # until those runs exist, so the section is true at every stage.
    clinc_labels = ROOT / "data" / "labels" / "clinc150" / "test.jsonl"
    if clinc_labels.exists():
        data["second_domain"] = [
            domain(
                "Banking77",
                RESULTS,
                ROOT / "data" / "labels",
                ROOT / "data" / "raw",
                "names + one-line descriptions",
            ),
            domain(
                "CLINC150",
                ROOT / "results" / "clinc150",
                clinc_labels.parent,
                ROOT / "data" / "raw" / "clinc150",
                "names only",
            ),
        ]

    check = ROOT / "results" / "clinc150" / "domain_check.json"  # scripts/domain_check.py
    if check.exists():
        data["domain_check"] = json.loads(check.read_text())

    template = (PAGE / "template.html").read_text(encoding="utf-8")
    page = template.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    (PAGE / "index.html").write_text(page, encoding="utf-8")
    print(f"-> {rel(PAGE)}/index.html")


if __name__ == "__main__":
    main()
