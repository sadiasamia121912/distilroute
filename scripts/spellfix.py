"""Does a spell corrector in front of the served model fix its typo weakness? (finding 4)

    python scripts/spellfix.py

Three typos per message cost the served MiniLM 30 pt. Training on typo'd copies cut that to 6
but failed the serving rule on small talk (RUNBOOK §3). This tries the other lever: leave the
model alone and correct the message first (`distilroute.spell`: a vocabulary from the Banking77
train text, known words from the model's own tokenizer, no new dependency).

The rule, written before the run: the corrector goes into the service only if, on the served
model, it
  (a) keeps clean accuracy at 0.856 or above (0.859 minus the 0.3 pt run-to-run noise),
  (b) still catches at least 97 % of CLINC150's out-of-scope messages at a 10 % budget
      (98 % now; the corrector also rewrites off-topic text toward banking words), and
  (c) cuts the three-typo loss by at least half (from 30 pt to 15 or less).
If it passes, `scripts/stress.py` with the corrector must also show no more invented `also`
intents than the 2 % now. Otherwise it is reported and not served.

Also measured: escalation at the cascade's 0.8 threshold, and the whole cascade (student when
sure, the teacher's own answer on that noisy message otherwise) on the 300 noisy test messages
the teacher labelled, so the typo cost the cascade already absorbs is visible.

Writes results/spellfix.json and docs/spellfix.md.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distilroute import spell, students  # noqa: E402
from distilroute.calibration import apply_temperature  # noqa: E402
from distilroute.data import DOCS, LABELS, RAW, RESULTS, load_labels, load_split, rel  # noqa: E402
from distilroute.perturb import KINDS, perturb  # noqa: E402

MODEL = "minilm_ft_oe_10k_teacher"  # served (model-v3)
COMPARE = "minilm_ft_aug_oe_10k_teacher"  # the typo-trained fix that was not served
THRESHOLD = 0.8
BUDGET = 0.10
RESAMPLES = 10_000


def probs(router: students.Router, texts: list[str]) -> np.ndarray:
    return np.vstack([router.proba(t)[1] for t in texts])


def entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(p + 1e-12)).sum(1)


def paired_ci(a: np.ndarray, b: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    """Mean of b - a (per-message hits) with a 95 % paired bootstrap interval."""
    rng = np.random.default_rng(seed)
    d = b.astype(float) - a.astype(float)
    idx = rng.integers(0, len(d), (RESAMPLES, len(d)))
    boots = d[idx].mean(1)
    return float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def main() -> None:
    test = load_split("test")
    gold = test.category.values
    oos = pd.read_csv(RAW / "clinc_oos.csv").text.tolist()
    fix = spell.banking77(MODEL)
    texts = {"clean": test.text.tolist()} | {k: [perturb(t, k) for t in test.text] for k in KINDS}

    t0 = time.perf_counter()
    fixed = {k: [fix(t) for t in v] for k, v in texts.items()}
    oos_fixed = [fix(t) for t in oos]
    n_msgs = sum(len(v) for v in texts.values()) + len(oos)
    spell_ms = (time.perf_counter() - t0) / n_msgs * 1000

    teacher = {}
    for kind in ("typo1", "typo3"):
        f = LABELS / f"test.perturb_{kind}.jsonl"
        if f.exists():
            teacher[kind] = load_labels(f"test.perturb_{kind}").teacher

    out = {"spell_ms_per_message": spell_ms, "models": {}}
    for name in (MODEL, COMPARE):
        if name not in students.available():
            print(f"skip {name}: not under models/")
            continue
        router = students.load(name)
        classes = np.array(router.proba("hi")[0])
        row: dict = {"kinds": {}}
        hits = {}
        for kind in texts:
            for arm, xs in (("plain", texts[kind]), ("spell", fixed[kind])):
                p = probs(router, xs)
                pc = apply_temperature(p, router.temperature) if router.temperature else p
                pred, conf = classes[pc.argmax(1)], pc.max(1)
                hit = pred == gold
                hits[(kind, arm)] = hit
                kept = conf >= THRESHOLD
                cell = {
                    "acc": float(hit.mean()),
                    "escalated": float((~kept).mean()),
                    "kept_acc": float(hit[kept].mean()),
                }
                if kind in teacher:
                    t = teacher[kind]
                    idx = t.index.values
                    casc = np.where(kept[idx], pred[idx], t.values)
                    cell["n_teacher"] = len(idx)
                    cell["cascade_acc"] = float((casc == gold[idx]).mean())
                    cell["teacher_acc"] = float((t.values == gold[idx]).mean())
                    cell["student_acc_same_rows"] = float(hit[idx].mean())
                row["kinds"].setdefault(kind, {})[arm] = cell
            d, lo, hi = paired_ci(hits[(kind, "plain")], hits[(kind, "spell")])
            row["kinds"][kind]["spell_minus_plain"] = {"diff": d, "lo": lo, "hi": hi}
            k = row["kinds"][kind]
            print(
                f"{name:30} {kind:6} plain {k['plain']['acc']:.3f}  spell {k['spell']['acc']:.3f}"
                f"  ({d:+.3f}, {lo:+.3f} to {hi:+.3f})"
            )

        # Off-topic detection: entropy, threshold at the 10 % budget of in-scope traffic.
        for arm, ins, outs in (
            ("plain", texts["clean"], oos),
            ("spell", fixed["clean"], oos_fixed),
        ):
            u_in, u_oos = entropy(probs(router, ins)), entropy(probs(router, outs))
            thr = float(np.quantile(u_in, 1 - BUDGET))
            y = np.r_[np.zeros(len(u_in)), np.ones(len(u_oos))]
            row.setdefault("oos", {})[arm] = {
                "auroc": float(roc_auc_score(y, np.r_[u_in, u_oos])),
                "caught_at_10pct": float((u_oos >= thr).mean()),
            }
            print(f"{name:30} oos {arm}: caught {row['oos'][arm]['caught_at_10pct']:.1%}")
        out["models"][name] = row

    s = out["models"][MODEL]
    clean, typo3 = s["kinds"]["clean"], s["kinds"]["typo3"]
    loss_plain = clean["plain"]["acc"] - typo3["plain"]["acc"]
    loss_spell = clean["spell"]["acc"] - typo3["spell"]["acc"]
    out["rule"] = {
        "a_clean_at_least_0.856": clean["spell"]["acc"] >= 0.856,
        "b_oos_at_least_97pct": s["oos"]["spell"]["caught_at_10pct"] >= 0.97,
        "c_typo3_loss_halved": loss_spell <= loss_plain / 2,
        "typo3_loss_plain": loss_plain,
        "typo3_loss_spell": loss_spell,
    }
    out["rule"]["passes"] = all(v for k, v in out["rule"].items() if k[0] in "abc")
    print(json.dumps(out["rule"], indent=2))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "spellfix.json").write_text(json.dumps(out, indent=2))
    write_doc(out)
    print(f"-> {rel(RESULTS)}/spellfix.json, {rel(DOCS)}/spellfix.md")


def write_doc(out: dict) -> None:
    pct = lambda x: f"{x:.0%}"  # noqa: E731
    lines = [
        "# A spell corrector in front of the served model",
        "",
        "_Generated by `scripts/spellfix.py`. The corrector (`distilroute/spell.py`) uses the "
        "Banking77 train text as its vocabulary and the model's tokenizer as its list of real "
        "words; no model, no new dependency, "
        f"{out['spell_ms_per_message']:.2f} ms per message. Accuracy is on the 3,080-message "
        "test split and its rule-built noisy copies; differences are paired with 95 % bootstrap "
        "intervals._",
        "",
    ]
    for name, row in out["models"].items():
        lines += [
            f"## `{name}`",
            "",
            "| input | accuracy | + spell corrector | difference (95 %) | escalated at 0.8 "
            "(plain → spell) |",
            "|---|---:|---:|---:|---:|",
        ]
        for kind, k in row["kinds"].items():
            d = k["spell_minus_plain"]
            lines.append(
                f"| {kind} | {k['plain']['acc']:.3f} | {k['spell']['acc']:.3f} | "
                f"{d['diff'] * 100:+.1f} pt ({d['lo'] * 100:+.1f} to {d['hi'] * 100:+.1f}) | "
                f"{pct(k['plain']['escalated'])} → {pct(k['spell']['escalated'])} |"
            )
        o = row["oos"]
        lines += [
            "",
            f"Off-topic (CLINC150, entropy, 10 % budget): caught "
            f"{o['plain']['caught_at_10pct']:.1%} → {o['spell']['caught_at_10pct']:.1%}, "
            f"AUROC {o['plain']['auroc']:.3f} → {o['spell']['auroc']:.3f}.",
            "",
        ]
        casc = [(kd, k) for kd, k in row["kinds"].items() if "cascade_acc" in k["plain"]]
        if casc:
            lines += [
                "Whole cascade on the noisy messages the teacher labelled (student when ≥ 0.8 "
                "sure, the teacher's answer on that same noisy message otherwise):",
                "",
                "| input | rows | teacher alone | student alone (plain / spell) | "
                "cascade (plain / spell) |",
                "|---|---:|---:|---:|---:|",
            ]
            for kd, k in casc:
                lines.append(
                    f"| {kd} | {k['plain']['n_teacher']} | {k['plain']['teacher_acc']:.3f} | "
                    f"{k['plain']['student_acc_same_rows']:.3f} / "
                    f"{k['spell']['student_acc_same_rows']:.3f} | "
                    f"{k['plain']['cascade_acc']:.3f} / {k['spell']['cascade_acc']:.3f} |"
                )
            lines.append("")
    r = out["rule"]
    verdict = "**passes**" if r["passes"] else "**does not pass**"
    lines += [
        "## The rule (written before the run)",
        "",
        f"- (a) clean accuracy ≥ 0.856: {'yes' if r['a_clean_at_least_0.856'] else 'no'}",
        f"- (b) off-topic caught ≥ 97 % at 10 %: {'yes' if r['b_oos_at_least_97pct'] else 'no'}",
        f"- (c) three-typo loss at most half: {r['typo3_loss_plain'] * 100:.1f} → "
        f"{r['typo3_loss_spell'] * 100:.1f} pt, {'yes' if r['c_typo3_loss_halved'] else 'no'}",
        "",
        f"The corrector {verdict} the first three conditions"
        + (
            "; `scripts/stress.py` with it decides the last (invented `also` ≤ 2 %)."
            if r["passes"]
            else ", so it is reported and not served."
        ),
        "",
        "**Caveat.** The typos are rule-built (`distilroute.perturb`): swaps, drops, doubles and "
        "neighbouring keys in words of 3+ letters. Real typos include phonetic misspellings and "
        "merged words, which an edit-distance corrector handles less well.",
        "",
    ]
    (DOCS / "spellfix.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
