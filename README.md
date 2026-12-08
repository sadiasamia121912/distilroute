# distilroute

**Distil an LLM support-ticket router into a 22M-parameter model: 99 % of the LLM's accuracy,
4 ms on a CPU, ~7,000× cheaper than one LLM call per ticket, built for $0.**

Teams route support tickets with a frontier LLM. It works, at orders of magnitude more cost and
latency than a small classifier. The production pattern is *LLM-as-teacher → small student*:
label once with the big model, train a tiny model on those labels, serve the tiny model. This
repo does that end to end on [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets)
(13k real banking-app queries, 77 intents) using a free-tier hosted LLM as the teacher, and
publishes the table that decides whether you needed the LLM at all.

It is not a novel classifier. It is a reproducible $0 recipe, and a handful of measured
results on questions teams actually have: how much accuracy distillation costs, when to still
call the LLM, whether the student knows a message is not its job, and which tickets are worth
paying the LLM to label.

![Accuracy against cost for every system: the distilled MiniLM sits near the LLM's accuracy at thousands of times less cost; cascades match or beat the LLM for a fraction of it](docs/accuracy_vs_cost.svg)

**Try it:** [live demo](https://huggingface.co/spaces/sadiasamia1219/distilroute) (the model runs
in your browser) · [model](https://huggingface.co/sadiasamia1219/distilroute-minilm-banking77)
(int8 ONNX + a dependency-light `route.py`) ·
[dataset](https://huggingface.co/datasets/sadiasamia1219/banking77-gpt-oss-labels) (every LLM
label next to the human one) ·
[case study](https://claude.ai/artifact/CqwqgvREwra9bT7zJgGb7p) (the story, with interactive charts)

**Key results** (every number with its interval in [docs/FINDINGS.md](docs/FINDINGS.md)):

- **99 % of the LLM's accuracy for ~7,000× less:** the served 22M-parameter student scores
  **0.859** vs the LLM's **0.867**, at 4 ms and ~$0.03 per 1M requests instead of $216, trained
  on LLM labels only.
- **Escalate only what it is unsure of:** sending its least-confident 14 % to the LLM gives
  **0.872**, at least as good as the LLM alone.
- **It knows what is not its job:** it flags **98 %** of off-topic messages, and a traffic
  monitor catches a new intent the per-message checks miss.
- **It transfers:** on CLINC150 (150 intents, 10 domains) the same scripts, unchanged, give the
  same three results.
- **It improves itself:** retrained on its own escalations, it nears the label-everything
  ceiling with 31 % of the LLM calls.
- **Human checks, measured honestly:** in simulation, 1,000 targeted checks of the LLM's labels
  lift the student clearly above its teacher. A real (non-expert) reviewer on 110 of them got
  only 15 % of the simulated gain, so the simulation is an upper bound.
- **Typos, its weak spot, now cost 5 pt instead of 30:** a small spell corrector built from the
  training text runs before the model (0.2 ms, no new dependency, clean accuracy unchanged), and
  with it the cascade beats the LLM even on messages with three typos.

## The table

The student never sees a human label. The served model trains on **all 10,003
teacher-labelled queries**, the comparison rows on the first **3,000**. Every accuracy is
against the human labels on the untouched 3,080-query test split (±1.3 pt, 95 %).

| model | params | teacher labels | accuracy | macro-F1 | p50 / p95 latency (CPU) | $ per 1M requests |
|---|---:|---:|---:|---:|---:|---:|
| **Teacher**: gpt-oss-120b, zero-shot (Groq) | 120B | — | **0.867** | 0.864 | API | 216.15 (1 query / call) · 26.62 (batched 20) |
| **MiniLM-L6 fine-tuned + outlier exposure, int8 ONNX** ← served | 22M | 10,003 | **0.859** (fp32 0.863) | 0.860 (fp32) | **4.0 / 7.9 ms** | **0.03** |
| MiniLM-L6 fine-tuned, int8 ONNX | 22M | 10,003 | 0.862 | 0.858 | 4.0 / 7.6 ms | 0.03 |
| MiniLM-L6 fine-tuned, int8 ONNX | 22M | 3,000 | 0.847 | 0.845 | 4.0 / 8.1 ms | 0.03 |
| MiniLM-L6 frozen + logistic head | 22M | 3,000 | 0.848 | 0.846 | 12.6 / 16.7 ms | 0.08 |
| DistilBERT fine-tuned, int8 ONNX | 67M | 3,000 | 0.839 | 0.837 | 11.9 / 24.7 ms | 0.08 |
| TinyBERT fine-tuned, int8 ONNX | 14M | 3,000 | 0.796 | 0.794 | 2.2 / 4.2 ms | 0.01 |
| TF-IDF + logistic regression | — | 3,000 | 0.812 | 0.809 | 2.0 / 2.9 ms | 0.01 |
| **Cascade**: served MiniLM, escalate to the LLM below 0.8 confidence | — | 10,003 | **0.872** | — | 4.0 ms for 86 % of queries | ≈ 30 |
| **Cascade**: TF-IDF → served MiniLM → LLM, cheapest thresholds that match the LLM | — | 3,000 / 10,003 | 0.863 ± 0.008 | — | 4.0 ms mean; 2 % also wait for the LLM | **5.26** ± 9.96 |

Teacher cost is Groq's paid list price; student cost is CPU time on an AWS t3.small (an upper
bound: load-tested, it is $0.005–0.012 per 1M). The three-tier cascade's thresholds are chosen
on one half of the test split and scored on the other. Notes, the human-label reference rows
(MiniLM 0.927) and every variant tried: [docs/FINDINGS.md](docs/FINDINGS.md),
[docs/results.md](docs/results.md).

## What was found

Each in one line; the full version, with intervals and caveats, is in
[docs/FINDINGS.md](docs/FINDINGS.md).

1. **Distillation keeps 99 % of the teacher's accuracy**; labelling 10,003 queries instead of
   3,000 is worth +1.5 pt for ~$0.19 of LLM calls, and MiniLM (22M) matches DistilBERT (67M).
2. **A calibrated cascade matches the LLM with 14 % of its calls**, and a three-tier
   TF-IDF → MiniLM → LLM cascade matches it for ~$5 per 1M requests.
3. **Off-topic detection: 98 % caught at a 10 % false-escalation rate**, from outlier exposure
   at no extra LLM cost; score with entropy, not max-probability.
4. **Typos were the weak spot** (−30 pt for three). Training on typo'd copies cut it to −6 pt but
   failed the serving rule on small talk; a spell corrector in front of the unchanged model cuts
   it to **−4.9 pt** and passes every condition, so it is served.
5. **The student ties its teacher on LLM labels alone; simulated human checks lift it above;
   a real reviewer gets 15 % of that gain.**
6. **Which tickets to pay the LLM for matters only at the start:** picking typical ones halves
   the cold-start cost; active learning adds +0.5 pt after that.
7. **A lesson in leakage:** an intent-sorted test file inflated the teacher from 0.867 to 0.948.
8. **New intents slip past per-message checks** (53 % caught), so the service watches the
   traffic mix and flags a new intent at 5 % of traffic 94 % of the time.
9. **Long tickets:** reading 512 tokens and routing each sentence takes a question at the end
   of a 120-word ticket from 0.013 to 0.830.
10. **Load-tested:** 554–921 req/s on 1–2 CPUs, about a cent per 1M requests.
11. **It is not a banking trick:** CLINC150 shows the same results with no code changes.
12. **The cascade teaches the student for free:** retraining on its own escalations gets within
    0.7 pt of labelling everything with 31 % of the LLM calls.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                      # service, scripts, pytest
python scripts/download_data.py                          # Banking77 → data/raw/
pytest -q
python scripts/baseline.py --labels teacher              # TF-IDF student, ~1 min on CPU
python scripts/evaluate.py                               # rebuilds docs/results.md
```

The transformer students need PyTorch (CPU is enough for the frozen MiniLM; the fine-tunes run
on a free Colab T4 via `notebooks/finetune_colab.ipynb`):

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements-train.txt
python scripts/setfit_student.py --mode frozen --labels teacher
```

Serve a student, same schema for every model (`GET /models` lists them):

```bash
uvicorn distilroute.serve:app --port 8000
curl -X POST 127.0.0.1:8000/route -H 'content-type: application/json' \
     -d '{"text": "my card still has not arrived"}'
# {"intent": "card_arrival", "confidence": 0.977, "ranked": [...], "calibrated": true, ...}
```

Or as a container: the served student (int8 ONNX, trained on teacher labels only), no torch,
no API key. The model is a [release file](https://github.com/sadiasamia121912/distilroute/releases/tag/model-v3);
CI builds this image and calls `/route` on every change.

```bash
curl -fsSLO https://github.com/sadiasamia121912/distilroute/releases/download/model-v3/minilm_ft_oe_10k_teacher.zip
unzip minilm_ft_oe_10k_teacher.zip          # -> models/minilm_ft_oe_10k_teacher/
docker build -t distilroute .
docker run --rm -p 8000:8000 distilroute
```

Labelling more data needs a free key (no card): copy `.env.example` to `.env`, set
`GROQ_API_KEY` (https://console.groq.com/keys), then `python scripts/label.py --split train`.


## Limitations

In short; each is spelled out in [docs/FINDINGS.md](docs/FINDINGS.md#limitations).

- **Human labels still win by ~6 pt** (MiniLM on 10,003 human labels: 0.927).
- **The large human-check gains are simulated**; one real reviewer got 15 % of them.
- **The teacher's prompt was tuned on 200 test queries** (33 of 77 intent descriptions
  rewritten); re-checked on fresh train queries, the choice holds but within noise.
- **One test split for evaluation and for choices** (Banking77 has no validation split); swap
  rules were written before each run.
- **Benchmark text, not real tickets:** short, English, one snapshot; long tickets and new
  intents are simulated.
- **Cost is list prices on stand-in hardware; one teacher, mostly one seed.** Read differences
  under ~1 pt as ties.

## Protocol and scope

Human labels are used **only for evaluation**; students train on teacher labels. The teacher is
zero-shot (intent names and one-line descriptions, no examples), labelling is checkpointed and
the label files are committed, so every number reproduces without an API key, and every number
in `docs/` comes from a re-runnable script in `scripts/`. The recipe covers "read a short text,
pick a bucket" (routing, moderation, triage), not free-text outputs.

_A one-page map of every result and script: [docs/START_HERE.md](docs/START_HERE.md). Status and
the full task list: [ROADMAP.md](ROADMAP.md). Project write-up: [docs/PROJECT.md](docs/PROJECT.md)._
