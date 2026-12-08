# What was found, in full

_The detailed findings and limitations behind the [README](../README.md). Every number comes from a script in `scripts/`; intervals are 95 % paired bootstrap ([bootstrap.md](bootstrap.md))._

## Notes on the README table

- **Teacher cost** is Groq's *paid* list price. The free tier the labels were made with is
  rate-capped and not a production option. **Student cost** is CPU time on an AWS t3.small at
  on-demand price, one request at a time: an upper bound, and $0 on hardware you already own.
- **Latency** is one query at a time, in-process, on a consumer CPU (`scripts/bench_latency.py`,
  every row re-measured on one machine on 2026-10-17; the previous machine was ~30 % faster).
  **Measured under load** (finding 10), the served container on 2 CPUs sustains **497–921 requests
  per second** depending on the runner's CPU, which puts its cost at **$0.006–0.012 per 1M**,
  below the estimate above.
- **The served row's accuracy is the int8 graph through the serving code;** the other
  fine-tuned rows show the fp32 model's, with latency and cost from their int8 graphs. int8
  costs 0.0–0.7 pt (served MiniLM 0.863 → 0.859, DistilBERT 0.838, TinyBERT 0.792).
- **The three-tier row** picks its thresholds on one half of the test split and is scored on the
  other (5 random halvings, mean ± half-range), so it is never tuned on the queries it is scored
  on; it matches the LLM to within that noise, and the cost varies widely between halvings
  because the LLM share is so small (2.4 % ± 4.6 %). [cascade.md](cascade.md)
- **Reference, trained on all 10,003 human labels:** MiniLM 0.927, DistilBERT 0.928,
  TF-IDF 0.910. The 6–8-point gap to the distilled rows is the teacher's own error rate, passed
  on to the student.

- **How sure:** 3,080 test queries put a ±1.3 pt 95 % interval on every accuracy above (paired
  bootstrap, 10,000 resamples). Differences between two systems scored on the same queries are
  tighter: the served student is 0.8 pt below the teacher (−1.7 to +0.1), so within test noise
  of it; every 3,000-label student is reliably below it; and every claim below of "beats" or
  "ties" is checked the same way.
  [bootstrap.md](bootstrap.md)

## Findings

1. **Distillation keeps 99 % of the teacher's accuracy** (0.859 vs 0.867, served int8) at 4 ms
   and $0.03 per 1M requests. Labelling all 10,003 training queries instead of 3,000 is worth
   **+1.5 pt** (+0.6 to +2.4) for the fine-tuned MiniLM, for about $0.19 of LLM calls at paid
   prices. MiniLM-L6 at 22M parameters matches DistilBERT at 67M on human labels (0.927 vs
   0.928) and is at least as good on teacher labels (+0.8 pt, interval −0.0 to +1.6), so it is
   the model to ship. int8 quantisation costs 0.0–0.7 pt (0.863 → 0.859 for the served MiniLM,
   −0.8 to +0.1) for a 4× smaller graph.
2. **The cascade matches or beats the teacher using 14 % of its calls.** Calibrate the student
   (temperature scaling, fitted on a held-out slice of its training labels), answer when it is
   ≥ 0.8 confident, and send the rest to the LLM: 0.872 overall, +0.9 pt over the student alone
   (+0.2 to +1.7) and +0.5 pt over the LLM alone, at about a seventh of its cost. That last gap
   is within test noise (−0.0 to +1.1; ahead in 96 % of resamples), so the honest claim is
   *at least as good as the LLM*. Calibration is what makes "0.8" mean something. With thresholds
   chosen on held-out data, the cheapest system that **matches the LLM costs about $5 per 1M
   requests, ~40× less**: TF-IDF answers 58 % of queries, the served MiniLM most of the rest,
   and 2.4 % reach the LLM. With so few escalations the cost swings between halvings
   (± $9.96), so read it as "tens of times cheaper", not an exact factor. On 3,000 labels the
   same system needed 6.4 % of queries on the LLM and cost $13.76: a better student escalates
   less. The TF-IDF first tier saves LLM calls in 9 of 10 paired halves but changes accuracy by
   only ±0.1 pt at a fixed LLM budget; TinyBERT is no use as a first tier.
   [cascade.md](cascade.md)
3. **It knows when a message is not its job.** On CLINC150's 1,200 out-of-scope queries, the
   served model flags **98 %** of them while escalating only 10 % of genuine banking queries
   (AUROC 0.987); students without outlier exposure flag 86–97 % (AUROC 0.94–0.99; TinyBERT only
   67 %). Outlier
   exposure means 2,000 non-banking CLINC150 training queries were added to its training data
   with a uniform target ("none of these intents"); no extra LLM calls, and it costs nothing on
   banking queries (+0.1 pt, −0.5 to +0.7). Caveat: those queries come from the same dataset as
   the out-of-scope test set (a different split), so 98 % is the in-distribution figure; the
   86–97 % of the plain students is the safer guide to unseen kinds of off-topic text. Score
   with the entropy of the prediction, not max-probability: entropy wins on every model.
   Temperature scaling slightly *hurts* this separation, so calibrate for the cascade and use
   entropy for out-of-scope. [oos.md](oos.md)
4. **Typos are the weak spot, and the transformers are the fragile ones.** Re-scored on noisy
   copies of the test set, three typos per message cost TF-IDF 12 pt but the served MiniLM
   30, DistilBERT 33 and TinyBERT 43: WordPiece shatters a misspelt word into unfamiliar pieces,
   while TF-IDF's character n-grams still overlap with the right spelling. One typo: TF-IDF −4,
   served MiniLM −8. More labels did not help (3,000 or 10,003: −30 either way). The teacher
   barely notices: on the same 300 queries, three typos cost it **2.7 pt** (0.870 → 0.843)
   against 31 for the served model. Lowercase without punctuation, texting slang ("u", "pls",
   "acct") and greetings cost everyone 0–4 pt. The cascade absorbs part of it, because the
   students also get less sure: with three typos the served MiniLM escalates 54 % of messages
   instead of 14 % and stays 0.844 accurate on the rest, so noise shows up as LLM cost rather
   than silent misroutes. **The fix is free:** train on typo'd copies of the same
   teacher-labelled rows (`--augment typo1,typo3`, different random draws from the test copies,
   no extra LLM calls). On the fine-tuned MiniLM at 3,000 labels it cuts the three-typo loss
   from 30 to **10.5 pt** (one typo: 10 → 3) with clean accuracy unchanged (0.848 vs 0.847); on
   the frozen MiniLM from 29 to 16 pt; on TF-IDF from 12 to 9. It does not carry over to the
   other kinds of noise, which barely hurt anyway. Combined with the served recipe (10,003
   labels + outlier exposure) it cuts three typos from 30 to **6 pt** (one typo: 8 → 1.5) at
   0.862 clean, but it is **not served**: it grew surer of small talk, inventing an `also`
   intent on 4 % of single-question long tickets (served: 2 %) and losing 3–5 pt on 120-word
   tickets with sentence routing. It fails the swap rule fixed before the run (RUNBOOK §3), so
   the trade-off is reported, not shipped. **What is served instead: a spell corrector in
   front of the unchanged model** (`distilroute/spell.py`). Each word of 3+ letters that is
   neither in the Banking77 train text nor a whole word of the model's own WordPiece vocabulary
   is replaced by the closest train-text word (at most 2 edits, a swap counting as one; ties to
   the more frequent word). No model, no new dependency, 0.2 ms a message. Its rule was written
   before the run: three typos now cost **4.9 pt** instead of 30 (0.556 → 0.812; one typo
   0.779 → 0.844), clean accuracy 0.861 vs 0.859 (+0.0 to +0.3), off-topic still caught 97.8 %,
   invented `also` 2 % as before, long tickets slightly better. With three typos the student
   escalates 21 % instead of 54 %, and the whole cascade scores **0.870** on the teacher's 300
   three-typo messages, above the LLM alone on them (0.843). It also helps the typo-trained
   model (three typos −6.0 → −1.5 pt) but that model's small-talk problem stays. Caveat: the
   typos are rule-built; phonetic misspellings and merged words will be harder.
   [robustness.md](robustness.md), [stress.md](stress.md), [spellfix.md](spellfix.md)
5. **With no human labels the student does not beat its teacher; with 500 it does.** All
   10,003 LLM labels bring the fine-tuned student to 0.863 (fp32), a tie with the teacher's
   0.867 by test noise (−0.4 pt, −1.3 to +0.5) but not ahead of it. On 3,000 labels, soft
   top-3 targets, a confident-learning noise filter and self-training on the 7,003 unlabelled
   queries are together worth +0.7 pt (0.849), still 1.8 pt below the teacher. The soft target
   *hurts* on 77 near-synonym intents. What works is a small human budget spent in the right
   place: rank the teacher's labels by how little the student believes them (out-of-fold, the
   same confident-learning score) and have a human check the top of the list. 78 % of the first
   100 checked are real teacher errors, 5× the base rate. **500 checks lift the frozen student
   from 0.842 to 0.876, above the teacher's 0.867 (+0.9 pt, −0.3 to +2.0: ahead in 93 % of
   resamples); 1,000 reach 0.890, clearly above it (+2.2 pt, +1.1 to +3.4).** The same 500 human labels
   spent on random rows give 0.854, and on 500 *new* rows 0.857: fixing the LLM's labels is
   worth far more than adding to them (both gaps about +2 pt, intervals +1.3 to +3.0).
   **But that human was simulated, and a real one gets much less.** In those runs the gold label
   stood in for the reviewer, so every check was right. A real person then checked the top 110
   rows of the same list, shown the message, the teacher's label and a few suggestions, never
   gold. These are the hardest rows in the data: the teacher is right on only **24.5 %** of
   them. The reviewer was right on **43.9 %**, fixing 20 of the 83 teacher errors, changing 16
   to another wrong intent, leaving 35 and breaking 4 correct labels, at a median 10 s a row
   (27 min in all). Retrained on those answers the frozen student moves from 0.842 to **0.844**;
   with gold on the same 110 rows, 0.851. So the real reviewer delivered about **15 %** of the
   simulated gain, and 0.2 pt is within test noise. On near-synonym intents a non-expert
   reviewer cannot reliably beat the LLM, and Banking77's own gold labels are noisy on exactly
   these rows, so some "errors" are the dataset's. The simulated 500- and 1,000-check figures
   above are an upper bound that assumes an expert, error-free reviewer.
   [correction.md](correction.md), [human_review.md](human_review.md)
6. **Which tickets to pay the LLM for matters only at the start.** Picking the 500 most
   *typical* queries (k-means over the embeddings, no model needed) scores **0.785**, against
   0.708 for 500 random ones: about what random reaches with ~900 labels, so the cold start costs
   half the LLM calls. The edge fades by 1,500 labels and is gone by 2,000. Once there is a model
   to choose with, uncertainty and committee-disagreement selection buy only +0.5 pt, not the
   "2× fewer calls" the literature suggests, because the ambiguous tickets they pick are exactly
   the ones the teacher mislabels (19.8 % wrong vs 15.2 % on average).
7. **A lesson in leakage.** The first teacher run scored **0.948**. The test file is sorted by
   intent, so every batch of 20 queries shared one intent and the LLM used the batch as a hint.
   Relabelled in shuffled order: **0.867**. The labeller now always shuffles.
   [teacher.md](teacher.md)
8. **A new banking intent slips past per-message checks, so the service watches the traffic
   mix instead.** Retrained without 10 of the 77 intents (3 random draws), the student catches
   only **53 %** of their queries at the same 10 % escalation budget that catches 95 % of
   CLINC150's off-topic traffic. Distance scores on the embeddings, near-perfect on off-topic
   messages (AUROC 0.997), are *worse* here (0.72): a new banking intent sits among the known
   ones, and no per-message score tried beats entropy by more than noise. What gives it away is
   that one neighbour absorbs it (`failed_transfer` → `declined_transfer`, 88 %). So the service
   now has a **traffic monitor** (`GET /monitor`): it compares the mix of routed intents with a
   reference and names any intent whose share jumps. In simulation it flags a new intent at 5 %
   of traffic within a 2,000-message window 94 % of the time, at 10 % within 500 messages 97 %
   of the time, with 1.6 % false alarms. Adding the intent back with 5 labelled examples routes
   39 % of it correctly; **50 match the student that had it from the start**.
   [new_intents.md](new_intents.md)
9. **Long tickets used to break the served model; now it reads them, and small talk no longer
   fools it.** The first served model was cut at the 64 tokens it was trained on, so a question
   at the end of a 120-word ticket scored **0.013** (the cascade escalated 90 % of those, so they
   cost LLM calls rather than misroutes). Reading 512 tokens fixed most of that (0.803).
   DistilBERT recovers the same way (0.023 → 0.783); TinyBERT does not cope with long padding at
   all. Routing each sentence alone is the other lever, but plain fine-tuned students are
   confidently wrong on small talk ("hi there, hope you are well" → `card_arrival`), so a filler
   sentence outscores the real question. Outlier exposure (finding 3) removes that: no filler
   sentence passes the off-topic filter, and sentence routing lifts the served model on that
   120-word ticket from 0.733 to **0.830** (the same model without it: 0.517). It also makes the
   `also` field of `POST /route` (a second question in the same message) usable: at the service's
   0.9 threshold both questions come back in **50 %** of two-question messages, and only 2 % of
   single-question long tickets get an invented second intent. A 10,003-label model *without*
   outlier exposure, briefly served, invented one in 41 % even at 0.95, which is why the served
   model has it. [stress.md](stress.md)
10. **Load-tested, the router costs about a cent per 1M requests.** The Docker image with the
    served model on a Linux runner, real queries, 1–32 concurrent clients, no errors: **554 req/s
    on 1 CPU, 921 on 2, $0.005–0.006 per 1M** (AMD EPYC runner, 2026-10-18). The first served
    model, same architecture and graph size, did 270 / 497 req/s ($0.011–0.012) on an Intel Xeon
    runner: GitHub's runner CPU, not the model, accounts for the 2× (model time 1.0 vs 2.5 ms),
    so the honest figure is **$0.005–0.012**. Two service fixes came out of it: size
    onnxruntime's thread pool to the container's CPU quota (it had been throttled into a
    53–79 ms p95 at a single client), then run one single-thread inference per CPU (1.4–1.6× the
    throughput of one multi-thread inference at a time, each compared on one runner).
    [load_test.md](load_test.md)
11. **It is not a banking trick: the same results hold on a second dataset.** CLINC150 (150
    intents across 10 domains, from travel to small talk, 4,500 test messages) ran through the
    same scripts with one environment variable and no code changes. The LLM scores **0.889**;
    a frozen MiniLM on 3,000 of its labels keeps **97 %** of that (0.862; 98 % on Banking77);
    escalating its unsure 20 % to the LLM gives **0.893**, above the LLM alone; and a student
    on human labels (0.954) is *hurt* by escalation (0.932 at 30 %), because there the LLM is
    the weaker of the two, exactly as on Banking77. One slip: CLINC150's prompt still opened
    with Banking77's "banking app's support inbox" line. Relabelling a random sample of its test
    messages with its own line made no measurable difference, so the numbers stand.
    [clinc150/results.md](clinc150/results.md),
    [clinc150/domain_check.md](clinc150/domain_check.md)
12. **The cascade teaches the student for free.** Every escalated message comes back with the
    LLM's answer, paid for to serve the customer, so it can be kept as a label. Replaying the
    training split as 9 weeks of live traffic from a 500-label cold start, a frozen MiniLM
    retrained weekly on its own escalations goes from 0.704 to **0.852**, within 0.7 pt of
    labelling every message (0.859), with **31 % of the LLM calls** (2,901 vs 9,500). It even
    makes *fewer* calls than never retraining (2,901 vs 4,888), because a static student keeps
    escalating half its traffic, and it beats the same number of random labels by 1.3 pt. Live
    escalation falls from 48 % to 20–23 % a week. Simulated: no drift, the frozen student standing in
    for the fine-tuned one. [self_improving.md](self_improving.md)

## Limitations

- **Human labels still win, by about 6 pt.** A MiniLM trained on 10,003 human labels scores
  0.927, above every system in the table, the LLM included. Distillation is the answer when those
  labels do not exist yet or cannot be made fast enough; it is not a replacement for them. 500
  targeted human checks (finding 5) close only part of the gap.
- **The 500- and 1,000-check figures of finding 5 are simulated.** The gold label stands in for
  the reviewer, so every check is correct and free. One real, non-expert reviewer on the first
  110 rows got 15 % of the simulated gain (0.844 vs 0.851, from 0.842), so treat 0.876 and
  0.890 as an upper bound for an expert reviewer. One reviewer and 110 rows: a trained annotator
  or a larger review could land anywhere between the two.
- **The teacher saw a little human-labelled information.** The prompt carries no example
  queries, but 33 of the 77 descriptions were rewritten after reading three training queries per
  intent, because some names mislead (`get_physical_card` is about PINs). On the 200-query gate
  that took the teacher from 0.885 to 0.905. The prompt settings (descriptions, reasoning effort,
  batch size, top-3) were also chosen on those 200 *test* queries. Re-run on 200 fresh *train*
  queries, v2 still leads v1 by **+3.5 pt** (95 % +0.0 to +7.0), so the choice holds up but
  cannot be confirmed beyond noise ([descriptions_check.md](descriptions_check.md)).
  Both are disclosed choices, not a strict zero-shot protocol.
- **One test split served for evaluation and for choices.** Banking77 has no separate
  validation split, so which model is served and the `also` threshold were also decided on
  test-split results (the cascade thresholds are not: they are picked on one half and scored on
  the other). The guard is that each swap rule was written down before the run it judged
  (RUNBOOK §3), and the candidates differed by less than test noise, so any optimism is under
  ~1 pt; a fresh validation split would remove it.
- **Benchmark text, not tickets.** Banking77 queries are short (median 47 characters), English,
  one intent each and one snapshot in time. Long tickets, two questions in one message and new
  intents are simulated (findings 8 and 9) with rule-built text and held-out intents, not real
  traffic; personal data and slow drift are not measured at all.
- **Cost is list prices on stand-in hardware.** Teacher cost is a list price. Student cost is
  measured throughput (finding 10) on GitHub's shared runners, priced as a t3.small, which is a
  different and burstable machine; runner CPUs vary between runs, so throughput moves by up to
  3× from run to run.
- **One teacher, mostly one training seed.** Every student learns from gpt-oss-120b with one
  prompt. A second teacher on the same 200-query gate, gemini-3.5-flash, scores about the same
  (0.910 vs 0.905, agreeing on 96 % of queries; [second_teacher.md](second_teacher.md)),
  but no student was trained on its labels, so how the findings transfer to other LLMs is
  untested. The bootstrap intervals cover test sampling, not training randomness: three seeds of
  the 3,000-label fine-tune span **0.6 pt** (0.841–0.847; [seeds.md](seeds.md)), and
  the served model has a second seed within 0.2 pt int8 (0.859 / 0.860;
  [teacher10003/seeds.md](teacher10003/seeds.md)). Read differences under ~1 pt as ties.
- **Still open.** Most comparison rows use 3,000 labels; only the fine-tuned MiniLM was retrained
  on all 10,003. Typos are handled by a spell corrector (finding 4), tested on rule-built typos
  only, not on real misspellings.
