"""Load any trained router from models/<name>/ behind one interface, for serving and benchmarks.

Every student script leaves a `meta.json` (see `runs.model_dir`) whose `kind` picks the loader:

- `tfidf`  — a pickled sklearn pipeline (`model.joblib`)
- `minilm` — a sentence-transformer encoder (hub name, or a fine-tuned copy in `encoder/`)
             plus a logistic head (`head.joblib`)
- `onnx`   — a tokenizer + `model.int8.onnx` from `scripts/finetune.py`; needs only onnxruntime

plus `teacher`, the LLM itself through the same interface (one query per call, so its latency
is what a request would actually cost). Heavy imports happen inside the loaders so the service
only pays for the models it is asked for.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from distilroute.calibration import apply_temperature
from distilroute.data import DESCRIPTIONS, DOMAIN, MODELS, ROOT, categories

TEACHER = "teacher"


@dataclass
class Routed:
    intent: str | None
    confidence: float | None  # probability of `intent`; None for the teacher (no probabilities)
    ranked: list[str]  # top-3, best first


class Router:
    name: str
    kind: str
    temperature: float | None = None  # from meta.json; confidence is calibrated when set

    def proba(self, text: str) -> tuple[list[str], np.ndarray]:  # pragma: no cover - abstract
        raise NotImplementedError

    def route(self, text: str) -> Routed:
        classes, p = self.proba(text)
        if self.temperature:
            p = apply_temperature(p[None, :], self.temperature)[0]
        top = np.argsort(-p)[:3]
        return Routed(classes[top[0]], float(p[top[0]]), [classes[i] for i in top])


class TfidfRouter(Router):
    kind = "tfidf"

    def __init__(self, path: Path, meta: dict):
        import joblib

        self.name, self.temperature = meta["name"], meta.get("temperature")
        self.model = joblib.load(path / "model.joblib")
        self.classes = list(self.model.classes_)

    def proba(self, text: str):
        return self.classes, self.model.predict_proba([text])[0]


class MiniLMRouter(Router):
    kind = "minilm"

    def __init__(self, path: Path, meta: dict):
        import joblib
        from sentence_transformers import SentenceTransformer

        self.name, self.temperature = meta["name"], meta.get("temperature")
        enc = meta["encoder"]
        self.encoder = SentenceTransformer(
            str(path / enc) if (path / enc).is_dir() else enc, device="cpu"
        )
        self.head = joblib.load(path / "head.joblib")
        self.classes = list(self.head.classes_)

    def proba(self, text: str):
        x = self.encoder.encode([text], show_progress_bar=False)
        return self.classes, self.head.predict_proba(x)[0]


def cpu_limit(cpu_max: str | None = None) -> int:
    """How many CPUs this process may use: the cgroup quota (`docker run --cpus`) if there is
    one, else the CPUs it is allowed to run on. The service runs this many inferences at once.
    """
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    if cpu_max is None:
        try:  # cgroup v2: "<quota> <period>" or "max <period>"
            cpu_max = Path("/sys/fs/cgroup/cpu.max").read_text()
        except OSError:
            cpu_max = ""
    quota, _, period = cpu_max.strip().partition(" ")
    if quota.isdigit() and period.isdigit() and int(period):
        cpus = min(cpus or 1, math.ceil(int(quota) / int(period)))
    return max(1, cpus or 1)


def inference_threads() -> int:
    """onnxruntime threads per inference: 1 unless `DISTILROUTE_THREADS` says otherwise.

    Left alone, onnxruntime sizes its pool to the host's cores, which under a container's CPU
    quota spends the quota early in each scheduling period and stalls. A short query gains
    little from splitting one inference across threads; the service instead runs one
    single-thread inference per CPU (docs/load_test.md).
    """
    return max(1, int(os.environ.get("DISTILROUTE_THREADS") or 1))


# Tokens an ONNX student reads: its position limit (512 for MiniLM, DistilBERT and TinyBERT).
# It was 64, the training length, which cut a question at the end of a long ticket clean off
# (0.013 accuracy); at 512 the served model scores 0.803 there and exactly the same on short
# queries, which never reach 64 (docs/stress.md).
MAX_TOKENS = 512


class OnnxRouter(Router):
    kind = "onnx"

    def __init__(self, path: Path, meta: dict):
        import onnxruntime as ort
        from tokenizers import Tokenizer  # the fast tokenizer alone: no transformers at serve time

        self.name, self.temperature = meta["name"], meta.get("temperature")
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.no_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = inference_threads()
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path / "model.int8.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.classes = json.loads((path / "classes.json").read_text())
        self.max_tokens = MAX_TOKENS

    def proba(self, text: str):
        self.tokenizer.enable_truncation(max_length=self.max_tokens)
        enc = self.tokenizer.encode(text)
        feed = {
            "input_ids": np.array([enc.ids], dtype="int64"),
            "attention_mask": np.array([enc.attention_mask], dtype="int64"),
        }
        logits = self.session.run(["logits"], feed)[0][0]
        z = np.exp(logits - logits.max())
        return self.classes, z / z.sum()


class TeacherRouter(Router):
    """The LLM through the same interface: the final config (v2 descriptions, top-3, low)."""

    kind = name = TEACHER

    def __init__(self, provider: str = "groq"):
        from dotenv import load_dotenv

        from distilroute.teacher import Teacher

        load_dotenv(ROOT / ".env")
        raw = json.loads(DESCRIPTIONS.read_text(encoding="utf-8"))
        self.teacher = Teacher(
            labels=categories(),
            provider=provider,
            descriptions={k: v for k, v in raw.items() if not k.startswith("_")},
            reasoning_effort="low",
            top_k=3,
            domain=DOMAIN,
        )

    def route(self, text: str) -> Routed:
        r = self.teacher.label_batch([text])[0]
        return Routed(r.label, None, r.ranked)


class SpelledRouter(Router):
    """`inner`, reading each message after a spell corrector (`distilroute.spell`)."""

    def __init__(self, inner: Router, fix):
        self.inner, self.fix = inner, fix
        self.name, self.kind, self.temperature = (
            f"{inner.name}+spell",
            inner.kind,
            inner.temperature,
        )

    def proba(self, text: str):
        return self.inner.proba(self.fix(text))

    def __getattr__(self, attr: str):  # classes, tokenizer, ...: the inner model's
        return getattr(self.inner, attr)


LOADERS = {"tfidf": TfidfRouter, "minilm": MiniLMRouter, "onnx": OnnxRouter}


def available() -> dict[str, dict]:
    """name -> meta for every loadable model under models/, plus the teacher if a key is set."""
    out = {}
    for meta_path in sorted(MODELS.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text())
        if meta.get("kind") in LOADERS:
            out[meta["name"]] = meta
    if teacher_key_set():
        out[TEACHER] = {"kind": TEACHER, "name": TEACHER}
    return out


def teacher_key_set() -> bool:
    """A non-empty GROQ_API_KEY in the environment or in .env (an empty .env line is not a key)."""
    if os.environ.get("GROQ_API_KEY"):
        return True
    try:
        from dotenv import dotenv_values
    except ImportError:  # the service image has neither python-dotenv nor a .env
        return False
    return bool((dotenv_values(ROOT / ".env").get("GROQ_API_KEY") or "").strip())


def load(name: str) -> Router:
    if name == TEACHER:
        return TeacherRouter()
    path = MODELS / name
    meta = json.loads((path / "meta.json").read_text())
    return LOADERS[meta["kind"]](path, meta)
