"""Локальная модель разбора запроса T1 (дистиллированный ученик THX-01).

Чистый Python, без torch: n-граммные признаки → int8-эмбеддинги → внимание по словам → 4 головы
(языки документов, тип документов, приоритет, где запускать). Веса 0.37 MB, ~0.05 мс на запрос.
Проверка на закрытом наборе: research/t1/VERIFY.md. Решение «облако» модели не доверяется.
"""

from __future__ import annotations

import base64
import json
import math
import re
import struct
from functools import lru_cache
from pathlib import Path

WEIGHTS = Path(__file__).resolve().parent / "data" / "t1_student.json"
LANGS = ("ru", "kk", "en")
CATEGORIES = {
    "docs": ("general", "financial", "scanned"),
    "priority": ("balanced", "fast", "accuracy"),
    "where": ("any", "local", "cloud"),
}
MAX_WORDS = 64


def _features(query: str):
    words = re.findall(r"\w+|[<>]", query.casefold().replace("ё", "е"))[:MAX_WORDS]
    yield ["#default"]
    for i, w in enumerate(words):
        f = ["w:" + w]
        if i:
            f.append("b:" + words[i - 1] + " " + w)
        if re.search("[әғқңөұүһі]", w):
            f.append("#kazakh")
        elif re.search("[а-я]", w):
            f.append("#cyrillic")
        elif re.search("[a-z]", w):
            f.append("#latin")
        token = "^" + w + "$"
        for n in (3, 4, 5):
            f.extend(token[j:j + n] for j in range(len(token) - n + 1))
        yield f


class IntentModel:
    def __init__(self, path: Path = WEIGHTS) -> None:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("format") != "t1-attention-i8-v1":
            raise ValueError("Неизвестный формат весов T1")
        self.scale = d["scale"]
        self.bias = d["bias"]
        rows = struct.iter_unpack("16b", base64.b64decode(d["weights"], validate=True))
        self.table = dict(zip(d["keys"], rows, strict=True))

    def _logits(self, query: str) -> list[list[float]]:
        tokens = []
        for fs in _features(query):
            vectors = [self.table[f] for f in fs if f in self.table]
            if vectors:
                s = self.scale / math.sqrt(len(vectors))
                tokens.append([sum(col) * s for col in zip(*vectors)])
        outputs = []
        for field in range(4):
            scores = [t[12 + field] for t in tokens]
            m = max(scores)
            w = [math.exp(v - m) for v in scores]
            z = sum(w)
            outputs.append([self.bias[j] + sum(t[j] * wi for t, wi in zip(tokens, w)) / z for j in range(3 * field, 3 * field + 3)])
        return outputs

    def predict(self, query: str) -> dict:
        rows = self._logits(query)
        langs = [name for name, v in zip(LANGS, rows[0]) if v >= 0]
        out: dict = {"languages": sorted(langs or [LANGS[rows[0].index(max(rows[0]))]])}
        for (name, cats), values in zip(CATEGORIES.items(), rows[1:]):
            out[name] = cats[values.index(max(values))]
        return out


@lru_cache(maxsize=1)
def load() -> IntentModel:
    return IntentModel()
