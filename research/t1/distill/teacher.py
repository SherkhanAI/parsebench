"""Produce soft targets from the verified T4 checkpoint using only train requests."""
import hashlib
import json
import random
import re
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
T1 = HERE.parent
sys.path.insert(0, str(T1))
from predict import Predictor
from data import read, validate, norm

CKPT = T1 / 'colab-67864f6b6c8c/t1.safetensors'
SHA = '67864f6b6c8c973f681f55fbad49f55fcd03b9223496e195dc8ab0af041e67d8'


def fragments(train, excluded):
    """Unlabelled short requests by deleting a random clause from train only."""
    rng = random.Random(101)
    seen = {norm(r['query']) for r in [*train, *excluded]}
    result = []
    for row in train:
        parts = re.split(r', |\. | — |\n', row['query'])
        if len(parts) < 2:
            continue
        for _ in range(2):
            keep = rng.sample(parts, rng.randrange(1, len(parts)))
            q = ', '.join(keep)
            key = norm(q)
            if len(key) < 8 or key in seen:
                continue
            result.append(dict(id=f"fragment_{len(result)}", query=q, parent=row['id']))
            seen.add(key)
    return result


@torch.inference_mode()
def main():
    splits = {s: read(T1 / (s + '.jsonl')) for s in ('train', 'dev', 'test')}
    validate(splits)
    if hashlib.sha256(CKPT.read_bytes()).hexdigest() != SHA:
        raise ValueError('Unexpected teacher')
    teacher = Predictor(CKPT)
    digest = hashlib.sha256((T1 / 'train.jsonl').read_bytes()).hexdigest()
    if digest != teacher.meta['train']:
        raise ValueError('Training corpus changed')
    extra = fragments(splits['train'], splits['test'] + splits['dev'] + read(T1.parent / 't1_queries.jsonl'))
    rows = splits['train'] + extra
    targets = {}
    for i in range(0, len(rows), 32):
        batch = rows[i:i+32]
        logits = teacher.model(*teacher.prefix.encode([r['query'] for r in batch]))
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite teacher logits')
        targets.update({r['id']: v for r, v in zip(batch, logits.tolist(), strict=True)})
        if i % 320 == 0:
            print('teacher', i, '/', len(rows), flush=True)
    out = dict(teacher=SHA, train=digest, extra=extra, targets=targets)
    (HERE / 'logits.json').write_text(json.dumps(out, separators=(',', ':')) + '\n')
    print('Saved', len(targets), 'soft targets')


if __name__ == '__main__':
    main()
