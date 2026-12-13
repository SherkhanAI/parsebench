"""Train a supervised control and a distilled model with identical inputs and seed."""
import base64
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from student import CATEGORIES, LANGS, HERE, Student, decode, features

DATA = Path(os.environ.get('T1_DATA', HERE.parent))
OUT = Path(os.environ.get('T1_OUT', HERE))
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
TEMP = 2.
SEED = 407


def read(split):
    return [json.loads(line) for line in (DATA / (split + '.jsonl')).read_text().splitlines()]


def prepare(rows, vocab):
    lookup = {key: i+1 for i, key in enumerate(vocab)}
    ids = [[[lookup[f] for f in token if f in lookup] for token in features(r['query'])] for r in rows]
    width = max(len(tokens) for tokens in ids)
    length = max(len(t) for tokens in ids for t in tokens)
    x = torch.tensor([[t + [0]*(length-len(t)) for t in tokens] + [[0]*length]*(width-len(tokens))
                      for tokens in ids], dtype=torch.long, device=DEVICE)
    labels = []
    for row in rows:
        if 'gold' not in row:
            labels.append([[0., 0., 0.]]*4)  # hard loss masked out on fragments
            continue
        gold = row['gold']
        labels.append([[int(l in gold['languages']) for l in LANGS]] +
                      [[int(c == gold[k]) for c in cats] for k, cats in CATEGORIES.items()])
    return x, torch.tensor(labels, device=DEVICE, dtype=torch.float32)


class Compact(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.emb = nn.EmbeddingBag(n+1, 16, mode='sum', padding_idx=0)
        nn.init.normal_(self.emb.weight, std=.04)
        self.bias = nn.Parameter(torch.zeros(4, 3))

    def forward(self, x):
        # Last four numbers per word control attention separately for each task.
        num = x.ne(0).sum(2)
        z = self.emb(x.flatten(0, 1)).view(*num.shape, 16)
        z = z / num.clamp_min(1).float().sqrt().unsqueeze(-1)
        attn = z[:, :, 12:].masked_fill(num.unsqueeze(-1)==0, -torch.inf).softmax(1)
        logits = z[:, :, :12].reshape(*num.shape, 4, 3)
        return self.bias + (attn.unsqueeze(-1) * logits).sum(1)

    def export(self, keys, path, meta):
        w = self.emb.weight[1:].detach().cpu()
        scale = w.abs().max().item()/127
        q = (w/scale).round().clamp(-127, 127).to(torch.int8)
        payload = dict(format='t1-attention-i8-v1', keys=keys, scale=scale,
                       weights=base64.b64encode(q.numpy().tobytes()).decode(),
                       bias=self.bias.detach().flatten().tolist(), meta=meta)
        path.write_text(json.dumps(payload, ensure_ascii=False, separators=(',', ':'))+'\n')


def loss(logits, targets):
    lang = F.binary_cross_entropy_with_logits(logits[:, 0], targets[:, 0], reduction="none").mean(1)
    cats = -(targets[:, 1:] * logits[:, 1:].log_softmax(-1)).sum((1, 2))
    return lang + cats


def fit(name, alpha, keys, train, dev, teacher, rows):
    torch.manual_seed(SEED)
    model = Compact(len(keys)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=.035, weight_decay=.02)
    best, stale, history = float('inf'), 0, []
    path = OUT / (name + '.json')
    x, y = train
    for epoch in range(1, 41):
        model.train()
        for idx in torch.randperm(len(x), device=DEVICE).split(64):
            opt.zero_grad(set_to_none=True)
            batch = x[idx]
            # Feature dropout without removing the always-present default token.
            mask = torch.rand(batch.shape, device=DEVICE) < .14
            mask[:, 0] = False
            logits = model(batch.masked_fill(mask, 0))
            labeled = y[idx, 1].sum(1)
            objective = (1-alpha)*labeled*loss(logits, y[idx])
            if alpha:
                objective += alpha*TEMP**2*loss(logits/TEMP, teacher[idx])
            objective.mean().backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(dev[0])
            val = loss(logits, dev[1]).mean().item()
            exact = sum(decode(v)==r['gold'] for v, r in zip(logits.tolist(), rows))
        history.append(dict(epoch=epoch, dev_loss=val, exact=exact))
        if val < best:
            best, stale = val, 0
            model.export(keys, path, dict(alpha=alpha, temperature=TEMP, epoch=epoch, seed=SEED))
            print(name, epoch, 'dev loss', round(val, 4), 'exact', exact, flush=True)
        else:
            stale += 1
            if stale >= 5:
                break
    deployed = Student(path)
    quantized = [deployed(r['query']) for r in rows]
    exact = sum(v==r['gold'] for v,r in zip(quantized, rows))
    return dict(history=history, best_epoch=min(history,key=lambda r:r['dev_loss'])['epoch'],
                int8_dev_exact=exact, bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    train, dev = read('train'), read('dev')
    raw = json.loads((HERE / 'logits.json').read_text())
    if raw['train'] != hashlib.sha256((DATA / 'train.jsonl').read_bytes()).hexdigest():
        raise ValueError('Teacher logits and train data differ')
    augmented = train + raw['extra']
    if set(raw['targets']) != {r['id'] for r in augmented}:
        raise ValueError('Training ID mismatch')
    freq = Counter(f for r in train for token in features(r['query']) for f in token)
    keys = sorted(k for k,v in freq.items() if v >= 3)
    x = prepare(train, keys)
    valid = prepare(dev, keys)
    t = torch.tensor([raw['targets'][r['id']] for r in augmented], device=DEVICE) / TEMP
    soft = torch.cat([t[:, :1].sigmoid(), t[:, 1:].softmax(-1)], dim=1)
    stats = dict(device=DEVICE, torch=torch.__version__, teacher_sha256=raw['teacher'],
                 train_sha256=raw['train'], features=len(keys), seed=SEED, fragments=len(raw['extra']), temperature=TEMP)
    print('Training', len(train), 'dev', len(dev), 'features', len(keys), DEVICE, flush=True)
    hard = torch.cat([(t[:, :1] >= 0).float(), F.one_hot(t[:, 1:].argmax(-1), 3).float()], dim=1)
    for name, alpha in [('control', 0.), ('hard_teacher', .5), ('student', .5), ('extra', .5)]:
        inputs = prepare(augmented, keys) if name == 'extra' else x
        targets = hard if name == 'hard_teacher' else soft
        stats[name] = fit(name, alpha, keys, inputs, valid, targets, dev)
        print(name, 'int8 dev', stats[name]['int8_dev_exact'], '/', len(dev))
    (OUT / 'training.json').write_text(json.dumps(stats, indent=2)+'\n')


if __name__ == '__main__':
    main()
