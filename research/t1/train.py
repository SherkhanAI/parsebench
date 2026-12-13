"""Supervised partial fine-tuning on CPU or CUDA, checkpoint selected by dev loss."""
import hashlib
import os
import time

import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from data import read, ROOT, CLASSES, LANGS
from model import Prefix, Classifier, CHECKPOINT, REV, decode

SEED = 407
BATCH = 32


def features(prefix, rows):
    batches = []
    for i in range(0, len(rows), BATCH):
        batches.append(prefix.encode([r['query'] for r in rows[i:i+BATCH]]))
        if i % 320 == 0:
            print('encoded', min(i+BATCH, len(rows)), '/', len(rows), flush=True)
    width = max(x.size(1) for x, _ in batches)
    x = torch.cat([F.pad(h, (0, 0, 0, width-h.size(1))) for h, _ in batches])
    m = torch.cat([F.pad(mask, (0, width-mask.size(1))) for _, mask in batches])
    lang = torch.tensor([[float(l in r['gold']['languages']) for l in LANGS] for r in rows])
    cats = torch.tensor([[v.index(r['gold'][k]) for k, v in CLASSES.items()] for r in rows])
    return x, m, lang.to(x.device), cats.to(x.device)


def step(model, batch):
    x, mask, lang, cats = batch
    logits = model(x, mask)
    loss = F.binary_cross_entropy_with_logits(logits[:, 0], lang)
    loss += sum(F.cross_entropy(logits[:, i+1], cats[:, i]) for i in range(3))
    return logits, loss


def main():
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    started = time.monotonic()
    device = torch.device(os.getenv('T1_DEVICE', 'cpu'))
    print('device', device, torch.cuda.get_device_name(device) if device.type == 'cuda' else '')
    prefix = Prefix()
    prefix.model.to(device)
    model = Classifier(prefix).to(device)
    print('trainable', sum(p.numel() for p in model.parameters() if p.requires_grad))
    paths = [ROOT / f'{s}.jsonl' for s in ('train', 'dev')]
    train, dev = map(read, paths)
    train_set = features(prefix, train)
    dev_set = features(prefix, dev)
    optimizer = torch.optim.AdamW([
        {'params': model.block.parameters(), 'lr': 5e-5},
        {'params': model.norm.parameters(), 'lr': 5e-5},
        {'params': [*model.project.parameters(), *model.heads.parameters(),
                    *model.attention.parameters()], 'lr': .0015}])
    best, stale = float('inf'), 0
    for epoch in range(1, 13):
        model.train()
        total = 0.
        for idx in torch.randperm(len(train), device=device).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            _, loss = step(model, [v[idx] for v in train_set])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()*len(idx)
        model.eval()
        with torch.no_grad():
            logits, val = step(model, dev_set)
        exact = sum(pred == row['gold'] for pred, row in zip(decode(logits), dev))
        print(f'epoch={epoch} train={total/len(train):.4f} dev={val.item():.4f} exact={exact}/{len(dev)} '
              f'time={time.monotonic()-started:.1f}s', flush=True)
        if val.item() < best:
            best, stale = val.item(), 0
            meta = {path.stem: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
            meta.update(base=REV, epoch=str(epoch), seed=str(SEED))
            save_file({k: v.detach().cpu() for k, v in model.state_dict().items()}, CHECKPOINT, metadata=meta)
        else:
            stale += 1
            if stale >= 3:
                break


if __name__ == '__main__':
    main()
