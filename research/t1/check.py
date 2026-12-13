"""Offline integrity checks for the T1 dataset, checkpoint and evaluation report."""
import json
from collections import Counter

import torch
from rapidfuzz import fuzz, process

from data import ROOT, FIELDS, read, validate, LANGS
from evaluate import digest, regex
from predict import Predictor, CHECKPOINT


def main():
    splits = {s: read(ROOT / (s + '.jsonl')) for s in ('train', 'dev', 'test')}
    validate(splits)
    report = json.loads((ROOT / 'metrics.json').read_text())
    assert digest(CHECKPOINT) == report['checkpoint_sha256']
    for key in ('train', 'dev'):
        assert report['meta'][key] == digest(ROOT / (key + '.jsonl'))
    for split in ('dev', 'test'):
        assert Counter(r['query_lang'] for r in splits[split]) == dict.fromkeys(
            (*LANGS, 'mix'), len(splits[split])//4)
        train_queries = [r['query'].casefold() for r in splits['train']]
        for row in splits[split]:
            assert not process.extractOne(row['query'].casefold(), train_queries,
                                          scorer=fuzz.token_sort_ratio, score_cutoff=90), row
    splits['legacy'] = read(ROOT.parent / 't1_queries.jsonl')
    for split in ('dev', 'test', 'legacy'):
        rows = read(ROOT / (split + '.predictions.jsonl'))
        for original, row in zip(splits[split], rows, strict=True):
            assert original['id'] == row['id'] and original['query'] == row['query']
            assert sorted(original['gold']['languages']) == row['gold']['languages']
            assert all(original['gold'][f] == row['gold'][f] for f in FIELDS[1:])
            assert regex(row['query']) == row['regex'], row
        for key in ('model', 'regex'):
            summary = report[split][key]
            assert summary['n'] == len(rows)
            assert summary['exact'] == sum(r[key] == r['gold'] for r in rows)
            for f in FIELDS:
                assert summary['correct'][f] == sum(r[key][f] == r['gold'][f] for r in rows)
            local = [r[key]['where'] for r in rows if r['gold']['where'] == 'local']
            assert summary['missed_local'] == len(local) - local.count('local')
            assert summary['local_to_cloud'] == local.count('cloud')
            assert summary['false_priority'] == sum(r[key]['priority'] != 'balanced'
                                                    for r in rows if r['gold']['priority'] == 'balanced')
    predictor = Predictor()
    rows = read(ROOT / 'test.predictions.jsonl')
    for row in rows:
        assert predictor(row['query']) == row['model'], row['id']
    with torch.inference_mode():
        queries = [r['query'] for r in rows[:5]]
        batched = predictor.model(*predictor.prefix.encode(queries))
        single = torch.cat([predictor.model(*predictor.prefix.encode([q])) for q in queries])
        torch.testing.assert_close(batched, single, atol=.001, rtol=.001)
    for invalid in ('  ', 'word ' * 100):
        try:
            predictor(invalid)
        except ValueError:
            continue
        raise AssertionError('Expected rejection of invalid query')
    print('OK: data, metrics, predictions, padding and input bounds')


if __name__ == '__main__':
    main()
