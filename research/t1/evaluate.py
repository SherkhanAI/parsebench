"""Paired evaluation using one full forward pass per query, including tokenization."""
import hashlib
import json
import random
import resource
import statistics
import sys
import time
from collections import defaultdict

from parsebench.hardware import HardwareProfile
from parsebench.recommender import _extract_intents, _intent_summary
from data import FIELDS, ROOT, read, validate
from predict import Predictor
from model import CHECKPOINT


def regex(q):
    summary = _intent_summary(_extract_intents(q, HardwareProfile(ram_gb=16)))
    return {k: sorted(summary[k]) if k == 'languages' else summary[k] for k in FIELDS}


def hits(r, key):
    return [r[key][f] == r['gold'][f] for f in FIELDS]


def metrics(rows, key):
    n = len(rows)
    counts = [hits(r, key) for r in rows]
    exact = sum(map(all, counts))
    local = [r[key]['where'] for r in rows if r['gold']['where'] == 'local']
    any_where = [r[key]['where'] for r in rows if r['gold']['where'] == 'any']
    balanced = [r[key]['priority'] for r in rows if r['gold']['priority'] == 'balanced']
    return dict(n=n, correct=dict(zip(FIELDS, map(sum, zip(*counts)))),
                mean_pct=round(100*sum(map(sum, counts))/(4*n), 2), exact=exact,
                exact_pct=round(100*exact/n, 2), local=len(local), missed_local=len(local)-local.count('local'),
                local_to_cloud=local.count('cloud'), any_where=len(any_where), any_to_cloud=any_where.count('cloud'),
                balanced=len(balanced), false_priority=len(balanced)-balanced.count('balanced'))


def paired_interval(rows):
    # Resample whole scenario groups, keeping minimal pairs together.
    groups = defaultdict(list)
    for r in rows:
        groups[r.get('group', r['id'])].append(int(all(hits(r, 'model'))) - int(all(hits(r, 'regex'))))
    values = [(sum(d), len(d)) for d in groups.values()]
    rng = random.Random(922)
    diffs = []
    for _ in range(5000):
        scores, sizes = zip(*rng.choices(values, k=len(values)))
        diffs.append(sum(scores) / sum(sizes))
    diffs.sort()
    return [round(100 * diffs[i], 2) for i in (125, 4874)]


def benchmark(rows, predictor):
    times = defaultdict(list)
    for row in rows:
        row['gold'] = {k: row['gold'][k] for k in FIELDS}
        row['gold']['languages'] = sorted(row['gold']['languages'])
        for key, fn in [('regex', regex), ('model', predictor)]:
            start = time.perf_counter()
            row[key] = fn(row['query'])
            times[key].append((time.perf_counter()-start)*1000)
    result = {'delta_exact_pp_ci95': paired_interval(rows)}
    for key, latency in times.items():
        result[key] = dict(**metrics(rows, key), p50_ms=round(statistics.median(latency), 4),
                           p95_ms=round(sorted(latency)[int(.95*len(rows))], 4),
                           by_language={lang: metrics([r for r in rows if r['query_lang']==lang], key)
                                        for lang in sorted({r['query_lang'] for r in rows})})
    return result


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    splits = {key: read(ROOT / (key + '.jsonl')) for key in ('train', 'dev', 'test')}
    validate(splits)
    start = time.perf_counter()
    predict = Predictor()
    summary = dict(checkpoint_sha256=digest(CHECKPOINT), meta=predict.meta,
                   load_s_excluding_imports=round(time.perf_counter()-start, 3))
    for split in ('train', 'dev'):
        if predict.meta[split] != digest(ROOT / f'{split}.jsonl'):
            raise ValueError('Retrain after changing ' + split)
    for _ in range(3):
        predict('документы')
        regex('документы')
    for key, rows in [('dev', splits['dev']), ('test', splits['test']),
                      ('legacy', read(ROOT.parent / 't1_queries.jsonl'))]:
        summary[key] = benchmark(rows, predict)
        with (ROOT / (key + '.predictions.jsonl')).open('w') as f:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=f)
        for name in ('regex', 'model'):
            print(key, name, {k: v for k, v in summary[key][name].items() if k != 'by_language'})
        print('paired CI', summary[key]['delta_exact_pp_ci95'])
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary['process_peak_mib'] = round(rss / (1024**2 if sys.platform == 'darwin' else 1024), 1)
    (ROOT / 'metrics.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
