"""Import only data and weights from a T1 Colab ZIP and replay locally."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from data import ROOT, FIELDS, read
from evaluate import digest, metrics, paired_interval, regex
from model import CHECKPOINT
from predict import Predictor


def rows_from_zip(z, name):
    return [json.loads(line) for line in z.read(name).splitlines() if line.strip()]


def verify(z, dest, archive_sha):
    names = z.namelist()
    if len(set(names)) != len(names) or sum(i.file_size for i in z.infolist()) > 40 * 1024**2:
        raise ValueError('Unexpected archive layout or size')
    if z.testzip() is not None:
        raise ValueError('ZIP checksum failure')
    report = json.loads(z.read('report.json'))
    weight = dest / 't1.safetensors'
    weight.write_bytes(z.read('t1.safetensors'))
    if digest(weight) != report['sha256']:
        raise ValueError('Checkpoint SHA-256 mismatch')
    for split in ('train', 'dev', 'test'):
        name = split + '.jsonl'
        if z.read(name) != (ROOT / name).read_bytes():
            raise ValueError('Dataset mismatch: ' + name)
    legacy = read(ROOT.parent / 't1_queries.jsonl')
    for row in legacy:
        row['gold'] = {k: row['gold'][k] for k in FIELDS}
        row['gold']['languages'].sort()
    if rows_from_zip(z, 'legacy.jsonl') != legacy:
        raise ValueError('Legacy dataset mismatch')

    candidate, original = Predictor(weight), Predictor()
    if candidate.meta != report['meta'] or any(candidate.meta[s] != digest(ROOT / (s + '.jsonl'))
                                               for s in ('train', 'dev')):
        raise ValueError('Checkpoint metadata mismatch')
    result = dict(archive_sha256=archive_sha, checkpoint_sha256=digest(weight),
                  original_sha256=digest(CHECKPOINT), epoch=candidate.meta['epoch'])
    for split in ('dev', 'test', 'legacy'):
        rows = legacy if split == 'legacy' else read(ROOT / (split + '.jsonl'))
        expected = rows_from_zip(z, split + '.predictions.jsonl') if split != 'dev' else None
        if expected is not None and len(rows) != len(expected):
            raise ValueError('Prediction count mismatch')
        for idx, row in enumerate(rows):
            pred = candidate(row['query'])
            if expected is not None and expected[idx] != dict(row, model=pred):
                raise ValueError('Colab and local replay disagree at ' + row['id'])
            row.update(model=pred, original=original(row['query']), regex=regex(row['query']))
        summary = {k: metrics(rows, k) for k in ('regex', 'original', 'model')}
        if expected is not None and summary['model'] != report[split]:
            raise ValueError('Metrics mismatch for ' + split)
        summary['missed_local_ids'] = [r['id'] for r in rows if r['gold']['where'] == 'local'
                                       and r['model']['where'] != 'local']
        summary['delta_exact_vs_original_pp_ci95'] = paired_interval(
            [dict(r, regex=r['original']) for r in rows])
        result[split] = summary
        print(split, summary, flush=True)
        (dest / (split + '.predictions.jsonl')).write_text(
            ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    for name in ('report.json', 'train.log'):
        (dest / name).write_bytes(z.read(name))
    (dest / 'verified.json').write_text(json.dumps(result, indent=2) + '\n')
    return ROOT / ('colab-' + result['checkpoint_sha256'][:12])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    path = parser.parse_args().archive
    with TemporaryDirectory(dir=ROOT) as tmp, ZipFile(path) as z:
        dest = Path(tmp) / 'verified'
        dest.mkdir()
        out = verify(z, dest, digest(path))
        if out.exists():
            if any(not (out / f.name).is_file() or digest(f) != digest(out / f.name) for f in dest.iterdir()):
                raise FileExistsError(f'Existing results differ: {out}')
        else:
            dest.rename(out)
        print('Verified', out)
