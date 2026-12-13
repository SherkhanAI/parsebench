"""Build T1 v1 locally. Labels come from authored examples/clauses, never from regex."""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LANGS = ('ru', 'kk', 'en')
CLASSES = {'docs': ('general', 'financial', 'scanned'),
           'priority': ('balanced', 'fast', 'accuracy'), 'where': ('any', 'local', 'cloud')}
FIELDS = ('languages', *CLASSES)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def lines(name):
    for line in (ROOT / name).read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            yield line


def record(lang, query, group, langs, docs, priority, where):
    return dict(task='T1', query_lang=lang, query=query, group=group, verified=False,
                gold=dict(languages=sorted(langs.split('+')), docs=docs, priority=priority, where=where))


def authored(split):
    for line in lines(split + '.txt'):
        lang, langs, d, p, w, group, q = line.split(maxsplit=6)
        yield record(lang, q.replace('\\n', '\n'), group, langs, CLASSES['docs']['gfs'.index(d)],
                     CLASSES['priority']['bfq'.index(p)], CLASSES['where']['alc'.index(w)])


def compose():
    bank = defaultdict(dict)
    for line in lines('clauses.txt'):
        key, *choices = line.split('|')
        lang, slot, label = key.split()
        bank[lang, slot][label] = choices
    rng = random.Random(139)
    # Mixed queries always name document languages explicitly.
    for lang in (*LANGS, 'mix'):
        for i in range(480):
            first, second = rng.sample(LANGS, 2) if lang == 'mix' else (lang, lang)
            docs = rng.choice(CLASSES['docs'])
            priority = rng.choices(CLASSES['priority'], [4, 3, 3])[0]
            where = rng.choices(CLASSES['where'], [4, 4, 2])[0]
            explicit = lang == 'mix' or rng.random() < .53
            langs = rng.choice([*LANGS, *LANGS, 'kk+ru', 'en+kk', 'en+ru']) if explicit else lang
            parts = [rng.choice(bank[first, 'docs'][docs])]
            if explicit:
                parts.append(rng.choice(bank[second, 'languages'][langs]))
            for slot, label in [('priority', priority), ('where', where)]:
                if label != CLASSES[slot][0] or rng.random() < .2:
                    parts.append(rng.choice(bank[rng.choice([first, second]), slot][label]))
            if rng.random() < .35:
                parts.append(rng.choice(bank[first, 'noise']['-']))
            rng.shuffle(parts)
            q = rng.choice([', ', ', ', '. ', ' — ', '\n', ' ']).join(parts)
            if rng.random() < .25:
                q = q.lower()
            yield record(lang, q, 'composed', langs, docs, priority, where)


def norm(q):
    return re.sub(r'[\W_]', '', q.casefold().replace('ё', 'е'))


def validate(splits):
    seen = {norm(row['query']) for row in read(ROOT.parent / 't1_queries.jsonl')}
    groups = set()
    for split, rows in splits.items():
        current = {row['group'] for row in rows}
        if groups & current:
            raise ValueError('group overlap')
        groups.update(current)
        for row in rows:
            q, g = norm(row['query']), row['gold']
            if not q or q in seen:
                raise ValueError(f'duplicate/empty: {row}')
            seen.add(q)
            if set(g) != set(FIELDS) or not set(g['languages']) <= set(LANGS) or not g['languages']:
                raise ValueError(row)
            if any(g[k] not in values for k, values in CLASSES.items()):
                raise ValueError(row)
        print(split, len(rows), Counter(row['query_lang'] for row in rows),
              {k: dict(Counter(row['gold'][k] for row in rows)) for k in CLASSES})


def build():
    splits = {key: list(authored(key)) for key in ('dev', 'test')}
    reserved = {norm(r['query']) for r in read(ROOT.parent / 't1_queries.jsonl')}
    reserved.update(norm(r['query']) for rows in splits.values() for r in rows)
    train = []
    for row in compose():
        key = norm(row['query'])
        if key not in reserved:
            train.append(row)
            reserved.add(key)
    splits['train'] = train
    validate(splits)
    for name, rows in splits.items():
        with (ROOT / (name + '.jsonl')).open('w') as f:
            for i, row in enumerate(rows):
                print(json.dumps(dict(id=f'{name}_{i:04}', **row), ensure_ascii=False), file=f)


if __name__ == '__main__':
    build()
