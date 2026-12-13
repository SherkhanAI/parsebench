"""Compact T1 inference with only the Python standard library."""
import base64
import json
import math
import re
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANGS = ('ru', 'kk', 'en')
CATEGORIES = {'docs': ('general', 'financial', 'scanned'),
              'priority': ('balanced', 'fast', 'accuracy'),
              'where': ('any', 'local', 'cloud')}


def features(query):
    words = re.findall(r'\w+|[<>]', query.casefold().replace('ё', 'е'))
    if not words or len(words) > 64 or len(query) > 1024:
        raise ValueError('Expected a short non-empty request (up to 64 words, 1024 characters)')
    yield ['#default']
    for i, w in enumerate(words):
        f = ['w:' + w]
        if i:
            f.append('b:' + words[i-1] + ' ' + w)
        if re.search('[әғқңөұүһі]', w):
            f.append('#kazakh')
        elif re.search('[а-я]', w):
            f.append('#cyrillic')
        elif re.search('[a-z]', w):
            f.append('#latin')
        token = '^' + w + '$'
        for n in (3, 4, 5):
            f.extend(token[j:j+n] for j in range(len(token) - n + 1))
        yield f


def decode(rows):
    langs = [name for name, v in zip(LANGS, rows[0]) if v >= 0]
    result = {'languages': sorted(langs or [LANGS[rows[0].index(max(rows[0]))]])}
    for (name, cats), values in zip(CATEGORIES.items(), rows[1:]):
        result[name] = cats[values.index(max(values))]
    return result


class Student:
    def __init__(self, path=HERE / 'student.json'):
        d = json.loads(Path(path).read_text())
        if d['format'] != 't1-attention-i8-v1':
            raise ValueError('Wrong checkpoint format')
        self.scale = d['scale']
        self.bias = d['bias']
        rows = struct.iter_unpack('16b', base64.b64decode(d['weights'], validate=True))
        self.table = dict(zip(d['keys'], rows, strict=True))

    def logits(self, query):
        tokens = []
        for fs in features(query):
            vectors = [self.table[f] for f in fs if f in self.table]
            if not vectors:
                continue
            scale = self.scale / math.sqrt(len(vectors))
            tokens.append([sum(column)*scale for column in zip(*vectors)])
        outputs = []
        for field in range(4):
            scores = [t[12+field] for t in tokens]
            m = max(scores)
            weights = [math.exp(v-m) for v in scores]
            denom = sum(weights)
            outputs.append([self.bias[j] + sum(t[j]*w for t, w in zip(tokens, weights))/denom
                            for j in range(3*field, 3*field+3)])
        return outputs

    def __call__(self, query):
        return decode(self.logits(query))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('query')
    parser.add_argument('--checkpoint', default=HERE / 'student.json')
    args = parser.parse_args()
    print(json.dumps(Student(args.checkpoint)(args.query), ensure_ascii=False))
