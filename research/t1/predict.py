"""Inspect T1 predictions without changing Parsebench or authorizing any uploads."""
import argparse
import json

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from model import Classifier, Prefix, CHECKPOINT, REV, decode


class Predictor:
    def __init__(self, checkpoint=CHECKPOINT):
        torch.set_num_threads(4)
        with safe_open(checkpoint, framework='pt') as f:
            self.meta = f.metadata()
        if self.meta['base'] != REV:
            raise ValueError('Wrong THX-01 revision for checkpoint')
        self.prefix = Prefix(low_memory=True)
        self.model = Classifier(self.prefix)
        self.model.load_state_dict(load_file(checkpoint))
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, query):
        if not query.strip():
            raise ValueError('Empty request')
        return decode(self.model(*self.prefix.encode([query])))[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default=CHECKPOINT, help='T1 safetensors file')
    parser.add_argument('query')
    args = parser.parse_args()
    try:
        print(json.dumps(Predictor(args.checkpoint)(args.query), ensure_ascii=False))
    except ValueError as e:
        parser.error(str(e))
