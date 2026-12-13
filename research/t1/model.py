"""Local-only THX-01 adaptation. Short queries, cached prefix, one trainable block."""
import os
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open
from transformers import AutoModel, AutoConfig, AutoTokenizer

from data import CLASSES, LANGS, ROOT

REV = 'b323afcef149f9288a9d0daef4badd67b9b87c61'
BASE = Path(os.getenv('THX_DIR', Path.home() / '.cache/huggingface/hub/models--doofz--THX-01/snapshots' / REV))
CHECKPOINT = ROOT / 't1.safetensors'


class Prefix:
    def __init__(self, *, low_memory=False):
        self.tok = AutoTokenizer.from_pretrained(BASE / 'tokenizer', local_files_only=True)
        config = AutoConfig.from_pretrained(BASE / 'encoder', local_files_only=True)
        # Preserve the training RNG sequence. For inference skip random initialization
        # and leave the 256k vocabulary memory-mapped in its native fp16 format.
        with torch.device('meta' if low_memory else 'cpu'):
            self.model = AutoModel.from_config(config, attn_implementation='sdpa')
        if low_memory:
            self.model.rotary_emb = type(self.model.rotary_emb)(config)
        with safe_open(BASE / 'model.safetensors', framework='pt') as f:
            weights = {}
            for k in self.model.state_dict():
                t = f.get_tensor('encoder.' + k)
                weights[k] = t.float() if low_memory and k != 'embeddings.tok_embeddings.weight' else t
            self.model.load_state_dict(weights, assign=low_memory)
        self.last = self.model.layers.pop(-1)
        self.norm = self.model.final_norm
        self.model.final_norm = nn.Identity()
        self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def encode(self, queries):
        device = self.model.embeddings.tok_embeddings.weight.device
        batch = self.tok(queries, padding=True, return_tensors='pt').to(device)
        if batch.input_ids.size(1) > 64:
            raise ValueError('T1 accepts up to 64 tokens including special tokens')
        embeds = self.model.embeddings.tok_embeddings(batch.input_ids).float()
        out = self.model(inputs_embeds=embeds, attention_mask=batch.attention_mask)
        return out.last_hidden_state, batch.attention_mask.bool()


class Classifier(nn.Module):
    def __init__(self, prefix):
        super().__init__()
        self.block = prefix.last
        self.norm = prefix.norm
        self.rope = prefix.model.rotary_emb
        assert self.block.attention_type == 'full_attention'
        self.project = nn.Sequential(nn.Dropout(.12), nn.Linear(768, 192), nn.GELU(), nn.Dropout(.12))
        self.attention = nn.Linear(192, 4)
        self.heads = nn.ModuleList(nn.Linear(192, 3) for _ in range(4))

    def forward(self, x, mask):
        pos = torch.arange(x.size(1), device=x.device)[None, :]
        rope = self.rope(x, pos, self.block.attention_type)
        hidden = self.block(x, attention_mask=mask[:, None, None, :], position_embeddings=rope)
        z = self.project(self.norm(hidden))
        scores = self.attention(z).masked_fill(~mask[:, :, None], -torch.inf)
        pooled = scores.softmax(1).transpose(1, 2) @ z
        return torch.stack([head(pooled[:, i]) for i, head in enumerate(self.heads)], dim=1)


def decode(logits):
    outputs = []
    for row in logits.tolist():
        languages = [lang for lang, v in zip(LANGS, row[0]) if v >= 0]
        if not languages:
            languages = [LANGS[row[0].index(max(row[0]))]]
        pred = {'languages': sorted(languages)}
        for (name, categories), values in zip(CLASSES.items(), row[1:]):
            pred[name] = categories[values.index(max(values))]
        outputs.append(pred)
    return outputs
