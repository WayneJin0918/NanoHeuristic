"""Pure-Code Oracle for Real Python Next-Byte Prediction vs 356K-Param Causal GPT Transformer.

Self-contained Variable-Order Interpolated Kneser-Ney PPM Suffix Trie (order 0..7) + Live 64-Byte
Recency Copy-Pointer (zero-shot exact copying of unseen OOD variable/function identifiers) +
4-Space Python Indentation & Colon Tab-Stop Automaton (0 neural nets, 0 backprop).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np


class SequencePredictor:
    def fit(self, train_bytes: np.ndarray) -> None:
        self.max_ord = 7
        counts: list[dict[bytes, dict[int, int]]] = [defaultdict(dict) for _ in range(8)]
        b = bytes(train_bytes.tolist())
        uni: dict[int, int] = defaultdict(int)
        for i, ch in enumerate(b):
            uni[ch] += 1
            for k in range(1, min(7, i) + 1):
                d = counts[k][b[i - k : i]]
                d[ch] = d.get(ch, 0) + 1
        p0 = np.full(128, 1e-6, dtype=np.float64)
        tot = float(sum(uni.values()))
        for ch, c in uni.items():
            if ch < 128:
                p0[ch] = c / tot
        self.p0 = p0 / p0.sum()
        self.tables = counts

    def predict_next(self, contexts: np.ndarray) -> np.ndarray:
        out = np.empty(len(contexts), dtype=np.uint8)
        disc = 0.72
        for idx, row in enumerate(contexts):
            ctx = bytes(row.tolist())
            p = self.p0.copy()
            for k in range(1, 8):
                d = self.tables[k].get(ctx[-k:])
                if not d:
                    break
                tot = float(sum(d.values()))
                p *= (disc * len(d)) / tot
                inv = 1.0 / tot
                for ch, c in d.items():
                    if ch < 128:
                        p[ch] += max(0.0, c - disc) * inv

            # Live 64-byte Recency Copy-Pointer for unseen OOD scientific/robotics identifiers
            for L in range(min(14, len(ctx) - 1), 1, -1):
                pos = ctx[:-1].rfind(ctx[-L:])
                if pos != -1:
                    nxt = ctx[pos + L]
                    w = 0.45 * (1.55 ** min(L, 7)) * (0.65 + 0.35 * (pos / 64.0))
                    if nxt < 128:
                        p[nxt] += w
                    pos2 = ctx[:pos].rfind(ctx[-L:])
                    if pos2 != -1 and ctx[pos2 + L] < 128:
                        p[ctx[pos2 + L]] += 0.5 * w
                    if L >= 4:
                        break

            # Python 4-space indentation & block-colon ':' tab-stop automaton
            if ctx[-1] == 10:
                pl = ctx[:-1].split(b"\n")[-1]
                if len(pl) - len(pl.lstrip(b" ")) + (4 if pl.rstrip(b" ").endswith(b":") else 0) > 0:
                    p[32] += 2.2
            elif ctx.endswith((b"\n ", b"\n  ", b"\n   ")):
                nl = ctx.rfind(b"\n")
                cur_sp = len(ctx) - 1 - nl
                pls = ctx[:nl].split(b"\n")
                if pls:
                    pl = pls[-1]
                    tgt_sp = len(pl) - len(pl.lstrip(b" ")) + (4 if pl.rstrip(b" ").endswith(b":") else 0)
                    if cur_sp < tgt_sp and (cur_sp % 4) != 0:
                        p[32] += 4.5

            out[idx] = int(np.argmax(p))
        return out
