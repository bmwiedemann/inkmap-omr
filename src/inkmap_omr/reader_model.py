#!/usr/bin/env python3
"""E11c reader: staff strip of detector class maps -> tokens.

  stem     convolutions, 128 x W strip -> 8 x W/4 features; the 8 rows go
           into the channels, so the encoder sees one vector per half staff
           space of width (W/4 positions)
  encoder  transformer over those positions (runs once per staff: this is
           where the parameters are)
  decoder  small transformer, one token per step, with a key-value cache
           (self-attention keys/values are appended, cross-attention ones
           are computed once per staff)

`decode` returns for every step the chosen token, its probability and the
runner-up, so callers get per-token confidence and alternatives; `nbest`
gives the n most probable readings of a staff (beam search) with their
log probabilities.  A forced prefix (the metre context, or clef and key
when the caller knows them) goes into either.
"""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from .reader_tokens import VOCAB, TOK, PAD, BOS, EOS, N_VOCAB_V1

DOWN = 4          # strip columns per encoder position


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = nn.Conv2d(c, c, 3, padding=1)
        self.b = nn.Conv2d(c, c, 3, padding=1)
        self.n1 = nn.GroupNorm(8, c)
        self.n2 = nn.GroupNorm(8, c)

    def forward(self, x):
        y = self.a(F.relu(self.n1(x)))
        return x + self.b(F.relu(self.n2(y)))


class Stem(nn.Module):
    def __init__(self, cin, d, c=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, c, 5, stride=2, padding=2), nn.GroupNorm(8, c),
            nn.ReLU(),
            nn.Conv2d(c, 2 * c, 3, stride=2, padding=1), Res(2 * c),
            nn.GroupNorm(8, 2 * c), nn.ReLU(),
            nn.Conv2d(2 * c, 3 * c, 3, stride=(2, 1), padding=1), Res(3 * c),
            nn.GroupNorm(8, 3 * c), nn.ReLU(),
            nn.Conv2d(3 * c, 4 * c, 3, stride=(2, 1), padding=1),
            nn.GroupNorm(8, 4 * c), nn.ReLU())
        self.proj = nn.Linear(4 * c * 8, d)

    def forward(self, x):                  # [B, C, 128, W]
        y = self.net(x)                    # [B, 4c, 8, W/4]
        b, c, h, w = y.shape
        return self.proj(y.permute(0, 3, 1, 2).reshape(b, w, c * h))


def sinus(n, d, device):
    pos = torch.arange(n, device=device)[:, None]
    i = torch.arange(0, d, 2, device=device)[None, :]
    a = pos / torch.pow(10000.0, i / d)
    pe = torch.zeros(n, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(a), torch.cos(a)
    return pe


class Attn(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def split(self, x):
        b, n, d = x.shape
        return x.view(b, n, self.h, d // self.h).transpose(1, 2)

    def kv(self, m):
        return self.split(self.k(m)), self.split(self.v(m))

    def forward(self, x, k, v, mask=None):
        q = self.split(self.q(x))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        b, _h, n, _d = y.shape
        return self.o(y.transpose(1, 2).reshape(b, n, -1))


class EncLayer(nn.Module):
    def __init__(self, d, heads, ff, drop):
        super().__init__()
        self.att = Attn(d, heads)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(drop),
                                nn.Linear(ff, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask):
        y = self.n1(x)
        k, v = self.att.kv(y)
        x = x + self.drop(self.att(y, k, v, mask))
        return x + self.drop(self.ff(self.n2(x)))


class DecLayer(nn.Module):
    def __init__(self, d, heads, ff, drop):
        super().__init__()
        self.self_att, self.cross = Attn(d, heads), Attn(d, heads)
        self.n1, self.n2, self.n3 = (nn.LayerNorm(d) for _ in range(3))
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(drop),
                                nn.Linear(ff, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, causal, mk, mv, mmask):
        y = self.n1(x)
        k, v = self.self_att.kv(y)
        x = x + self.drop(self.self_att(y, k, v, causal))
        x = x + self.drop(self.cross(self.n2(x), mk, mv, mmask))
        return x + self.drop(self.ff(self.n3(x)))

    def step(self, x, cache, mk, mv, mmask):
        """One position; cache = (keys, values) of the earlier positions."""
        y = self.n1(x)
        k, v = self.self_att.kv(y)
        if cache is not None:
            k = torch.cat([cache[0], k], 2)
            v = torch.cat([cache[1], v], 2)
        x = x + self.self_att(y, k, v)
        x = x + self.cross(self.n2(x), mk, mv, mmask)
        return x + self.ff(self.n3(x)), (k, v)


class Reader(nn.Module):
    def __init__(self, cin=17, d=384, enc=6, dec=3, heads=6, ff=1536,
                 drop=0.1, max_len=448, stem=64, n_vocab=None):
        super().__init__()
        n_vocab = n_vocab or len(VOCAB)
        self.cfg = dict(cin=cin, d=d, enc=enc, dec=dec, heads=heads, ff=ff,
                        drop=drop, max_len=max_len, stem=stem,
                        n_vocab=n_vocab)
        self.d = d
        self.stem = Stem(cin, d, stem)
        self.enc = nn.ModuleList(EncLayer(d, heads, ff, drop)
                                 for _ in range(enc))
        self.enc_norm = nn.LayerNorm(d)
        self.emb = nn.Embedding(n_vocab, d, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d)
        self.dec = nn.ModuleList(DecLayer(d, heads, ff, drop)
                                 for _ in range(dec))
        self.dec_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, n_vocab)
        self.drop = nn.Dropout(drop)

    def encode(self, x, widths):
        """x [B, C, 128, W] in 0..1, widths = strip widths in px.
        Returns memory [B, S, d] and its attention mask [B, 1, 1, S]."""
        m = self.stem(x)
        s = m.shape[1]
        m = m + sinus(s, self.d, m.device)[None].to(m.dtype)
        n = torch.div(widths + DOWN - 1, DOWN, rounding_mode="floor")
        mask = (torch.arange(s, device=m.device)[None, :] < n[:, None])
        mask = mask[:, None, None, :]
        m = self.drop(m)
        for l in self.enc:
            m = l(m, mask)
        return self.enc_norm(m), mask

    def forward(self, x, widths, tgt):
        """Teacher forcing: tgt [B, T] (starts with <bos>) -> logits."""
        mem, mmask = self.encode(x, widths)
        t = tgt.shape[1]
        y = self.emb(tgt) * math.sqrt(self.d) + \
            self.pos(torch.arange(t, device=tgt.device))[None]
        y = self.drop(y)
        causal = torch.ones(t, t, dtype=torch.bool,
                            device=tgt.device).tril()
        for l in self.dec:
            mk, mv = l.cross.kv(mem)
            y = l(y, causal, mk, mv, mmask)
        return self.out(self.dec_norm(y))

    @torch.no_grad()
    def decode(self, mem, mmask, prefix=None, max_len=None, stop=None,
               state=None, resume=None):
        """Greedy decoding of ONE staff (mem [1, S, d]) after an optional
        forced prefix of token ids (without <bos>).  Returns
        (ids, prob of each id, runner-up id, runner-up prob); forced tokens
        get their model probability too.  stop: token id that ends the
        decoding early (after it is produced beyond the prefix).
        state: a dict that receives what a later call needs to resume this
        decoding (cross keys/values, final self-attention caches, outputs).
        resume=(state, i): start at step i from that earlier decoding of the
        same mem, whose ids[:i] must agree with prefix; steps < i are taken
        from it, not recomputed. Same inputs, same shapes: the result is
        bit for bit that of a full decoding (N3, 2 Dec 2026)."""
        max_len = max_len or self.cfg["max_len"] - 1
        prefix = list(prefix or [])
        t0 = 0
        if resume is not None:
            old, t0 = resume
            n = len(old["ids"])
            # t0 == n continues a decoding that stopped at max_len (not at <eos>)
            assert 0 < t0 <= n and (t0 < n or old["ids"][-1] != EOS)
            assert old["ids"][:len(prefix[:t0])] == prefix[:t0]
            cross = old["cross"]
            # the caches of steps < t0: the final ones cut to length t0 (the
            # cache only ever grows by concatenation, so the values are equal)
            caches = [(k[:, :, :t0], v[:, :, :t0]) for k, v in old["caches"]]
            ids, ps = list(old["ids"][:t0]), list(old["p"][:t0])
            alt, altp = list(old["alt"][:t0]), list(old["altp"][:t0])
            tok = ids[-1]
        else:
            cross = [l.cross.kv(mem) for l in self.dec]
            caches = [None] * len(self.dec)
            ids, ps, alt, altp = [], [], [], []
            tok = BOS
        for t in range(t0, max_len):
            y = self.emb(torch.tensor([[tok]], device=mem.device)) * \
                math.sqrt(self.d) + self.pos.weight[t][None, None]
            for i, l in enumerate(self.dec):
                y, caches[i] = l.step(y, caches[i], cross[i][0],
                                      cross[i][1], mmask)
            p = torch.softmax(self.out(self.dec_norm(y))[0, 0].float(), -1)
            top = torch.topk(p, 2)
            if t < len(prefix):
                tok = prefix[t]
                second = int(top.indices[0]) if int(top.indices[0]) != tok \
                    else int(top.indices[1])
            else:
                tok, second = int(top.indices[0]), int(top.indices[1])
            ids.append(tok)
            ps.append(float(p[tok]))
            alt.append(second)
            altp.append(float(p[second]))
            if tok == EOS or (t >= len(prefix) and tok == stop):
                break
        if state is not None:
            state.update(cross=cross, caches=list(caches), ids=list(ids),
                         p=list(ps), alt=list(alt), altp=list(altp))
        return ids, ps, alt, altp

    @torch.no_grad()
    def nbest(self, mem, mmask, prefix=None, beam=4, max_len=None):
        """The `beam` most probable readings of ONE staff (mem [1, S, d])
        found by beam search after an optional forced prefix: a list of
        (ids, log probability of the whole reading, probability of each
        id), best first.  Log probabilities are not length-normalized: all
        readings describe the same strip.  Deterministic (ties are broken
        by torch.topk's order on the same device)."""
        max_len = max_len or self.cfg["max_len"] - 1
        prefix = list(prefix or [])
        cross1 = [l.cross.kv(mem) for l in self.dec]
        dev = mem.device
        toks = torch.full((1, 1), BOS, device=dev)      # [n, t+1]
        score = torch.zeros(1, device=dev)
        probs = torch.zeros(1, 0, device=dev)
        caches = [None] * len(self.dec)
        done = []
        for t in range(max_len):
            n = toks.shape[0]
            y = self.emb(toks[:, -1:]) * math.sqrt(self.d) + \
                self.pos.weight[t][None, None]
            for i, l in enumerate(self.dec):
                k, v = cross1[i]
                y, caches[i] = l.step(y, caches[i], k.expand(n, -1, -1, -1),
                                      v.expand(n, -1, -1, -1), mmask)
            lp = torch.log_softmax(self.out(self.dec_norm(y))[:, 0].float(),
                                   -1)
            if t < len(prefix):
                parent = torch.arange(n, device=dev)
                tok = torch.full((n,), prefix[t], device=dev)
                sc = score + lp[:, prefix[t]]
            else:
                tot = (score[:, None] + lp).reshape(-1)
                top = torch.topk(tot, min(beam, tot.numel()))
                parent = torch.div(top.indices, lp.shape[1],
                                   rounding_mode="floor")
                tok = top.indices % lp.shape[1]
                sc = top.values
            p_tok = lp[parent, tok].exp()
            toks = torch.cat([toks[parent], tok[:, None]], 1)
            probs = torch.cat([probs[parent], p_tok[:, None]], 1)
            caches = [(k.index_select(0, parent), v.index_select(0, parent))
                      for k, v in caches]
            score = sc
            fin = tok == EOS
            if t >= len(prefix) and bool(fin.any()):
                for j in torch.nonzero(fin)[:, 0].tolist():
                    done.append((toks[j, 1:].tolist(), float(score[j]),
                                 probs[j].tolist()))
                keep = ~fin
                toks, probs, score = toks[keep], probs[keep], score[keep]
                caches = [(k[keep], v[keep]) for k, v in caches]
            done.sort(key=lambda h: -h[1])
            del done[beam:]
            if toks.shape[0] == 0 or (len(done) >= beam and
                                      float(score.max()) < done[-1][1]):
                break
        if not done:                       # ran into max_len
            j = int(score.argmax())
            done = [(toks[j, 1:].tolist(), float(score[j]),
                     probs[j].tolist())]
        return done

    @torch.no_grad()
    def greedy_batch(self, x, widths, max_len=None, prefix=None):
        """Greedy decoding of a batch -> (ids [B, T], probs [B, T]).
        prefix [B, P]: forced first tokens (after <bos>)."""
        max_len = max_len or self.cfg["max_len"] - 1
        mem, mmask = self.encode(x, widths)
        b = x.shape[0]
        cross = [l.cross.kv(mem) for l in self.dec]
        caches = [None] * len(self.dec)
        tok = torch.full((b, 1), BOS, device=x.device)
        done = torch.zeros(b, dtype=torch.bool, device=x.device)
        ids, ps = [], []
        for t in range(max_len):
            y = self.emb(tok) * math.sqrt(self.d) + \
                self.pos.weight[t][None, None]
            for i, l in enumerate(self.dec):
                y, caches[i] = l.step(y, caches[i], cross[i][0],
                                      cross[i][1], mmask)
            p = torch.softmax(self.out(self.dec_norm(y))[:, 0].float(), -1)
            pm, tok1 = p.max(-1)
            if prefix is not None and t < prefix.shape[1]:
                tok1 = prefix[:, t]
                pm = p.gather(1, tok1[:, None])[:, 0]
            tok1 = torch.where(done, torch.full_like(tok1, PAD), tok1)
            ids.append(tok1)
            ps.append(pm)
            done |= tok1 == EOS
            tok = tok1[:, None]
            if bool(done.all()):
                break
        return torch.stack(ids, 1), torch.stack(ps, 1)


def load(path, device="cpu"):
    if not os.path.exists(path):
        sys.exit(f"reader weights not found: {path}\nThe shipped reader is not in git; "
                 "models/MODELS.json has its url and sha256 (README, section Models).")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ck["cfg"].setdefault("n_vocab", N_VOCAB_V1)        # the prototype
    m = Reader(**ck["cfg"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck


def strip_input(maps, grey, mode):
    """uint8 strip arrays -> float tensor [C, 128, W] for input mode
    maps | image | both (numpy in, torch out)."""
    import numpy as np
    parts = []
    if mode in ("maps", "both"):
        parts.append(maps.astype(np.float32) / 255)
    if mode in ("image", "both"):
        parts.append(1.0 - grey[None].astype(np.float32) / 255)
    return torch.from_numpy(np.concatenate(parts, 0))


if __name__ == "__main__":
    m = Reader()
    n = lambda mod: sum(p.numel() for p in mod.parameters()) / 1e6
    print("params %.1f M: stem %.1f, encoder %.1f, decoder %.1f"
          % (n(m), n(m.stem), n(m.enc), n(m.dec) + n(m.emb) + n(m.out)))
    x = torch.rand(2, 17, 128, 1200)
    w = torch.tensor([1200, 800])
    t = torch.randint(3, len(VOCAB), (2, 50))
    print(m(x, w, t).shape)
    m.eval()
    ids, ps = m.greedy_batch(x, w, max_len=12)
    mem, mm = m.encode(x[:1], w[:1])
    one = m.decode(mem, mm, max_len=12)
    print(ids[0].tolist(), one[0])
    for h in m.nbest(mem, mm, prefix=[TOK["ctx:3/8"]], beam=3, max_len=12):
        print(h[0], round(h[1], 3))
    old, _ck = (load(sys.argv[1]) if len(sys.argv) > 1 else (None, None))
    if old is not None:
        print("loaded", sys.argv[1], old.cfg)
