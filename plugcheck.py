#!/usr/bin/env python3
"""plugcheck: does something that was made for a language model still fit a compressed copy of it?

Some tools rewrite a model before they round it. All answers stay the same, but the numbers inside don't:
  * the hidden states are TURNED (SpinQuant, QuaRot and relatives), or
  * the inputs of the matrices are RESCALED (AWQ, SmoothQuant).
Detectors (probes), steering vectors, dictionaries of sparse autoencoders and LoRA adapters that were made for the
original then read and write the wrong numbers, and no test of the answers shows it.

plugcheck compares the two model files, says what was rewritten, and rewrites the plug-in in the same way.
No text is read and the model never runs. Some files leave the rotation to the program that runs them. Then only their
settings show it: plugcheck reports this case, but cannot rewrite plug-ins for it.

  python plugcheck.py ORIGINAL COPY                                  what was rewritten?
  python plugcheck.py ORIGINAL COPY --directions IN.npy OUT.npy      rows = directions in the hidden states between the blocks
  python plugcheck.py ORIGINAL COPY --adapter IN_FOLDER OUT_FOLDER   a LoRA adapter (PEFT format)
  ... --back                                                         the other way: made on the copy, wanted for the original

ORIGINAL and COPY are folders with .safetensors files, or public models on the Hugging Face Hub (OWNER/NAME or OWNER/NAME@REVISION).
Exit code: 0 everything fits, 1 something does not fit, 2 not a (working) copy, 3 problem. Needs Python 3.9 and numpy. License: Apache 2.0."""
import argparse, json, os, re, shutil, struct, sys, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np

READ = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'mlp.gate_proj', 'mlp.up_proj']      # these read the hidden states (through a norm)
WRITE = ['self_attn.o_proj', 'mlp.down_proj']                                                            # these add to them
EMB, HEAD, LAST = 'model.embed_tokens.weight', 'lm_head.weight', 'model.norm.weight'
NORMS = {'self_attn': 'input_layernorm.weight', 'mlp': 'post_attention_layernorm.weight'}
TYPES = {'F64': '<f8', 'F32': '<f4', 'F16': '<f2', 'BF16': '<u2', 'I64': '<i8', 'I32': '<i4', 'I8': 'i1', 'U8': 'u1', 'F8_E4M3': 'u1'}
_e = np.arange(256); FP8 = (1 - 2. * (_e >> 7)) * np.where((_e >> 3) & 15, (1 + (_e & 7) / 8) * 2. ** (((_e >> 3) & 15) - 7), (_e & 7) / 8 * 2. ** -6)      # the 256 numbers of E4M3
FP4 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)              # the 16 numbers of E2M1


class Problem(Exception):
    pass


class Model:
    """The tensors of a model, read in the pieces that are needed."""

    def __init__(self, where):
        self.name = where; self.local = os.path.isdir(where); self.bytes = 0
        if not self.local and where.count('/') != 1:
            raise Problem(f'{where} is neither a folder nor OWNER/NAME')
        self.root = where if self.local else 'https://huggingface.co/{}/resolve/{}'.format(*(where.split('@') + ['main'])[:2])
        self.config = json.loads(self.get('config.json'))
        if self.local:
            files = sorted(f for f in os.listdir(where) if f.endswith('.safetensors'))
        else:
            try: files = sorted(set(json.loads(self.get('model.safetensors.index.json'))['weight_map'].values()))
            except urllib.error.HTTPError: files = ['model.safetensors']
        self.at = {}
        for f in files:
            n = struct.unpack('<Q', self.get(f, 0, 8))[0]
            for k, v in json.loads(self.get(f, 8, 8 + n)).items():
                if k != '__metadata__': self.at[k] = (f, 8 + n + v['data_offsets'][0], v['dtype'], v['shape'])
        if not any(k.startswith('model.layers.') for k in self.at):
            raise Problem(f'{where}: only models with Llama-like tensor names are supported')
        self.blocks = 1 + max(int(k.split('.')[2]) for k in self.at if k.startswith('model.layers.'))

    def get(self, file, a=None, b=None):
        if self.local:
            with open(os.path.join(self.root, file), 'rb') as f: f.seek(a or 0); x = f.read() if b is None else f.read(b - a)
        else:
            q = urllib.request.Request(f'{self.root}/{file}', headers={} if b is None else {'Range': f'bytes={a}-{b - 1}'})
            with urllib.request.urlopen(q, timeout=120) as r: x = r.read()
        self.bytes += len(x); return x

    def tensor(self, name, rows=None):
        """The tensor, or its first rows. Floats come as float32."""
        if name not in self.at: raise Problem(f'{self.name} has no tensor {name}. Only the tensor names of Llama, Mistral and Qwen2 are supported')
        file, start, kind, shape = self.at[name]
        if kind not in TYPES: raise Problem(f'{name} has the format {kind}, which plugcheck cannot read')
        shape = list(shape); shape[0] = min(shape[0], rows) if rows else shape[0]; t = np.dtype(TYPES[kind]); n = int(np.prod(shape))
        x = np.frombuffer(self.get(file, start, start + n * t.itemsize), t)
        if kind == 'BF16': x = (x.astype('<u4') << 16).view('<f4')
        if kind == 'F8_E4M3': x = FP8[x]
        return x.reshape(shape).astype(np.float32) if kind[0] in 'FB' else x.reshape(shape)

    def matrix(self, name):
        """The weights of a linear layer (out x in), with compressed formats expanded."""
        if name + '.weight' in self.at and self.at[name + '.weight'][2][0] in 'FB': w, s = self.tensor(name + '.weight'), name + '.weight_scale'; return w * self.tensor(s) if s in self.at else w          # FP8 files keep one scale per row
        nibbles = lambda x: np.stack([x.view(np.uint8) & 15, x.view(np.uint8) >> 4], -1).reshape(len(x), -1).astype(np.float32)
        if name + '.qweight' in self.at:                                                   # AutoAWQ, version GEMM: stored in x out, eight 4-bit numbers per integer in the order 0 2 4 6 1 3 5 7
            q = self.config['quantization_config']
            if q.get('quant_method') != 'awq' or str(q.get('version', '')).lower() != 'gemm': raise Problem(f'{name}: this packed format is not supported')
            def unpack(k): x = nibbles(self.tensor(k)).reshape(self.at[k][3][0], -1, 8); y = np.empty_like(x); y[:, :, [0, 2, 4, 6, 1, 3, 5, 7]] = x; return y.reshape(len(x), -1)
            w, z, s = unpack(name + '.qweight'), unpack(name + '.qzeros'), self.tensor(name + '.scales'); g = np.arange(len(w)) // (len(w) // len(s)); return ((w - z[g]) * s[g]).T.copy()
        if name + '.weight_packed' in self.at:                                             # compressed-tensors, 4 bits
            w = nibbles(self.tensor(name + '.weight_packed')); s = self.tensor(name + '.weight_scale'); z = name + '.weight_zero_point'; wide = name + '.weight_global_scale'
            if wide in self.at: w, s = FP4[w.astype(int)], s / self.tensor(wide)           # NVFP4: 4-bit floats
            else: w -= 8
            g = np.arange(w.shape[1]) // (w.shape[1] // s.shape[1]); return (w - (self.tensor(z).astype(np.float32)[:, g] if z in self.at else 0)) * s[:, g]
        raise Problem(f'{name}: no weights in a format that plugcheck can read')


def orthogonal(a):
    """The orthogonal matrix closest to a (polar factor)."""
    u, _, v = np.linalg.svd(a); return u @ v


def snap(q):
    """Rotations of the Hadamard kind only have entries +-1/sqrt(d). Then the signs give the exact matrix."""
    s = np.sign(q) / np.sqrt(len(q)); return s if np.abs(s @ s.T - np.eye(len(q))).max() < 1e-6 else q


def size(x): return float(np.linalg.norm(x))


def signs(x, y):
    """Many tools turn with a known matrix: the standard Hadamard matrix of some size, repeated along the diagonal, with or without random signs. Then a few rows are enough: for y close to x @ Q with
    Q = signs * known matrix, y @ known matrix (it is its own inverse) is x with some columns negated. Returns the error on rows that were not used, and Q."""
    def step(z, b): z = z.reshape(len(z), -1, 2, b); return (np.stack([z[:, :, 0] + z[:, :, 1], z[:, :, 0] - z[:, :, 1]], 2) / np.sqrt(2)).reshape(len(z), -1)      # from size b to size 2 b
    d = x.shape[1]; fit = np.arange(len(x)) % 4 != 0; tx, ty, b, best = x, y, 1, 9.
    while d % (2 * b) == 0:
        tx, ty, b = step(tx, b), step(ty, b), 2 * b
        for p, q, front in ((x, ty, True), (tx, y, False)):                               # signs in front of the rows, or behind the columns
            e = np.where((p[fit] * q[fit]).sum(0) < 0, -1., 1.); rest = size((p * e - q)[~fit]) / (size(q[~fit]) or 1.); best = min(best, rest)
            if rest < .05:
                h = np.ones((1, 1))
                while len(h) < b: h = np.block([[h, h], [h, -h]])
                return rest, np.kron(np.eye(d // b), h / np.sqrt(b)) * (e[:, None] if front else e)
    return best, None


def over(x, y):
    """x / y, and 0 where y is 0: a gain that is 0 in the copy silences its channel, and nothing can bring it back."""
    return np.divide(x, y, out=np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y))), where=np.asarray(y) != 0)


def at_run_time(config):
    """Rotations that a file leaves to the program (compressed-tensors, transform_config): names of those that turn the hidden states, and of those that turn the values of the heads."""
    groups = ((config.get('quantization_config') or {}).get('transform_config') or {}).get('config_groups') or {}
    hits = lambda x, place, name: x.get('location') == place and any(re.match(t[3:], name) if t.startswith('re:') else name.endswith(t) for t in x.get('targets', []))
    find = lambda *spots: [n for n, g in groups.items() if any(hits(x, *s) for x in g.get('apply', []) for s in spots)]; p = 'model.layers.0.self_attn.'
    states = find(('output', 'model.embed_tokens')); return states, [n for n in find(('output', p + 'v_proj'), ('input', p + 'o_proj')) if n not in states]


def rowfactors(full, copy):
    """copy is close to full with every row divided by a factor: the factors."""
    return (full * full).sum(1) / np.where((c := (full * copy).sum(1)) == 0, 1, c)


class Rewriting:
    """What was done to the copy, apart from rounding. States of the copy = states of the original @ Q; inputs of the matrices behind a norm = inputs in the original / s."""

    def __init__(self, a, b, rows=None):
        self.a, self.b = a, b; d = a.config['hidden_size']; rows = rows or 8 * d; g = a.tensor(LAST).astype(np.float64)
        if b.config.get('hidden_size') != d or a.blocks != b.blocks: raise Problem('the two models have different shapes')
        for n, turn in ((min(rows, 1024), False), (rows, True)):                           # a few rows are enough to see that nothing was turned
            e0 = a.tensor(EMB, n).astype(np.float64); u0 = a.tensor(HEAD, n).astype(np.float64) if HEAD in a.at else e0; tries = []
            # the output table first: tools fold the last gains into it, and some take each row's mean off the input table
            if HEAD in b.at: u1 = b.tensor(HEAD, n).astype(np.float64); tries += [('output table with the last gains folded in', u0 * g, u1), ('output table', u0, u1)]
            if EMB in b.at: e1 = b.tensor(EMB, n).astype(np.float64); tries += [('input table', e0, e1), ('input table without the mean of each row', e0 - e0.mean(1, keepdims=True), e1)]
            self.tables = [(t, *(self.compare(x, y) if turn else (size(y - x) / (size(y) or 1.),) * 2 + (None, 0))) for t, x, y in tries]; best = min(self.tables, key=lambda t: min(t[1], t[2])); self.where, self.asis, self.after = best[0], best[1], best[2]
            if self.asis < .25: break
            known = min(((*signs(x, y), t, now) for (t, x, y), (_, now, *_) in zip(tries, self.tables)), key=lambda k: k[0]) if not turn else (9., None)
            if known[1] is not None: self.after, Q, self.where, self.asis = known; best = (self.where, self.asis, self.after, Q, 0); break
        if self.asis > .25 and best[4] > 1: raise Problem(f'the {rows} rows that were read leave {best[4]} of {d} directions open. Try --rows {4 * rows}')       # one open direction is normal without the row means
        self.turned = self.after < .25 and self.asis > 2 * self.after; self.related = min(self.asis, self.after) < .25; self.Q = best[3] if self.turned else None; self.length = 1.
        if self.related and EMB in b.at:                                                   # the input table has to tell the same story, and it shows whether the states are longer
            z, c = min(((z, float((z * e1).sum() / (z * z).sum())) for x in (e0, e0 - e0.mean(1, keepdims=True)) for z in [x @ self.Q if self.turned else x]), key=lambda t: size(e1 - t[1] * t[0])); rest = size(e1 - c * z) / size(e1)
            if rest > .25: self.related, self.asis, self.after = False, rest, rest
            elif abs(c - 1) > .05: self.length = c
        self.run, self.runheads = at_run_time(b.config); self.cannot = f'the settings of the copy turn the hidden states while the model runs ({", ".join(self.run)})' if self.run else f'the settings of the copy turn the values of the heads while the model runs ({", ".join(self.runheads)})' if self.runheads else f'the hidden states of the copy are {self.length:.2f} times as long' if self.length != 1 else ''
        keys = [(i, n) for i in range(a.blocks) for n in NORMS.values()]
        with ThreadPoolExecutor(8) as pool: self.gains = dict(zip(keys, pool.map(lambda k: tuple(m.tensor('model.layers.{}.{}'.format(*k)) for m in (a, b)), keys)))
        self.s = {k: over(x, y) for k, (x, y) in self.gains.items()} if not self.turned else {}; self.silent = sum(int((y == 0).sum()) for x, y in self.gains.values())
        self.rescaled = [k for k, s in self.s.items() if np.abs(s[self.gains[k][1] != 0] - 1).max() > .01]; self.kept = {}; self.bad = bool(self.turned or self.rescaled or self.cannot); self.broken = False

    @staticmethod
    def compare(x, y):
        fit = np.arange(len(x)) % 4 != 0; u, s, v = np.linalg.svd(x[fit].T @ y[fit]); q = snap(u @ v); n = size(y[~fit]) or 1.      # every fourth row is only used for the check
        return size(y[~fit] - x[~fit]) / n, size(y[~fit] - x[~fit] @ q) / n, q, int((s < 1e-9 * s[0]).sum())

    def inside(self, i):
        """Factors between two matrices of block i: the neurons (up, down), and the values (v, o), where a rotation of every head is possible, too."""
        if i in self.kept: return self.kept[i]
        a, b, p = self.a, self.b, f'model.layers.{i}.'; v0, v1 = a.matrix(p + 'self_attn.v_proj'), b.matrix(p + 'self_attn.v_proj'); u0, u1 = a.matrix(p + 'mlp.up_proj'), b.matrix(p + 'mlp.up_proj'); R = None; plain = size(u1 - u0) / size(u1)
        v0, u0 = self.reads(i, 'self_attn', v0), self.reads(i, 'mlp', u0); h = a.config.get('head_dim') or a.config['hidden_size'] // a.config['num_attention_heads']
        if self.turned:
            R = snap(orthogonal(sum(v0[j:j + h].astype(np.float64) @ v1[j:j + h].T for j in range(0, len(v0), h)))); R = None if size(R - np.eye(h)) < .1 else R
            if R is not None: v0 = np.concatenate([R.T @ v0[j:j + h] for j in range(0, len(v0), h)])
        self.kept[i] = r = dict(R=R, h=h, plain=plain, values=rowfactors(v0, v1), neurons=rowfactors(u0, u1), rest=(size(v1 - v0 / rowfactors(v0, v1)[:, None]) / size(v1), size(u1 - u0 / rowfactors(u0, u1)[:, None]) / size(u1))); return r

    def reads(self, i, part, x):
        """x: rows that read the input of the matrices behind the norm of this part of block i, as in the original. Returns them for the copy."""
        n = NORMS[part]
        if not self.turned: return x * self.s[i, n]
        g0, g1 = self.gains[i, n]; return over((x * g0) @ self.Q.astype(np.float32), g1)                                   # the gains are folded into the matrices, usually g1 = 1

    def directions(self, w, back=False):
        """Detectors, steering vectors, dictionary rows for the hidden states between the blocks. back: made on the copy, wanted for the original."""
        if self.run or self.length != 1: raise Problem('cannot rewrite directions: ' + self.cannot)
        return w if not self.turned else w @ (self.Q.T if back else self.Q)

    def adapter(self, i, module, A, B, back=False):
        """LoRA factors A (r x in) and B (out x r) of one matrix, rewritten for the copy. back: made on the copy, wanted for the original."""
        if self.cannot: raise Problem('cannot rewrite adapters: ' + self.cannot)
        part, short = module.split('.'); f = self.inside(i) if short in ('v_proj', 'o_proj', 'up_proj', 'down_proj') else None; scale = over if back else (lambda x, y: x * y)
        R = None if f is None or f['R'] is None else f['R'].T if back else f['R']; heads = lambda x: x if R is None else np.concatenate([x[:, j:j + f['h']] @ R for j in range(0, x.shape[1], f['h'])], 1)
        if short == 'o_proj': t = self.repeat(self.near1(f['values']), A.shape[1], f['h']); A = heads(A / t) if back else heads(A) * t
        if short == 'v_proj': t = self.near1(f['values'])[:, None]; B = heads((B * t).T).T if back else heads(B.T).T / t
        if short == 'up_proj': B = scale(B, 1 / self.near1(f['neurons'])[:, None])
        if short == 'down_proj': A = scale(A, self.near1(f['neurons']))
        if module in WRITE: B = B if not self.turned else (self.Q if back else self.Q.T) @ B
        elif not self.turned: A = scale(A, self.s[i, NORMS[part]])
        else: g0, g1 = self.gains[i, NORMS[part]]; A = over((A * g1) @ self.Q.T, g0) if back else over((A * g0) @ self.Q, g1)      # the gains are folded into the matrices, usually g1 = 1
        return A, B

    @staticmethod
    def near1(x): return np.ones_like(x) if np.abs(np.median(x) - 1) < .02 and np.quantile(np.abs(x - 1), .9) < .1 else x      # only rounding noise: no factor

    def repeat(self, x, n, h):
        """Models that share values between heads: every head of o sees the values of its group."""
        k = n // len(x); return x if k == 1 else np.repeat(x.reshape(-1, h), k, 0).reshape(-1)

    def report(self, deep=True):
        a, b = self.a, self.b; say = [f'{b.name}\n  against {a.name}']; pc = lambda x: f'{100 * x:.1f}%'
        if not self.related: return '\n'.join(say + ['', f'  NOT A COPY: the word tables differ by {pc(min(self.asis, self.after))} even after the best rotation.'])
        if self.run: say += ['', f'  hidden states   TURNED AT RUN TIME. The settings of the copy name a rotation of the hidden states ({", ".join(self.run)}) that the program applies while the model runs. The weights do not show it.']
        elif self.length != 1: say += ['', f'  hidden states   {self.length:.2f} TIMES AS LONG as in the original.']
        else: say += ['', '  hidden states   ' + (f'TURNED. The {self.where} differs by {pc(self.asis)} as it is, and by {pc(self.after)} after turning it.' if self.turned else f'same directions. The {self.where} differs by {pc(self.asis)}.')]
        if self.turned: say += ['  matrix inputs   the gains of the norms are ' + ('folded into the matrices.' if all(np.abs(y - 1).max() < 1e-3 for _, y in self.gains.values()) else 'changed, too.')]
        elif self.rescaled: s = np.concatenate([self.s[k] for k in self.rescaled]); say += [f'  matrix inputs   RESCALED behind {len(self.rescaled)} of {len(self.s)} norms, by factors from {s.min():.2f} to {s.max():.2f} (median {np.median(s):.2f}).']
        else: say += ['  matrix inputs   not rescaled.']
        if self.silent: say += [f'  gains           {self.silent} gain{"s are" if self.silent > 1 else " is"} 0 in the copy. What an adapter reads there is lost.']
        if self.runheads: say += [f'  values          TURNED AT RUN TIME in every head ({", ".join(self.runheads)}), as the settings of the copy say.']
        neurons = broken = False
        if deep:
            try:
                r = self.inside(self.a.blocks // 2); n, v = self.near1(r['neurons']), self.near1(r['values']); neurons = bool((n != 1).any() or (v != 1).any() or r['R'] is not None); broken = min(r['rest']) > .6
                say += [f'  inside block {self.a.blocks // 2:<2} ' + ('NOT TURNED, although the word tables are.' if self.turned and r['plain'] < .25 else 'the matrices do not match the original.')] if broken else [f'  inside block {self.a.blocks // 2:<2} ' + (f'neurons rescaled ({n.min():.2f} to {n.max():.2f})' if (n != 1).any() else 'neurons as they were') + (', values rescaled' if (v != 1).any() else '') + (', values of every head turned' if r['R'] is not None else '') + f'. What rounding left: {pc(r["rest"][1])}.']
            except Problem as e: say += [f'  inside a block  not checked ({e})']
        self.bad = bad = bool(self.turned or self.rescaled or neurons or self.cannot); self.broken = broken
        if broken: return '\n'.join(say + ['', '  THIS FILE CANNOT GIVE THE ANSWERS OF THE ORIGINAL. Nothing that was made for the original fits.'])
        say += ['', '  detectors, steering vectors, dictionaries for hidden states:  ' + ('DO NOT FIT, and plugcheck cannot rewrite them for this file' if self.run or self.length != 1 else 'DO NOT FIT. Use --directions' if self.turned else 'fit (check the threshold again)'), '  LoRA adapters made for the original:                          ' + ('DO NOT FIT, and plugcheck cannot rewrite them for this file' if self.cannot else 'DO NOT FIT. Use --adapter' if bad else 'fit')]
        return '\n'.join(say)


def write(path, tensors, meta=None):
    head = {'__metadata__': meta or {'format': 'pt'}}; at = 0; tensors = {k: np.ascontiguousarray(v, dtype='<f4') for k, v in tensors.items()}
    if not all(np.isfinite(v).all() for v in tensors.values()): raise Problem('the result holds numbers that are not finite. Nothing was written')
    for k, v in tensors.items(): head[k] = dict(dtype='F32', shape=list(v.shape), data_offsets=[at, at + v.nbytes]); at += v.nbytes
    h = json.dumps(head).encode(); h += b' ' * (-len(h) % 8)
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(h)) + h)
        for v in tensors.values(): f.write(v.tobytes())


def convert(r, folder, out, back=False):
    """Rewrites a LoRA adapter in the PEFT format. Returns the number of matrices."""
    c = json.load(open(os.path.join(folder, 'adapter_config.json')))
    if c.get('use_dora') or c.get('modules_to_save') or c.get('fan_in_fan_out'): raise Problem('only plain LoRA adapters are supported')
    x = Model.__new__(Model); x.local, x.root, x.bytes, x.at, x.name = True, folder, 0, {}, folder; f = 'adapter_model.safetensors'; n = struct.unpack('<Q', x.get(f, 0, 8))[0]
    for k, v in json.loads(x.get(f, 8, 8 + n)).items():
        if k != '__metadata__': x.at[k] = (f, 8 + n + v['data_offsets'][0], v['dtype'], v['shape'])
    new = {}; done = 0
    for k in x.at:
        if '.lora_A.' not in k: continue
        t = k[k.index('model.layers.') + 13:].split('.lora_A.')[0]; i, module = t.split('.', 1); kb = k.replace('.lora_A.', '.lora_B.')
        if module not in READ + WRITE: raise Problem(f'the adapter changes {module}, which is not supported')
        new[k], new[kb] = r.adapter(int(i), module, x.tensor(k), x.tensor(kb), back); done += 1
    if set(new) != set(x.at): raise Problem(f'the adapter has tensors that are not supported: {sorted(set(x.at) - set(new))[:3]}')
    os.makedirs(out, exist_ok=True); write(os.path.join(out, f), new); shutil.copy(os.path.join(folder, 'adapter_config.json'), out); return done


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('original'); p.add_argument('copy')
    p.add_argument('--directions', nargs=2, metavar=('IN', 'OUT')); p.add_argument('--adapter', nargs=2, metavar=('IN', 'OUT')); p.add_argument('--back', action='store_true', help='the plug-in was made on the copy and is wanted for the original'); p.add_argument('--rows', type=int, help='rows of the word tables to compare (default: 8 x hidden size)'); q = p.parse_args()
    try:
        r = Rewriting(Model(q.original), Model(q.copy), q.rows); print(r.report())
        if not r.related or r.broken: return 2
        if q.directions: w = np.load(q.directions[0]); np.save(q.directions[1], r.directions(w, q.back)); print(f'\n  wrote {q.directions[1]} ({"turned" if r.turned else "unchanged"})')
        if q.adapter: print(f'\n  wrote {q.adapter[1]} ({convert(r, *q.adapter, q.back)} matrices rewritten)')
        print(f'\n  {(r.a.bytes + r.b.bytes) / 1e6:.0f} MB read'); return int(r.bad)
    except (Problem, urllib.error.URLError, FileNotFoundError) as e: print('plugcheck:', e, file=sys.stderr); return 3


if __name__ == '__main__': sys.exit(main())
