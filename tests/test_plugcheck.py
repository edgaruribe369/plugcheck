"""Tests without a download, a few seconds: python tests/test_plugcheck.py
A tiny random language model (Llama-like, plain numpy) is rewritten the way compression tools do it. The answers have to stay the same,
detectors and adapters made for the original have to fail on the copy, and they have to work exactly after plugcheck rewrote them."""
import json, os, subprocess, sys, tempfile
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[k] = '1'      # tiny matrices: more threads only cost time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import plugcheck as pc

D, H, KV, F, L, V = 64, 4, 2, 96, 3, 1024; h = D // H; rng = np.random.default_rng(0); P = 'model.layers.{}.'.format
N1, N2 = 'input_layernorm.weight', 'post_attention_layernorm.weight'; MODS = pc.READ + pc.WRITE


def tiny():
    W = {pc.EMB: rng.normal(0, 1, (V, D)), pc.LAST: rng.uniform(.5, 2, D)}
    for i in range(L):
        W[P(i) + N1], W[P(i) + N2] = rng.uniform(.2, 2, D), rng.uniform(.2, 2, D)
        for m, s in zip(MODS, [(D, D), (KV * h, D), (KV * h, D), (F, D), (F, D), (D, D), (D, F)]): W[P(i) + m + '.weight'] = rng.normal(0, .12, s)
    return W


def forward(W, ids):
    """The model itself: root mean square norm, attention with shared keys and values and rotary positions, gated feed-forward part. Returns the hidden states after every block, and the answers."""
    norm = lambda x, g: x / np.sqrt((x * x).mean(-1, keepdims=True)) * g; T = len(ids); x = W[pc.EMB][ids]; out = []; f = np.arange(T)[:, None] / 10000 ** (np.arange(0, h, 2) / h); c, s = np.cos(np.c_[f, f]), np.sin(np.c_[f, f])
    turn = lambda q: q * c + np.concatenate([-q[..., h // 2:], q[..., :h // 2]], -1) * s
    for i in range(L):
        w = lambda m: W[P(i) + m + '.weight']; y = norm(x, W[P(i) + N1]); q, k, v = [(y @ w('self_attn.' + n).T).reshape(T, -1, h).transpose(1, 0, 2) for n in ('q_proj', 'k_proj', 'v_proj')]; k, v = np.repeat(k, H // KV, 0), np.repeat(v, H // KV, 0)
        a = turn(q) @ turn(k).transpose(0, 2, 1) / np.sqrt(h) + np.triu(np.full((T, T), -1e9), 1); a = np.exp(a - a.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True); x = x + (a @ v).transpose(1, 0, 2).reshape(T, D) @ w('self_attn.o_proj').T
        y = norm(x, W[P(i) + N2]); g = y @ w('mlp.gate_proj').T; x = x + (g / (1 + np.exp(-g)) * (y @ w('mlp.up_proj').T)) @ w('mlp.down_proj').T; out.append(x)
    return out, norm(x, W[pc.LAST]) @ W.get(pc.HEAD, W[pc.EMB]).T


def hadamard(n):
    M = np.ones((1, 1))
    while len(M) < n: M = np.block([[M, M], [M, -M]])
    return rng.choice([-1., 1.], n)[:, None] * M / np.sqrt(n)


def turned(W, Q, R=None):
    """What rotating tools write: turned states, gains folded into the matrices, a separate output table; and, with R, turned values in every head."""
    X = dict(W); X[pc.EMB] = W[pc.EMB] @ Q; X[pc.HEAD] = (W[pc.EMB] * W[pc.LAST]) @ Q; X[pc.LAST] = np.ones(D); R = np.eye(h) if R is None else R; many = lambda n: np.kron(np.eye(n), R)
    for i in range(L):
        for m in pc.READ: X[P(i) + m + '.weight'] = (W[P(i) + m + '.weight'] * W[P(i) + pc.NORMS[m.split('.')[0]]]) @ Q
        for m in pc.WRITE: X[P(i) + m + '.weight'] = Q.T @ W[P(i) + m + '.weight']
        X[P(i) + 'self_attn.v_proj.weight'] = many(KV).T @ X[P(i) + 'self_attn.v_proj.weight']; X[P(i) + 'self_attn.o_proj.weight'] = X[P(i) + 'self_attn.o_proj.weight'] @ many(H); X[P(i) + N1] = X[P(i) + N2] = np.ones(D)
    return X


def rescaled(W, values=True):
    """What AWQ writes: every channel behind a norm gets a factor, every neuron gets one, and so do the values (where the tool allows it)."""
    X = dict(W); f = lambda n: np.exp(rng.normal(-.3, .4, n))
    for i in range(L):
        s, z, u, t = f(D), f(D), f(F), f(KV * h) if values else np.ones(KV * h); X[P(i) + N1], X[P(i) + N2] = W[P(i) + N1] / s, W[P(i) + N2] / z; w = lambda m: W[P(i) + m + '.weight']; tt = np.repeat(t.reshape(KV, h), H // KV, 0).reshape(-1)
        X.update({P(i) + 'self_attn.q_proj.weight': w('self_attn.q_proj') * s, P(i) + 'self_attn.k_proj.weight': w('self_attn.k_proj') * s, P(i) + 'self_attn.v_proj.weight': w('self_attn.v_proj') * s / t[:, None], P(i) + 'self_attn.o_proj.weight': w('self_attn.o_proj') * tt,
                  P(i) + 'mlp.gate_proj.weight': w('mlp.gate_proj') * z, P(i) + 'mlp.up_proj.weight': w('mlp.up_proj') * z / u[:, None], P(i) + 'mlp.down_proj.weight': w('mlp.down_proj') * u})
    return X


def save(root, name, W, extra=None, **config):
    p = os.path.join(root, name); os.makedirs(p); json.dump(dict(hidden_size=D, num_attention_heads=H, vocab_size=V, **config), open(p + '/config.json', 'w')); pc.write(p + '/model.safetensors', W)
    if extra:                                                                                           # packed matrices are integers: put them behind the floats
        import struct; f = p + '/model.safetensors'; raw = open(f, 'rb').read(); n = struct.unpack('<Q', raw[:8])[0]; head = json.loads(raw[8:8 + n]); body = raw[8 + n:]
        for k, (kind, x) in extra.items(): head[k] = dict(dtype=kind, shape=list(x.shape), data_offsets=[len(body), len(body) + x.nbytes]); body += x.tobytes()
        j = json.dumps(head).encode(); open(f, 'wb').write(struct.pack('<Q', len(j)) + j + body)
    return p


def awq(W):
    """4 bits in the format of AutoAWQ (GEMM), groups of 32. Returns the floats that stay, the packed matrices, and what they mean."""
    keep, pack, mean = dict(W), {}, {}
    for i in range(L):
        for m in MODS:
            k = P(i) + m; w = keep.pop(k + '.weight').T; g = w.reshape(-1, 32, w.shape[1]); lo, hi = np.minimum(g.min(1), 0), np.maximum(g.max(1), 0); s = ((hi - lo) / 15).astype(np.float16); z = np.clip(np.round(-lo / s), 0, 15); q = np.clip(np.round(g / s[:, None] + z[:, None]), 0, 15)
            put = lambda x: (lambda y: (y[:, :, [0, 2, 4, 6, 1, 3, 5, 7]].astype(np.uint32) << (4 * np.arange(8, dtype=np.uint32))).sum(-1).astype(np.uint32).view(np.int32))(x.reshape(len(x), -1, 8))
            pack[k + '.qweight'], pack[k + '.qzeros'], pack[k + '.scales'] = ('I32', put(q.reshape(w.shape))), ('I32', put(z)), ('F16', s); mean[k] = ((q - z[:, None]) * s[:, None]).reshape(w.shape).T
    return keep, pack, mean


def packed(W):
    """4 bits in the format of compressed-tensors, symmetric, groups of 32."""
    keep, pack, mean = dict(W), {}, {}
    for i in range(L):
        for m in MODS:
            k = P(i) + m; w = keep.pop(k + '.weight'); g = w.reshape(len(w), -1, 32); s = (np.abs(g).max(-1) / 7.5).astype(np.float32); q = np.clip(np.round(g / s[..., None]), -8, 7); x = (q + 8).reshape(len(w), -1, 8).astype(np.uint32)
            pack[k + '.weight_packed'] = ('I32', (x << (4 * np.arange(8, dtype=np.uint32))).sum(-1).astype(np.uint32).view(np.int32)); pack[k + '.weight_scale'] = ('F32', s); mean[k] = (q * s[..., None]).reshape(w.shape)
    return keep, pack, mean


def fp8(W):
    """8-bit floats (E4M3) with one scale per row, as in compressed-tensors."""
    keep, pack, mean = dict(W), {}, {}
    for i in range(L):
        for m in MODS: k = P(i) + m; w = keep.pop(k + '.weight'); s = (np.abs(w).max(1, keepdims=True) / 448).astype(np.float32); q = np.concatenate([np.abs((x / y)[:, None] - np.where(np.arange(256) & 127 == 127, 1e9, pc.FP8)).argmin(1)[None] for x, y in zip(w, s)]).astype(np.uint8); pack[k + '.weight'], pack[k + '.weight_scale'] = ('F8_E4M3', q), ('F32', s); mean[k] = pc.FP8[q] * s
    return keep, pack, mean


def nvfp4(W):
    """4-bit floats (E2M1) with one 8-bit float per group of 16 and one scale for the whole matrix, as in compressed-tensors."""
    keep, pack, mean = dict(W), {}, {}; good = np.where(np.arange(256) & 127 == 127, 1e9, np.where(np.arange(256) < 128, pc.FP8, 1e9))
    for i in range(L):
        for m in MODS:
            k = P(i) + m; w = keep.pop(k + '.weight'); g = w.reshape(len(w), -1, 16); top = np.maximum(np.abs(g).max(-1) / 6, 1e-6); G = np.float32(448 / top.max()); s = np.abs((top * G)[..., None] - good).argmin(-1).astype(np.uint8); u = pc.FP8[s] / G
            c = np.abs(np.divide(g, u[..., None], out=np.zeros_like(g), where=u[..., None] > 0)[..., None] - pc.FP4).argmin(-1).astype(np.uint8); mean[k] = (pc.FP4[c] * u[..., None]).reshape(w.shape); c = c.reshape(len(w), -1, 2)
            pack[k + '.weight_packed'], pack[k + '.weight_scale'], pack[k + '.weight_global_scale'] = ('U8', c[..., 0] | c[..., 1] << 4), ('F8_E4M3', s), ('F32', np.array([G], np.float32))
    return keep, pack, mean


def lora(root, r=4, scale=2.):
    """A random adapter on all seven matrices, as a PEFT folder."""
    p = os.path.join(root, 'adapter'); os.makedirs(p); X = {}
    for i in range(L):
        for m, (o, n) in zip(MODS, [(D, D), (KV * h, D), (KV * h, D), (F, D), (F, D), (D, D), (D, F)]): X[f'base_model.model.{P(i)}{m}.lora_A.weight'], X[f'base_model.model.{P(i)}{m}.lora_B.weight'] = rng.normal(0, .1, (r, n)), rng.normal(0, .1, (o, r))
    json.dump(dict(r=r, lora_alpha=r * scale), open(p + '/adapter_config.json', 'w')); pc.write(p + '/adapter_model.safetensors', X); return p, scale


def plug(W, folder, scale):
    """Weights with the adapter of a folder on top, as a server that loads both files computes them."""
    A = pc.Model.__new__(pc.Model); A.local, A.root, A.bytes = True, folder, 0; import struct; f = 'adapter_model.safetensors'; n = struct.unpack('<Q', A.get(f, 0, 8))[0]; A.at = {k: (f, 8 + n + v['data_offsets'][0], v['dtype'], v['shape']) for k, v in json.loads(A.get(f, 8, 8 + n)).items() if k != '__metadata__'}; X = dict(W)
    for k in A.at:
        if '.lora_A.' in k: t = k[k.index('model.layers'):].split('.lora_A.')[0] + '.weight'; X[t] = X[t] + scale * A.tensor(k.replace('_A.', '_B.')).astype(float) @ A.tensor(k).astype(float)
    return X


def main():
    ids = rng.integers(0, V, 40); W = tiny(); states, answers = forward(W, ids); gap = lambda x, y: float(np.abs(x - y).max() / np.abs(y).max()); done = 0
    def check(ok, what):
        nonlocal done; done += 1; print('ok    ' if ok else 'FAILED', what); assert ok, what
    with tempfile.TemporaryDirectory() as root:
        o = pc.Model(save(root, 'original', W)); ad, scale = lora(root); w = rng.normal(0, 1, (5, D)).astype(np.float32); goal = forward(plug(W, ad, scale), ids)[1]
        Q, R = hadamard(D), np.linalg.qr(rng.normal(size=(h, h)))[0]; copies = {'turned': turned(W, Q), 'turned, values of the heads, too': turned(W, Q, R), 'turned by any rotation': turned(W, np.linalg.qr(rng.normal(size=(D, D)))[0]), 'rescaled': rescaled(W, False), 'rescaled, values, too': rescaled(W)}
        for name, X in copies.items():
            s, a = forward(X, ids); check(gap(a, answers) < 1e-9, f'{name}: all answers stay the same ({gap(a, answers):.0e})')
            r = pc.Rewriting(o, pc.Model(save(root, name.replace(' ', '_'), X))); text = r.report(); t = 'turned' in name; check(r.turned == t and bool(r.rescaled) != t and ('TURNED' in text) == t and ('RESCALED' in text) != t, f'{name}: seen')
            as_is, fixed = gap(s[1] @ w.T, states[1] @ w.T), gap(s[1] @ r.directions(w).T, states[1] @ w.T); check((as_is > .5) == t and fixed < 1e-5, f'{name}: detector off by {as_is:.0%} as it is, by {fixed:.0e} after plugcheck')
            pc.convert(r, ad, root + '/new_' + name); as_is, fixed = gap(forward(plug(X, ad, scale), ids)[1], goal), gap(forward(plug(X, root + '/new_' + name, scale), ids)[1], goal); check(as_is > .05 and fixed < 1e-4, f'{name}: answers with an adapter off by {as_is:.0%} as it is, by {fixed:.0e} after plugcheck')
            made = forward(plug(X, ad, scale), ids)[1]; pc.convert(r, ad, root + '/back_' + name, back=True); as_is, fixed = gap(forward(plug(W, ad, scale), ids)[1], made), gap(forward(plug(W, root + '/back_' + name, scale), ids)[1], made); check(as_is > .05 and fixed < 1e-4 and gap(r.directions(r.directions(w), back=True), w) < 1e-5, f'{name}: an adapter made on the copy, moved to the original: off by {as_is:.0%} as it is, by {fixed:.0e} after plugcheck')
        for name, X, pack, conf in (('AWQ file', rescaled(W, False), awq, dict(quantization_config=dict(quant_method='awq', version='gemm', bits=4))), ('turned 4-bit file', turned(W, Q, R), packed, {}), ('turned FP8 file', turned(W, Q), fp8, {}), ('turned NVFP4 file', turned(W, Q, R), nvfp4, {}), ('4 bits, nothing else', W, packed, {})):
            keep, extra, mean = pack(X); m = pc.Model(save(root, name.replace(' ', '_').replace(',', ''), keep, extra, **conf)); check(max(gap(m.matrix(k), v) for k, v in mean.items()) < 1e-3, f'{name}: unpacked correctly'); r = pc.Rewriting(o, m); text = r.report()
            check(r.turned == ('turned' in name) and bool(r.rescaled) == ('AWQ' in name) and ('adapters made for the original:                          fit' in text) == ('nothing' in name), f'{name}: verdict')
            Y = {**keep, **{k + '.weight': v for k, v in mean.items()}}; pc.convert(r, ad, root + '/new_' + name); a, b = gap(forward(plug(Y, ad, scale), ids)[1], goal), gap(forward(plug(Y, root + '/new_' + name, scale), ids)[1], goal); check(b < (1.05 * a if 'nothing' in name else .7 * a), f'{name}: answers with an adapter off by {a:.0%} as it is, by {b:.0%} after plugcheck (rounding stays)')
        run = lambda *x: subprocess.run([sys.executable, os.path.join(os.path.dirname(HERE), 'plugcheck.py'), *x], capture_output=True, text=True); np.save(root + '/w.npy', w); c = run(root + '/original', root + '/turned', '--directions', root + '/w.npy', root + '/v.npy'); check(c.returncode == 1 and np.abs(np.load(root + '/v.npy') - w @ Q).max() < 1e-5, 'command line: turned file, detector written')
        half = turned(W, Q); half.update({k: W[k] for k in W if 'layers.' in k}); save(root, 'half', half); c = run(root + '/original', root + '/half'); check(c.returncode == 2 and 'NOT TURNED, although' in c.stdout and 'CANNOT GIVE' in c.stdout, 'command line: only the word tables were turned, the file is broken')
        E = W[pc.EMB].copy(); E[:300] = E[0]; X = {**W, pc.EMB: E}; Y = turned(X, np.linalg.qr(rng.normal(size=(D, D)))[0]); a, b = pc.Model(save(root, 'reserved', X)), pc.Model(save(root, 'reserved_turned', Y))      # the first 300 rows of the table are reserved words without content of their own
        try: pc.Rewriting(a, b, 320); few = ''
        except pc.Problem as e: few = str(e)
        check('directions open' in few and pc.Rewriting(a, b, 640).turned, f'too few useful rows in the word table: {few}')
        c = rng.integers(0, 2, D) * 2 - 1; plain = lambda n: np.abs(M := hadamard(n)) * np.sign(M * M[:, :1]); K = {'signs in front': c[:, None] * plain(D), 'signs behind': plain(D) * c, 'small blocks': np.kron(np.eye(D // 4), plain(4))}
        for name, q in K.items(): r = pc.Rewriting(a, pc.Model(save(root, 'known ' + name, turned(X, q))), 320); check(r.turned and np.linalg.norm(r.Q - q) < 1e-9, f'known matrix, {name}: exact from 320 rows, 299 of them the same')
        Z = {k: v.copy() for k, v in W.items()}; Z[P(1) + N1][5] = 1e-9; X = rescaled(Z, False); X[P(1) + N1][5] = 0.; c = run(save(root, 'tiny_gain', Z), save(root, 'zero_gain', X), '--adapter', ad, root + '/new_zero'); a, b = gap(forward(plug(X, ad, scale), ids)[1], (g := forward(plug(Z, ad, scale), ids)[1])), gap(forward(plug(X, root + '/new_zero', scale), ids)[1], g)      # a gain too small for 16 bits is 0 in the copy
        check(c.returncode == 1 and '1 gain is 0' in c.stdout and a > .05 and b < 1e-4, f'a gain of the copy is 0: answers with an adapter off by {a:.0%} as it is, by {b:.0e} after plugcheck'); r = pc.Rewriting(pc.Model(root + '/tiny_gain'), pc.Model(root + '/zero_gain')); check(all(np.isfinite(x).all() for m in MODS for back in (False, True) for x in r.adapter(1, m, np.ones((2, W[P(1) + m + '.weight'].shape[1])), np.ones((W[P(1) + m + '.weight'].shape[0], 2)), back)), 'a gain of the copy is 0: only finite numbers, in both directions')
        X = {**W, pc.HEAD: W[pc.EMB], pc.EMB: 2 * W[pc.EMB], **{P(i) + m + '.weight': 2 * W[P(i) + m + '.weight'] for i in range(L) for m in pc.WRITE}}; a = gap(forward(X, ids)[1], answers); c = run(root + '/original', save(root, 'longer', X)); check(a < 1e-9 and c.returncode == 1 and '2.00 TIMES AS LONG' in c.stdout, f'all hidden states twice as long: answers the same ({a:.0e}), seen')
        check(run(root + '/original', root + '/longer', '--directions', root + '/w.npy', root + '/no.npy').returncode == 3 and not os.path.exists(root + '/no.npy'), 'all hidden states twice as long: refuses to write a detector')
        group = lambda *spots: dict(type='hadamard', apply=[dict(location=p, targets=t, inverse=False) for p, t in spots]); conf = lambda **g: dict(quantization_config=dict(transform_config=dict(config_groups=g))); R1, R2 = group(('output', ['re:.*embed_tokens$', 're:.*o_proj$', 're:.*down_proj$']), ('input', ['re:.*q_proj$', 'lm_head'])), group(('output', ['re:.*v_proj$']), ('input', ['re:.*o_proj$']))
        c = run(root + '/original', save(root, 'online', W, **conf(R1=R1, R2=R2))); check(c.returncode == 1 and 'TURNED AT RUN TIME. The settings' in c.stdout and c.stdout.count('DO NOT FIT') == 2, 'the settings turn the hidden states at run time: seen'); check(run(root + '/original', root + '/online', '--adapter', ad, root + '/no').returncode == 3 and not os.path.exists(root + '/no'), 'the settings turn the hidden states at run time: refuses to write an adapter')
        c = run(root + '/original', save(root, 'online_values', W, **conf(R2=R2))); check(c.returncode == 1 and 'dictionaries for hidden states:  fit' in c.stdout and c.stdout.count('DO NOT FIT') == 1, 'the settings turn only the values of the heads: detectors fit, adapters do not')
        folded = group(('weight_output', ['re:.*embed_tokens$', 're:.*o_proj$']), ('weight_input', ['re:.*q_proj$'])); check(run(root + '/original', save(root, 'folded', W, **conf(R1=folded))).returncode == 0, 'settings that only tell what is already in the weights: no alarm')
        save(root, 'stranger', tiny()); check(run(root + '/original', root + '/stranger').returncode == 2, 'command line: another model is not a copy'); check(run(root + '/original', root + '/original').returncode == 0, 'command line: the same file'); check(run(root + '/original', root + '/nothing/here').returncode == 3, 'command line: missing folder')
    print(done, 'checks passed')


if __name__ == '__main__': main()
