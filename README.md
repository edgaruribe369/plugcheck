# plugcheck

> **Status, December 23, 2026: working draft, not peer reviewed.** Done: the proofs, two public rotated files, 27 public files whose word tables are rotated, a public dictionary, and 15 of 20 planned adapters. Of 26 marks written down before the runs, 11 are met, 10 are missed and 5 are open. Still open: a much used AWQ file with 8 billion weights. The missed marks are in Section 5 of the [paper](paper/plugcheck.pdf).

**Does your detector, steering vector or LoRA adapter still fit the compressed copy of its model?** Compares two model files, says what was rewritten, and rewrites the plug-in in the same way. No text, no labels, no GPU.

Some compression tools change a model before they round it. The answers stay the same, but the numbers inside don't:

* **SpinQuant, QuaRot:** all hidden states are *turned*. Probes, steering vectors, sparse autoencoders and adapters made for the original point in a direction that means nothing there.
* **AWQ, SmoothQuant:** the inputs of the matrices are *rescaled*. The inputs of adapters made for the original arrive out of balance. Hidden states stay as they were.

No benchmark and no comparison of answers can show this, because the answers really are the same. The two files show it in seconds.

## Example

```
pip install numpy
python plugcheck.py Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-0.5B-Instruct-AWQ
```

```
Qwen/Qwen2.5-0.5B-Instruct-AWQ
  against Qwen/Qwen2.5-0.5B-Instruct

  hidden states   same directions. The output table differs by 0.0%.
  matrix inputs   RESCALED behind 48 of 48 norms, by factors from 0.20 to 5.13 (median 0.71).
  inside block 12 neurons rescaled (0.58 to 1.78). What rounding left: 10.7%.

  detectors, steering vectors, dictionaries for hidden states:  fit (check the threshold again)
  LoRA adapters made for the original:                          DO NOT FIT. Use --adapter

  50 MB read
```

Only want a quick look? This needs no program, only the files that hold the word tables and the first norm:

```
python -c "import sys; from safetensors import safe_open as o
for k in 'embed_tokens', 'layers.0.input_layernorm':
  a, b = (o(f, 'pt').get_slice(f'model.{k}.weight')[:4096].float() for f in sys.argv[1:])
  print(k, (a - b).norm() / a.norm())" ORIGINAL.safetensors COPY.safetensors
```

First number about 1.4: the hidden states were turned. First number near 0 and second far from 0: the inputs of the matrices were rescaled, or the file is turned while it runs (then `config.json` names a rotation). Both near 0: none of the tools we know has rewritten the copy.

Rewrite an adapter, or rows of directions (detectors, steering vectors, dictionary rows):

```
python plugcheck.py ORIGINAL COPY --adapter MY_ADAPTER MY_ADAPTER_FOR_COPY
python plugcheck.py ORIGINAL COPY --directions probes.npy probes_for_copy.npy
```

`ORIGINAL` and `COPY` are folders with `.safetensors` files, or public models on the Hugging Face Hub as `OWNER/NAME`. From the Hub it only loads the pieces it needs. The new adapter has the same format, size and rank, so every server loads it as usual. `--back` goes the other way: an adapter that was trained on the compressed copy, wanted for the original.

## How it works

*Turned files.* If E is the word table of the original and E' that of the copy, then E' = E·Q apart from rounding, and Q is the orthogonal factor of Eᵀ·E' (one singular value decomposition). The usual tools use tables with entries ±1/√d. Then the signs are enough, and Q is exact.

*Rescaled files.* The factors are the old gains of each norm divided by the new ones. The factors of the neurons come from the rows of `up_proj`.

A detector w becomes Qᵀ·w. For adapters there's one small product per matrix. The paper in this repository has the proofs.

## Results

Small linear detectors for six harmless topics (health questions, program code, spam, bad film reviews, false statements about cities, Spanish), made on the original model. Share of the targets that they find with 1% false alarms, with the threshold set again on ordinary texts read by the copy. Guessing finds 1%.

| copy | detectors | in the original | in the copy, as they were | in the copy, rewritten |
|---|---|---|---|---|
| Qwen2.5 0.5B Instruct, our turned copy | 55 | 65.1% | 1.3% | 65.1% |
| Llama 3.2 1B Instruct, public 4-bit file made with SpinQuant | 62 | 63.7% | 1.7% | 55.9% |
| Llama 3.2 1B Instruct, an open copy of Meta's own SpinQuant file | 62 | 63.7% | 1.1% | 61.8% |

Our turned copies weren't rounded and answer exactly like the originals. The two public files are also rounded to 4 bits, and that is what the rewritten detectors still lose.

Ten public LoRA adapters for Qwen2.5 0.5B Instruct on AWQ:

* With AWQ's factors but without rounding, an adapter as trained misses its goal (the original with the adapter, measured by the KL distance of the answers) by 15% to 40% of what no adapter at all misses. Rewritten, it hits the goal.
* On the official 4-bit AWQ file the rounding of the file itself is the larger error. The rewritten adapters are closer to the goal for only 4 of 10. The effect of the adapter itself arrives better for 9 of 10. So don't expect much from the rewriting on small 4-bit AWQ files.
* Right answers of two adapters that sort bank messages, 400 messages each: 375 and 370 on the original; 368 and 360 on the AWQ file as trained, 370 and 362 rewritten; 3 and 71 on our turned copy as trained, 375 and 370 rewritten.

Five public LoRA adapters on a much used 4-bit AWQ file of Llama 3.2 3B Instruct (the harm was smaller than we had expected, and one mark was missed because of it):

* As trained, they keep 75% to 90% of their effect on the answers. None of them fails.
* Rewritten, all five come closer to what they do on the original: two of them by 54% and 31%, the others by 1% to 5%.

Every number behind the tables of the paper is in `results/`.

## How to repeat

```
python tests/test_plugcheck.py                                                          # no download, a few seconds
python plugcheck.py Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-0.5B-Instruct-AWQ           # 50 MB
```

The paper names all models, texts and settings. The marks that we wrote down before the runs are in `marks.md`, word for word, and Table 5 of the paper shows what came out, with every one that we missed.

## What it can't do

* It knows models with the tensor names of Llama, Mistral and Qwen2: a norm in front of every part, nothing after it. Gemma 2 and 3 and OLMo 2 are built differently.
* It reads fp16, bf16, fp32, AutoAWQ files (version GEMM), and 4-bit and FP8 files in the format compressed-tensors. No GGUF yet.
* Plain LoRA only: no DoRA, no extra saved modules, no adapters on the word tables.
* It repairs the rewriting, not the rounding. After any compression, set the threshold of a detector again on ordinary texts. It also can't repair a broken file: if only some of the weights were turned, it says so.
* A rotation that's applied while the model runs isn't in the weights, and plugcheck doesn't see it.
* Detectors were tested in models of up to 1.2 billion weights, adapters in models of up to 3 billion.

## What was known before

That a Llama-like model can be turned without changing its answers is known, and the compression tools rest on it. Others measured before us that probes survive plain rounding. We found no earlier report that detectors or adapters break in rewritten files, and no tool that repairs them. If you know one, please open an issue.

## Files

| | |
|---|---|
| `plugcheck.py` | the program, one file, numpy only |
| `tests/test_plugcheck.py` | 43 checks on a tiny model, a few seconds, no download |
| `marks.md` | what had to happen, written down before the runs |
| `results/` | every number behind the tables of the paper |
| `paper/plugcheck.pdf` | the paper |

## Who made this

Edgar Uribe, independent researcher. Part of [weight-lab](https://edgaruribe369.github.io/weight-lab/). The paper is a draft and hasn't been submitted. **Nobody outside has reviewed this yet**, so please try to break it, and open an issue when you do. The program is under the Apache License 2.0, texts and results under CC BY 4.0. How to cite: `CITATION.cff`.
