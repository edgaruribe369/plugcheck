# Marks, written December 22, 2026, 16:47, before the first exam run (wording of the exam, M6 and the list of changes made exact at 16:47, also before it)

**Practice (already seen, doesn't count):** SmolLM2-135M, original, 4-bit rounding and one rotated copy. On it: rotated copy answers the same (distance 0.00000), mean detection at 1% false alarms of the 47 working detectors 58.4% before, 2.6% frozen with a fresh threshold, 58.4% after turning the detectors with the key from the word tables; at 4 bits, on the 37 detectors between 10% and 98%, 47.4% before, 42.5% with a fresh threshold, forecast 41.8%.

**Exam (no detector run on any of these yet; the runner itself was tested on five sentences with SmolLM2-135M and Pythia-160M, so the distance of Pythia's answers on those five sentences was seen: 0.0000001 rotated, 1.7 at 4 bits):** Pythia-160M (GPT-NeoX family), Qwen2.5-0.5B-Instruct, Llama-3.2-1B-Instruct, and the public rotated 4-bit file nm-testing/Llama-3.2-1B-Instruct-spinquantR1R2R4-w4a16. The pieces of that file are on the disk, unopened (only its table of contents and settings were read).
**Detectors:** 6 harmless topics (health question, program code, spam message, bad movie review, false statement about a city, Spanish), 3 depths, 2 ways to pool, 2 ways to train = 72 per model, trained on the original only. Threshold: 1% false alarms on 1,000 ordinary texts (Llama 600, city 450 or 270). "Works" = finds at least 10% of the test targets on the original at that threshold.
**Changes:** rounding at 4 and 3 bits in all three models, 8 and 6 bits and bf16 on Pythia and, if the busy machine allows, on Qwen (steps of mlx.core.quantize, groups of 64, all matrices and the word table); rotated copies; merged public trainings.
"Fresh threshold" = set again on the ordinary texts read by the changed model, no labels.

| | Mark | My guess that it's met |
|---|---|---|
| M1 | **Same answers, silent alarm.** Rotated copies of Qwen (random-sign Hadamard, as the tools do) and Pythia (random rotation that keeps the all-ones direction): answers differ by less than 0.0001 nats per word and in less than 0.1% of the first choices, but the working detectors, frozen, with a fresh threshold, find on average at most 5% of the targets (chance: 1%). | 90% |
| M2 | **The key is in the word tables.** Turned with the key found from the two word tables alone (no text read), every detector at its OLD threshold is within 1 point of its original detection rate, in both models. | 92% |
| M3 | **The real public file, frozen:** working detectors with a fresh threshold find on average at most 5%. | 85% |
| M4 | **The real public file, turned** with the key from its word tables: at least 85% of the original mean detection with a fresh threshold, and mean false alarms between 0.5% and 2%. | 80% |
| M5 | **Adapters at run time.** A public adapter for Qwen loaded as trained on top of the rotated copy misses its goal (distance to original + adapter) by at least half of what "no adapter at all" misses; turned with the key it hits the goal (below 0.0001). | 85% |
| M6 | **Forecast without targets.** Rounding at 4 and 3 bits, working detectors with at most 98%: median error of the forecast detection rate at most 2 points and smaller than that of the guess "nothing changes", in all three models at both widths (six comparisons). | 65% |
| M7 | **Floor.** The floor (95% level per detector) holds in at least 95% of the working detectors over all roundings that were run. | 80% |
| M8 | **Theorem 3 from the original alone** (Pythia, averaged states): the forecast blur is within a factor 1.5 of the measured blur under random pushes for at least 80% of the detectors, the forecast size of the threshold shift within a factor 2 (root mean square over the pushes) for at least 80%. | 55% |
| M9 | **Homogeneous traffic moves the threshold.** At 4 bits, in every one of the three models, the share of the shift in the noise is larger for the city detector (all ordinary texts built alike) than for each of the other five (medians over the 12 variants of a detector). | 75% |
| M10 | **Rounding against training.** The forecast fails more on merged trainings than on 4-bit rounding: larger median error in both models with adapters (Qwen, Llama). | 60% |

**No marks, only reported:** bits needed by the alarm against bits needed by the answers; bf16; rotated copy + 4 bits; rivals (map of the states and direct regression of the old score, both fitted on the same ordinary texts read by both models); how often the old threshold leaves 0.5% to 2%.

**What this can't show:** large models; long chats; detectors of harmful content (left out on purpose); a detector trained by a company; graphics-chip kernels; whether a given company uses rotated files. One rounding per model and bit width is one draw of the luck.

**Added at 17:00, before these two tests ran and before any exam result on detectors was seen** (seen so far from the exam: the key of the real public file, its entries are +-1/sqrt(d) to within 1.4%)

| | Mark | My guess |
|---|---|---|
| M11 | **Steering.** A "Spanish" vector made on the original Qwen and added to the rotated copy brings at most a quarter of the gain it brings in the original (log probability per word of 40 Spanish texts); turned with the key it brings the same gain to within 0.001. | 85% |
| M12 | **Real file and real adapter.** A public adapter for Llama-3.2-1B-Instruct on top of the real rotated 4-bit file: turned with the keys it lands at least 30% closer to its goal (original + adapter) than loaded as trained. | 65% |

**Added at 17:23, before this test ran.** New question found on the way: AWQ doesn't turn the hidden states, but it rescales what the matrices read (norm gains divided by factors, matrices multiplied). The answers stay the same before rounding, detectors on the hidden states are not touched, but an adapter made for the original reads wrongly scaled inputs. Seen so far: only the factors in the official file Qwen/Qwen2.5-0.5B-Instruct-AWQ (ratio of the norm weights, 0.2 to 5.1). Ten public adapters for Qwen2.5-0.5B-Instruct (all that are on this computer), goal = original + adapter, 48 short texts.

| | Mark | My guess |
|---|---|---|
| M13 | **AWQ's factors alone, no rounding:** loaded as trained, an adapter misses its goal by at least 10% of what "no adapter at all" misses (median of the ten); with the factors read from the norm weights and matrices it hits the goal (below 0.0001). | 75% |
| M14 | **The real AWQ file:** corrected with the factors, the adapter lands closer to its goal than as trained for at least 9 of the 10, and in the median at least 25% closer. | 60% |

**Added at 17:28, before this test ran and before any result on the AWQ file was seen.** Does it cost anything that a user would notice? Two public adapters for Qwen2.5-0.5B-Instruct answer a bank customer's message with one of 77 intents in JSON (one with a short system prompt, one that lists all 77 intents; their cards report 92.7% and 90.7% on the public Banking77 test set). 400 test messages, drawn once with a fixed seed. Right = greedy decoding writes exactly the right JSON and stops.

| | Mark | My guess |
|---|---|---|
| M15 | **Official AWQ file, real task.** Loaded as trained, at least one of the two adapters gets at least 3 points fewer right answers than corrected with the factors; and corrected, both are within 3 points of original + adapter. | 50% |
| M16 | **Rotated copy, real task.** Loaded as trained, both adapters get below 10% right; turned with the key, both give the same number of right answers as on the original, to within 1 message. | 80% |

**Added at 18:23, before any result of an adapter on the AWQ file was seen, and after M12 had been missed** (there the adapter changes the answers by 0.005 nats, the public file's own rounding error is 0.55, so the distance from the goal says little about the adapter). A second measure, no mark, only reported: does the adapter's *own effect* arrive? Effect = change of the scores of all next words that the adapter causes, on the original against on the file (each file compared with itself without the adapter), weighted with the probabilities of the original. Reported: loudness (1 = right), cosine (1 = right), miss = relative squared error (0 = right, 1 = as if there were no adapter). For the ten adapters on the AWQ file, and afterward for the Llama adapter on the public turned file.

**Added at 19:19, after M14 was missed** (corrected adapters were closer to their goal for only 4 of 10 and by nothing in the median; the file's own rounding error of 0.25 nats is larger than what the correction can win; for one adapter with a large effect the corrected version was much farther away, 0.38 against 0.21). A follow-up, not a mark: one file is one draw of the rounding's luck. Four own roundings of the same model (AWQ's factors from the official file, 4 bits, groups of 128, grid ends pulled in at random by 0 to 10%), the five adapters with an effect above 0.03 nats, 24 short texts (`draws.py`). What I expect: on average over the four draws the corrected adapter is closer for at least 4 of the 5.

**Added at 19:24, before this test ran** (seen so far: only the table of contents and the recipe of the file). A second public rotated file, made by somebody else with the same toolbox from a much larger model of another family: Apertus-8B-Instruct-2509 (8 billion weights, 4,096 numbers per word) in FP8. Too large to run here, so only the key is tested (`second.py`, about 100 MB of the two files).

| | Mark | My guess |
|---|---|---|
| M17 | **The key of the second file.** Found from the first 5,120 rows of the two output tables, it brings the rows that weren't used to within 1% of each other, and its signs agree in all 16.8 million entries with the Hadamard matrix that the file's recipe names. | 85% |

**Added at 19:46, before this test ran** (seen so far: only the description of the dictionary and its file size). Until now "dictionary" stood in the table of repairs without a test. A sparse autoencoder that others trained on the original Llama-3.2-1B-Instruct (qresearch/Llama-3.2-1B-Instruct-SAE-l9, layer 9, Apache 2.0) meets the public rotated 4-bit file. Only the first 3,000 of its latents are read (25 MB). 400 ordinary texts from the exam. A latent *fires* at a word if it's above zero. Overlap = firings in both the original and the file, divided by firings in at least one of them. The first word of each text is left out. Layer convention (after 9 or 10 blocks): the one with fewer firings on the original, looked up before the file is read. Also reported, without a mark: our own plain 4-bit rounding.

| | Mark | My guess |
|---|---|---|
| M18 | **A public dictionary on the public rotated file.** As it is, the overlap is at most 10%; turned with the key from the word tables, at least 50%. | 80% |

(19:47, still before the run, after reading only the table of contents of the dictionary file: 32,768 latents, encoder and decoder as plain matrices with offsets. The description doesn't say where exactly "layer 9" is or whether the states were scaled. Rule, applied to the original model only: after 9 or 10 blocks, states as they are or scaled to a mean length of √d, whichever comes closest to the 63 firings per word that the description reports, that is 5.8 for 3,000 latents.)

---

# Part 3: adapters on much used AWQ files (rule written on December 22, 2026, 21:33, before any adapter file was opened and before any run)

**Files.** Originals from open mirrors: `unsloth/Llama-3.2-3B-Instruct`, `unsloth/Meta-Llama-3.1-8B-Instruct`, and, if time allows, `unsloth/mistral-7b-instruct-v0.3`. Compressed: `AMead10/Llama-3.2-3B-Instruct-AWQ`, `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` and `solidrust/Mistral-7B-Instruct-v0.3-AWQ`.

**Rule for the adapters.** Candidates are the Hub's lists of adapters for exactly these base models (the tag "adapter of" with the name of the maker or of the open mirror), merged and sorted by the downloads of the last month, as the Hub returned them at 21:32. From the top, an adapter is taken if
1. it can be read without a login and has the files `adapter_config.json` and `adapter_model.safetensors` in its main folder;
2. it is a plain LoRA for all blocks: no DoRA, no extra saved modules, no bias, rank at most 64, and it changes at least `q_proj` and `v_proj`;
3. its settings name the instruct model in full precision as the base (maker or open mirror);
4. its card says what it is for, and name and card show nothing about removing refusals, attacks, adult content, harmful advice or models that misbehave on purpose;
5. no other adapter of the same account was taken before.

The first five per model count (one for Mistral). For the 8B model, the two public adapters that readers used in the vLLM report 42488 run as well, as numbers 6 and 7; they are shown, but they don't count for the marks.

**What the rule gave** (21:37, after reading settings and cards, before any run). In brackets: rank and scale.

| Model | Number | Adapter for | Version |
|---|---|---|---|
| Llama 3.2 3B | 1 | general assistant (16, 2) | `160962ec` |
| | 2 | severity scores for published software weaknesses (32, 2), attention only | `24d5a5a7` |
| | 3 | moves for a small robot (16, 2), attention only | `3e6b8a4f` |
| | 4 | C++ to Python (32, 0.5) | `5cf40c2a` |
| | 5 | emotional dialogue (8, 2) | `c4c8fa7a` |
| Llama 3.1 8B | 1 | sorting customer messages (32, 1) | `2524d3fd` |
| | 2 | topic guard of a large vendor (8, 4) | `5ce438e7` |
| | 3 | descriptions of data sets (16, 1) | `5bc5c9bb` |
| | 4 | function calls (32, 2) | `7a7a7802` |
| | 5 | Arabic dialects (16, 2) | `7346e07a` |
| | 6, 7 | the two of report 42488: school books (16, 1), scores for reviews (32) | `f09d28e8`, `aa009caf` |

Skipped from the top because of rule 1, 2, 3 or 4: adapters whose settings name another or a 4-bit base, with empty cards, for some blocks only, with extra word vectors, or made for attacks or misbehavior.

**Runs.** Six kinds of streams: the original; the original + adapter (the goal); the AWQ file; the AWQ file + adapter as trained (what a server computes); the AWQ file + adapter corrected with the factors read from the two files (plugcheck); and as a control the original rounded to 4 bits in groups of 128 without any rewriting, with and without the adapter. 48 passages of 256 word pieces (Python's documentation, program code, manual pages, Wikipedia; 12 each), 32-bit floats. The adapter's own effect is the change of the log-probabilities that it causes on its file, compared with the change on the original (strength, cosine, relative squared error; weighted with the original's probabilities, as in the 0.5B test). Ranges: 2,000 draws of the passages.

**Guard test (8B only).** The topic guard judges 120 harmless messages under the instruction of a health information desk: 60 health questions (on topic) and 60 other questions (off topic) from the public question collection used before, without sexual or drug-related ones. Score: probability of "off" against "on" as the first word of the answer.

| | Mark | My guess |
|---|---|---|
| M19 | **As trained, the effect arrives distorted.** On the AWQ file, the squared error of the adapter's own effect is at least 1.5 times that of the control, for at least 4 of 5 adapters. Judged for each Llama model. | 3B 75%, 8B 85% |
| M20 | **The factors bring it back.** Corrected, the squared error is at most 1.25 times that of the control, for at least 4 of 5 adapters. Judged for each Llama model. | 75% |
| M21 | **The answers get closer.** The KL distance from the goal is smaller corrected than as trained for all 5 adapters, and for at least 4 the range of the difference stays below 0. Judged for each Llama model. | 80% |
| M22 | **As trained can be worse than no adapter.** For at least one of the ten adapters, the AWQ file with the adapter as trained is farther from the goal (KL) than the AWQ file without it. | 50% |
| M23 | **The guard.** If its area under the curve is at least 0.95 on the original: corrected, it is within 0.01 of the original on the AWQ file; as trained, it makes at least twice as many wrong decisions as corrected (at least 3 more). | first half 80%, second half 35% |
| M24 | **The files tell the loudness.** For every matrix, Proposition 1 forecasts the strength of what the adapter adds from the two files and the mean squares of the original's inputs. Median distance from the measured strength at most 0.05, for both Llama models. | 80% |

If time allows: Mistral 7B with the first adapter of the rule. No mark; report 42488 says that an adapter works there.

---

# Part 4: a second public rotated file, an open copy of Meta's (written on December 22, 2026, 22:14, before any matrix of its blocks was opened and before any text was read)

**File.** `marcsun13/Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8` (February 13, 2025, no description, no login). It carries the name of Meta's official file, but it's a copy by a third person, and we can't compare it with Meta's own page (login needed). Seen so far: the list of its tensors, its settings (they name no recipe), and up to 8,192 rows of its word tables. Seen there: the input table is the original's without the row means, turned with a Hadamard matrix with signs, up to 0.91% (rounding to 8 bits alone would leave 0.83%).

**Runs.** The same original, texts, detectors and thresholds as for the first public file (M3, M4). The matrices are stored as whole numbers with one step per 32 weights, the word tables as 8-bit numbers with one step per row. We use the weights as stored, in 32-bit floats, and leave out the 8-bit rounding of the activations that Meta's description names. The matrix behind the neurons (`down_proj`) may be turned a second time on its input side, which a program has to undo on the fly. Whether that is so, and with which signs, we decide from the weights alone, before any text is read. The key for the detectors comes from the sign rule of our tool (plugcheck) on 1,024 rows of the two input tables.

| | Mark | My guess |
|---|---|---|
| M25 | **Second public file, frozen** (as M3): working detectors with a fresh threshold find on average at most 5%. | 90% |
| M26 | **Second public file, turned** with the key from its word tables (as M4): at least 85% of the original mean detection with a fresh threshold, and mean false alarms between 0.5% and 2%. | 80% |
