# Why an LLM pauses before its first word

A chatbot waits for a moment, then writes its answer quickly. This project is a small calculator that estimates both times for a large model on two H100 GPUs, and shows what limits the GPU in each case. **Everything here is calculated. Nothing was timed on a real GPU.**

## What the code does

1. Counts the math needed to read a 4,000-token prompt and to write one answer token.
2. Draws a chart showing whether the GPU is limited by its math speed or its memory speed.
3. Turns those counts into seconds and milliseconds.
4. Tests how much the answer depends on the model and on the assumed GPU speed.
5. Adds back two things the simple estimate leaves out: the KV cache and many users at once.

## Blog post

[Why Does an LLM Take So Long to Say the First Word, Then Answer Almost Instantly?](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/llm-first-word-latency/)

## Words used here

| Word | Meaning |
|---|---|
| Token | A piece of text, often a word or part of a word |
| Prefill | The model reading your whole prompt |
| Decode | The model writing its answer, one token at a time |
| TTFT | Time to first token: the wait before the answer starts |
| TPOT | Time per output token: the average gap between answer tokens |
| FLOP | One multiply or one add |
| Arithmetic intensity | How much math is done for each byte read from memory |
| Ridge point | The intensity at which math speed becomes the limit, not memory speed |
| KV cache | Saved results for earlier tokens, so they aren't worked out again |
| FP16 | A number format that takes 2 bytes |
| 70B | A model with 70 billion weights |

## How it works

![Prefill uses one weight matrix for many tokens; decode uses it for one](results/gemm-vs-gemv.png)

*Prefill is on the left (blue) and decode is on the right (orange). Both load the same weights W from GPU memory. Prefill uses W for all 4,000 prompt tokens, so it does a lot of math per byte loaded. Decode uses W for one token, so it mostly waits for memory. This is an illustration, not measured data.*

![Prefill fills a triangle at once, then decode adds one row at a time](results/causal-triangle.gif)

*Each square shows how much one token (row) looks at another (column). The squares marked "masked" stay empty, because a token can't look ahead. Prefill fills the blue triangle in one go, then decode adds one orange row per token. This is an illustration with 8 prompt tokens.*

![Decode adds one row to the KV cache at each step](results/kv-cache-growing.gif)

*Blue rows come from the prompt and orange rows come from new tokens. At each step one row is added to the K cache and one to the V cache, and the new token's query q_t moves down the K rows. The yellow bars show how much each saved row counts. The output o_t appears on the right for about 0.2 seconds. This is an illustration with made-up weights.*

## What each part of the code does

### Part 1: Setup

This lists every assumption in one place: the GPU's speed and memory, the prompt length, and the shapes of three Llama-style models.

### Part 2: Count the work

This counts the math in prefill and in one decode step. It also checks a common belief: that attention, whose cost grows with the square of the prompt length, is what makes prefill slow.

**Result:** attention costs only 3.7% as much as the linear layers at 4,000 tokens. It catches up at 106,812 tokens, or 53,406 if the code also computes the masked half.

### Part 3: Draw the roofline

This draws the GPU's speed limit and places both phases on it.

![Roofline chart with decode low on the slope and prefill on the flat part](results/roofline_prefill_vs_decode.png)

*Left to right is how much math is done per byte read, and bottom to top is the best possible speed. Both axes grow by 10 times per step. On the slope, memory is the limit. On the flat part, math speed is the limit. Decode for one user (orange) is far down the slope, and prefill (blue) is on the flat part. The line and dots are calculated, not measured.*

![A blue dot climbs the roofline as the prompt gets longer](results/roofline-slide.gif)

*This is the same chart in motion. The blue dot is prefill as the prompt grows from 1 to 4,000 tokens. It climbs the slope and reaches the flat part at about 295 tokens. The orange dot is decode for one user, which stays where it is. The positions are calculated.*

**Result:** the ridge point is 295 FLOP/byte. Decode does about 1 FLOP per byte, so it can use at most 0.34% of the GPU's peak math speed.

### Part 4: Estimate the times

This divides the work by the GPU's speed. Prefill is limited by math speed and decode by memory speed.

| What | Estimate |
|---|---|
| Wait before the first token (TTFT) | 0.56 s |
| Time per prompt token | 0.14 ms |
| Time per answer token (TPOT) | 20.9 ms |
| Answer tokens per second | 47.9 |
| One answer token compared with one prompt token | 149x the time |

### Part 5: What the 149x depends on

This repeats the estimate for three model sizes, and then for different guesses of how close the GPU gets to its peak speed.

**Result:** model size doesn't change the ratio: it is 149x for all three. The speed guess does change it:

| Share of peak speed reached | Ratio |
|---|---|
| 30% | 89x |
| 50% (close to the 500 TFLOP/s used above) | 148x |
| 70% | 207x |
| 100% | 295x |

### Part 6: Add the KV cache and many users

The simple estimate ignores the KV cache and assumes one user. This part adds both, with 4,000 tokens of context per user.

**Result:** the KV cache hardly matters for one user. With Llama-style sharing it is 0.9% of the size of the weights, and a step takes 21.1 ms. Without sharing it is 7.5%, and a step takes 22.5 ms. Decode stays at about 1 FLOP per byte either way.

With many users the cache matters a lot, because each user has a separate one:

| Users | FLOP per byte | Time per step | Cache size | Fits in the two GPUs? |
|---|---|---|---|---|
| 1 | 1.1 | 21.1 ms | 1.3 GB | yes |
| 8 | 8.0 | 22.5 ms | 10.5 GB | yes |
| 64 | 43.0 | 33.4 ms | 83.9 GB | no |
| 256 | 81.0 | 71.0 ms | 335.5 GB | no |

Only 20 GB is left after the weights, which is room for 15 users with prompts this long.

### Part 7: Hidden reasoning tokens

Some models write hidden "thinking" tokens before the answer. This adds their time to the wait.

![Timelines of a standard model and a reasoning model](results/ttft-timeline.png)

*The top row is a standard model and the bottom row is a reasoning model. Blue is prefill, the dashed grey box is hidden thinking, and orange is the visible answer. The times are calculated. The boxes are not drawn to scale, and the code does not estimate the queue.*

**Result:** 1,500 hidden tokens add 31.3 s, so the first visible word appears after 31.90 s.

## Limits

- Nothing was measured. Real times depend on the software, the GPUs and how busy the server is.
- The 149x uses an assumed speed of 500 TFLOP/s, about half of peak. Part 5 shows how much that guess matters.
- It also assumes two GPUs are exactly twice as fast as one, with no time lost passing data between them.
- Parts 4 and 5 ignore attention and the KV cache. Part 6 adds the KV cache to the time of a decode step.
- The 405B row uses 11 GPUs because that is the fewest that can hold the weights. Real systems may not split a model that way.
- Queueing, chunked prefill and prefix caching, which the post describes, are not calculated here.

## Files

| Path | What it is |
|---|---|
| `llm_first_word_latency.ipynb` | The notebook, already run |
| `llm_first_word_latency.py` | The same code as text |
| `results/` | The printed results, the chart, the animations and the diagrams |
| `checks/check_formulas_and_post_numbers.py` | Tests the formulas and the numbers in the post |
| `animations/` | Code and source files for the animations and diagrams |
| `requirements.txt` | The packages needed |

## Run it

It needs Python 3.11, and no GPU. The calculator takes a few seconds once the packages are installed.

```bash
pip install -r requirements.txt
jupyter notebook llm_first_word_latency.ipynb
python checks/check_formulas_and_post_numbers.py
```

The `.py` file has a `%pip` line that only works inside a notebook, so use the notebook to run the calculator.

To render an animation, you also need LaTeX:

```bash
manim render -qm animations/roofline_slide.py RooflineSlide
```
