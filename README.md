# Predicting local LLM speed with fewer benchmarks

**Can a local coding assistant still generate 30 tokens per second after reading 12,288 tokens of code?**

We’re testing whether measurements at just **128** and **16,384 tokens** can predict generation speed in between. Then we ask a harder question. Can we predict the speed of a configuration we haven’t run on that laptop at all?

Our full experiment spans **5 laptops, 45 profiles and 1,215 planned runs**. We compare interpolation, a memory traffic model and regression to find the smallest measurement budget that preserves accuracy.

[Project specification (PDF, Serbian)](./Regresiona%20procena%20brzine%20lokalnih%20jezic%CC%8Ckih%20modela%20uz%20ogranic%CC%8Cen%20broj%20merenja%20-%20SV%2073-2025%20i%20SV%2080-2025.pdf) · [Experiment design](#two-ways-to-test-a-prediction) · [Numerical methods](#from-bytes-to-milliseconds) · [Try one benchmark](#try-one-benchmark) · [Team](#team)

> **Research in progress.** The experiment design is complete. Code, measurements and results will follow.

## Two ways to test a prediction

A **profile** combines a laptop, a model size and a quantization format (how the model stores its weights). For example, Qwen2.5-1.5B in `Q5_K_M` on a MacBook Air M5 is one of nine profiles on that laptop.

![Experiment design. A uses two, three or five training lengths with fixed validation and test lengths. B holds out the entire 1.5B Q5_K_M profile on one laptop.](./docs/evaluation.svg)

### A. Predict speed at an unseen context length

Our simplest curve connects neighboring measurements with straight lines. Can regression beat it? Each method gets the same number of training lengths (*k*) per profile. We always validate at **1,024** and **6,144** tokens and reserve **3,072** and **12,288** for testing.

| *k* | Training lengths (tokens) | Training conditions | With validation |
|:--|:--|--:|--:|
| 2 | 128 · 16,384 | 90 | 180 |
| 3 | 128 · 4,096 · 16,384 | 135 | 225 |
| 5 | 128 · 2,048 · 4,096 · 8,192 · 16,384 | 225 | 315 |

We pick the smallest *k* whose mean absolute percentage error (MAPE) on validation data is at most **1 percentage point worse** than the five-length baseline on average and at most **2 points worse** on any laptop.

If two lengths qualify, training and validation would need **180 conditions instead of 315**. We still plan to measure all 405 conditions to evaluate the trade-off. Actual time savings depend on which context lengths we skip.

### B. Predict speed for an unmeasured profile

We hold out all nine context lengths for one profile. Can file size, model metadata and measurements from the other eight profiles tell us how fast it will run?

We train on seven profiles and validate on the eighth, rotating through all eight choices. We refit the selected model on all eight, test on the hidden profile and repeat until every profile has been held out once. This tests new configurations **on known hardware**.

## From bytes to milliseconds

Each new token depends on the model weights and a **key–value (KV) cache** that stores information about earlier tokens. A smaller file doesn’t guarantee faster generation. Quantization also changes the work the hardware does to use those weights.

Let **S** be the GGUF file size in bytes, **D** the number of tokens already in context, and **a** the bytes of KV cache per token. We estimate the time per generated token on laptop *h* as

$$
\hat{t}_h(D) = o_h + p_h S + r_h\,aD
$$

The intercept captures fixed overhead. Separate slopes let a byte of model weights and a byte of cached context have different costs.

| Method | What it tests | Tasks |
|:--|:--|:--|
| Profile median | How far can a single constant prediction get us? | A |
| Piecewise linear interpolation | Are neighboring measurements enough? | A |
| Memory traffic estimate | Can one coefficient explain both costs in `c × (S + aD)`? | A, B |
| Multiple linear regression | Do separate slopes for the model and cache improve accuracy? | A, B |
| Regression with quantization effects | Do two [Helmert contrasts](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.helmert.html) capture differences between the three formats? | A, B |
| Ridge regression | Does shrinking those two effects improve predictions on held-out data? | A, B |

The memory traffic estimate adapts the approach of [Qiu et al.](https://arxiv.org/abs/2609.14864) to dense Qwen models. We fit `c` separately for each laptop and quantization using training data only.

To fit the regressions, we’ll implement **QR factorization with Householder reflections** from scratch and compare it with the normal equations and [SciPy’s least-squares solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lstsq.html).

<details>
<summary><strong>Why relative errors, and how do we check the fit?</strong></summary>

If a token takes 10 ms to generate, a 2 ms miss is a 20% error. At 100 ms per token, the same miss is only 2%. We minimize the sum of squared relative errors by dividing each training row and its target by the observed time. We also check how feature scaling changes the condition number.

For Ridge, we choose the penalty from `0.001`, `0.01`, `0.1` and `1` on validation data. We inspect residuals for curvature, changing variance and dependence. If we see curvature and have at least three training lengths, we also test a quadratic cache term, `(aD)²`.

</details>

## How we measure speed

We use [llama-bench](https://github.com/ggml-org/llama.cpp/blob/b13016/tools/llama-bench/README.md) to simulate a context of the chosen length with synthetic tokens, then time the next **64 decode steps**. Dividing the elapsed milliseconds by 64 gives **ms/token**. Model loading and prompt processing happen outside the [timed interval](https://github.com/ggml-org/llama.cpp/blob/b13016/tools/llama-bench/llama-bench.cpp#L2431-L2501).

| Experiment | Planned setup |
|:--|:--|
| Models | Qwen2.5-Instruct GGUF · [0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/main) · [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/main) · [3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/main) |
| Weight quantization | `Q4_K_M` · `Q5_K_M` · `Q6_K` |
| Metal | Apple MacBook Air M5 · Apple MacBook Pro M5 |
| CUDA | ASUS ROG Strix SCAR 18 G834JZ · Lenovo Legion 7 16ACHg6 · ASUS TUF Gaming A15 FA506NF-HN009 |
| Controls | 4 threads · batch size 128 · F16 KV cache · Flash Attention on · AC power |
| Scale | 45 profiles × 9 context lengths = **405 conditions** · 3 runs each = **1,215 planned runs** |

We randomize run order, use a fresh process for each trial and take the median time per token. We keep all repeats of a given condition in the same split. We select models using validation data and only then evaluate on the test set.

<details>
<summary><strong>Handling noisy or missing measurements</strong></summary>

If the coefficient of variation exceeds 5%, we run three more trials and take the median of all six. We retry a failed run once. A second failure excludes the profile with a recorded reason. We never interpolate missing measurements.

</details>

### Try one benchmark

Install [llama.cpp b13016](https://github.com/ggml-org/llama.cpp/releases/tag/b13016) with Metal or CUDA support and put `llama-bench` on your PATH. From the directory containing the [1.5B Q5_K_M file](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/main/qwen2.5-1.5b-instruct-q5_k_m.gguf), run a single trial at 4,096 tokens of context.

```bash
llama-bench -m ./qwen2.5-1.5b-instruct-q5_k_m.gguf \
  -p 0 -d 4096 -n 64 -t 4 -b 128 \
  -ctk f16 -ctv f16 -fa on -r 1 -o json
```

In the JSON result, `samples_ns[0]` gives the elapsed nanoseconds for the block. Divide it by `64 × 1,000,000` to get milliseconds per token for this trial.

## How we judge the predictions

- **Accuracy across laptops.** Our primary metric is MAPE on time per token. We also report MAE and RMSE in ms/token and compute R² separately for each laptop.
- **The 30 tokens/s threshold.** That target allows about **33.3 ms per token**. Using two or three training lengths, we predict the longest tested context that meets it and compare that choice with the measured one.
- **What drives the error.** We remove one feature at a time and measure the change in error. We also compare `Q4_K_M` with `Q6_K` at the same model size, context length and laptop.

We also compute percentage error separately for throughput (`tokens/s = 1,000 ÷ time in ms/token`). This lets us discuss results alongside Qiu et al., whose study held out entire model families.

## Team

Numerical Algorithms and Numerical Software · Faculty of Technical Sciences, University of Novi Sad

- **[Đorđe Žerajić](https://github.com/id1119)** — CUDA benchmarks, Householder QR, both linear regression models and residual analysis.
- **[Relja Bašić](https://github.com/reljabasic2007)** — Metal benchmarks, data processing, Ridge regression and reference models.

We share evaluation and analysis in Python using NumPy, SciPy, pandas and Matplotlib.
