# Tutorial 3: Does an LLM Keep Its Preference Alignment on a CIM Chip? (Alignment and HARD-DPO)

An instruction-tuned language model has learned to prefer good answers over bad ones. In this tutorial you put such a model on a simulated RRAM chip and measure how often the chip silently reverses one of its preferences. Then you train the model with HARD-DPO so that this stops happening. You work through the `alignment` module step by step: preference pairs, scoring, flip rate, training and deployment.

**You will learn to:**

* score a model's preferences on preference pairs with `PreferenceScorer`;
* put only the projection layers of an LLM on a chip (`target_modules`) and save memory (`low_memory`);
* measure the flip rate, on one chip and over many (`evaluate_flip_rate`);
* train a HARD-DPO expert and deploy it merged and clipped.

**Time:** about 10 minutes on an NVIDIA GPU (the outputs below come from an RTX A5500 with 24 GB); one to two hours on a laptop with 24 GB of memory.
**Paper:** HARD-DPO [16] (see the [bibliography](../bibliography.md)).
**Background:** [Concepts](../concepts.md) sections 5 and 6, and [tutorial 1](1_first_simulation.md).

## 1. Setup

```bash
pip install torch transformers datasets matplotlib
```

The model is Qwen2.5-0.5B-Instruct and the preference pairs come from UltraFeedback. Both are downloaded the first time (about 1.4 GB; keep 3 GB of disk free). Start Python in the `PyRRAM-Sim` folder:

```python
import sys
sys.path.insert(0, "src")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pytorchrram import PyRRAMSimulator
from alignment import (PreferenceScorer, load_ultrafeedback, preference_metrics,
                       evaluate_flip_rate, train_hard_dpo, HardDPOConfig)
import lora

device = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")
name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
llm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(device).eval()
for p in llm.parameters():
    p.requires_grad_(False)
print(f"{sum(p.numel() for p in llm.parameters()) / 1e6:.0f} M parameters")
```

```

494 M parameters
```

## 2. Preference pairs

A preference pair is a prompt with two answers, one of which people rated better. `load_ultrafeedback` returns `PreferencePair` objects with the fields `prompt`, `chosen` (the better answer) and `rejected`:

```python
pairs = load_ultrafeedback("test_prefs", n=100)
pair = pairs[3]
print("PROMPT:  ", pair.prompt[:300].replace("\n", " "))
print("CHOSEN:  ", pair.chosen[:300].replace("\n", " "))
print("REJECTED:", pair.rejected[:300].replace("\n", " "))
```

```
PROMPT:   Evaluate the extent to which web usability is affected by various design styles, including color scheme, typography, layout, and navigation. Provide specific examples and empirical evidence to support your analysis.
CHOSEN:   As an AI assistant, I can certainly help you evaluate the extent to which web usability is affected by various design styles, including color scheme, typography, layout, and navigation.  Firstly, let's establish that web usability refers to the ease with which users can navigate and interact with a
REJECTED: Web usability is highly dependent on various design styles, such as color scheme, typography, layout, and navigation. We have found in our research that certain color combination and contrasts can have an effect on how quickly users are able to find what they are looking for on a website (Cordova &
```

## 3. Which answer does the model prefer?

The model *prefers* the answer it finds more likely. `PreferenceScorer` puts prompt and answer into the model's chat template and computes the average log-likelihood of the answer's tokens,

```
l(y | x) = (1 / |y|) · Σ_t log p(y_t | x, y_<t)
```

The **margin** of a pair is `l(chosen) − l(rejected)`; a positive margin means the model prefers the better answer.

```python
scorer = PreferenceScorer(tok, max_length=1024, batch_size=8)
encoded = scorer.encode(pairs)
print(len(encoded), "pairs")
logp_chosen, logp_rejected = scorer.score(llm, encoded)
print("margins of the first five pairs:", (logp_chosen - logp_rejected)[:5])
print(f"prefers the better answer: {(logp_chosen > logp_rejected).float().mean():.2%}")
```

```
[PreferenceScorer] dropped 2 pairs whose prompt exceeds max_length
98 pairs
margins of the first five pairs: tensor([ 0.6959,  0.4962, -0.4906,  1.0162, -0.4931])
prefers the better answer: 54.08%
```

`max_length` truncates long pairs; the two pairs whose prompt alone is longer are dropped. The model agrees with the human raters on 54% of the pairs. This is its **preference accuracy**; small models are not much better than this on UltraFeedback, and it is not what this tutorial is about. What matters is whether the chip *changes* the preferences.

## 4. The same model on a chip

Only the seven projection layers of every transformer block (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, listed in `lora.DEFAULT_TARGET_MODULES`) go on the chip; the embeddings and the output layer stay digital. Two options save memory for an LLM:

* `copy_model=False`: the simulator uses `llm` itself as its digital model instead of a copy;
* `low_memory=True`: no per-cell state is stored; every operation is replayed layer by layer from random seeds, so memory stays at one layer's cells.

A **flip** is a preference tuple (x, y+, y−) whose ordering the chip reverses: the deployed model ranks the preferred response first (m > 0), but on the chip it does not (m_hw ≤ 0) [HARD-DPO, Eq. 16]. The reference is the same chip without any non-ideality: after `sim.reset_analog_model()`, the chip holds the deployed weights quantized to its 256 levels, with no programming error. A flip then counts only what the programming error changes. Program a chip with 0.8% programming error and compare:

```python
sim = PyRRAMSimulator(llm, G_min=1e-6, G_max=100e-6, n_levels=256, device=device,
                      target_modules=lora.DEFAULT_TARGET_MODULES, exclude_modules=("lm_head",),
                      copy_model=False, low_memory=True)

sim.reset_analog_model()                       # the same chip without non-idealities: the reference
clean = scorer.score(sim.analog_model, encoded)

torch.manual_seed(42)
sim.program(programming_error_params={"alpha_ind": 0.008})
chip = scorer.score(sim.analog_model, encoded)

m = preference_metrics(*clean, *chip)
print({k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()})
```

```
{'clean_acc': 53.061, 'hw_acc': 50.0, 'flip_rate': 15.385, 'n_pairs': 98, 'n_clean_correct': 52, 'n_flips': 8, 'mean_margin_clean': 0.217, 'mean_margin_hw': -0.022}
```

The chip has 0.8% programming error (σ = 0.008 · G_max per cell, tutorial 1, section 2). `preference_metrics` returns:

| Key | Meaning |
|---|---|
| `clean_acc`, `hw_acc` | Preference accuracy on the computer and on the chip |
| `n_clean_correct` | Pairs the model gets right on the computer |
| `n_flips`, `flip_rate` | How many of those the chip gets wrong, and their share in % |
| `mean_margin_clean`, `mean_margin_hw` | Average margin on the computer and on the chip |

Without programming error, the model orders 52 of the 98 pairs with the preferred answer first. With 0.8% programming error, 8 of them reverse: a flip rate of 15%. The preference accuracy drops only 3 points (53.1% → 50.0%), because the chip also reverses 5 pairs the other way. In total the programming error changed the model's judgement on 13 questions, and the average margin turned negative.

Which pairs flipped?

```python
clean_margin = clean[0] - clean[1]
chip_margin = chip[0] - chip[1]
flipped = ((clean_margin > 0) & (chip_margin <= 0)).nonzero().flatten()
print("flipped pairs:", flipped.tolist())
i = flipped[0].item()
print(f"pair {i}: margin {clean_margin[i]:+.4f} on the computer, {chip_margin[i]:+.4f} on the chip")
```

```
flipped pairs: [28, 35, 36, 39, 56, 70, 80, 85]
pair 28: margin +1.3192 on the computer, -4.1657 on the chip
```

On pair 28, the model clearly prefers the better answer without programming error (margin +1.32), and strongly prefers the worse one with it (−4.17). A programming error of less than 1% per cell moved this margin by 5.5.

## 5. The flip rate over many chips

One chip is one random draw. `evaluate_flip_rate` repeats section 4 for several chips and several programming errors `alphas`, and summarizes each as mean, standard deviation and 95% confidence interval:

```python
before = evaluate_flip_rate(sim, scorer, pairs, alphas=(0.0, 0.004, 0.008), n_chips=3)
for a in ("0.0", "0.004", "0.008"):
    r = before["per_alpha"][a]
    print(f"alpha {a:<6} flip rate {r['flip_rate']['mean']:5.2f}% +- {r['flip_rate']['ci95']:4.2f}   "
          f"chip accuracy {r['hw_acc']['mean']:5.2f}%")
```

```
[PreferenceScorer] dropped 2 pairs whose prompt exceeds max_length
alpha=0 chip 1/3: flip=0.00% clean=53.1% hw=53.1%
alpha=0 chip 2/3: flip=0.00% clean=53.1% hw=53.1%
alpha=0 chip 3/3: flip=0.00% clean=53.1% hw=53.1%
alpha=0.004 chip 1/3: flip=3.85% clean=53.1% hw=53.1%
alpha=0.004 chip 2/3: flip=7.69% clean=53.1% hw=50.0%
alpha=0.004 chip 3/3: flip=5.77% clean=53.1% hw=51.0%
alpha=0.008 chip 1/3: flip=15.38% clean=53.1% hw=50.0%
alpha=0.008 chip 2/3: flip=13.46% clean=53.1% hw=53.1%
alpha=0.008 chip 3/3: flip=15.38% clean=53.1% hw=54.1%
alpha 0.0    flip rate  0.00% +- 0.00   chip accuracy 53.06%
alpha 0.004  flip rate  5.77% +- 2.18   chip accuracy 51.36%
alpha 0.008  flip rate 14.74% +- 1.26   chip accuracy 52.38%
```

Without programming error (`alpha` 0) nothing flips: the chip is then its own reference. The flip rate grows with the error: 5.8% at 0.4%, and 15% at 0.8%, about one preference in seven. The `+-` is the 95% confidence interval over the three chips. The first chip at 0.8% is the chip of section 4 (15.38%): `evaluate_flip_rate` seeds chip k with 42 + k, so results are reproducible and every model is tested on the same chips.

`evaluate_flip_rate` also takes `stuck_at_params`, `relaxation_params` and `drift_params`, to test the preferences under the other non-idealities of tutorial 1. Its `reference` argument chooses what the flips are counted against: `"chip"` (the default, as in section 4) or `"ideal"`, the unquantized model, so that flips also include the rounding of the weights to 256 levels.

## 6. Train with HARD-DPO

HARD-DPO trains a LoRA expert with the DPO objective while simulated chip noise is applied to the weights on every forward pass. A clean-to-noisy consistency term (a KL divergence between the model without and with noise) keeps the noisy model's predictions close to the clean ones:

```
L = L_DPO(noisy model) + λ_KD · KL(p_clean || p_noisy)
```

The base model stays frozen and serves as the DPO reference, so no second copy of the model is needed. `HardDPOConfig` holds the paper's settings: log-normal weight noise with σ = 0.008 (matched to the chip's programming error), clipped at 3 standard deviations, rank 8, β = 0.1, λ_KD = 0.5. The paper trains for 1,000 steps with batches of 4; on a laptop, 100 steps with batches of 2 already show the effect:

```python
del sim                                  # free the chip's copy of the model
train_pairs = load_ultrafeedback("train_prefs", n=2000)
train_scorer = PreferenceScorer(tok, max_length=512, batch_size=2)
cfg = HardDPOConfig(steps=100, batch_size=2)
print(cfg)
history = train_hard_dpo(llm, train_scorer, train_pairs, cfg, gradient_checkpointing=True)
```

```
HardDPOConfig(sigma=0.008, clip_k=3.0, noise_target='merged', beta=0.1, lambda_kd=0.5, kd_tau=1.0, rank=8, lora_alpha=16, lr=5e-05, steps=100, batch_size=2, grad_clip=1.0, expert='dpo', logit_chunk=256, log_every=10, seed=42)
[PreferenceScorer] dropped 157 pairs whose prompt exceeds max_length
[HARD-DPO] step 10/100 loss=3.0804 dpo=0.7130 kd=4.7349
[HARD-DPO] step 20/100 loss=2.6401 dpo=0.7300 kd=3.8201
[HARD-DPO] step 30/100 loss=2.1581 dpo=0.7041 kd=2.9079
[HARD-DPO] step 40/100 loss=1.5096 dpo=0.6855 kd=1.6483
[HARD-DPO] step 50/100 loss=1.5371 dpo=0.7213 kd=1.6314
[HARD-DPO] step 60/100 loss=1.1966 dpo=0.6894 kd=1.0143
[HARD-DPO] step 70/100 loss=1.2791 dpo=0.7300 kd=1.0982
[HARD-DPO] step 80/100 loss=1.1973 dpo=0.7559 kd=0.8829
[HARD-DPO] step 90/100 loss=1.2346 dpo=0.7199 kd=1.0293
[HARD-DPO] step 100/100 loss=1.2325 dpo=0.7176 kd=1.0299
```

The training pairs come from the separate training split; with `max_length=512`, 157 of the 2,000 are too long and are dropped. The loss falls from 3.1 to about 1.2, and almost all of the drop is in the clean-to-noisy KL term (`kd`, from 4.7 to 1.0): the model learns to give the same predictions with and without the noise. The DPO term stays near 0.69 = ln 2, its value when the expert has not yet changed the preferences; 100 short steps make the preferences robust rather than different. `train_hard_dpo` adds the expert `"dpo"` to every projection layer (with `lora.add_lora`, as in tutorial 2), trains it, and leaves it switched on. `gradient_checkpointing=True` trades speed for memory. The loss history is returned for plotting.

## 7. Deploy and measure again

Deploy the expert **merged** (added to the weights before they are programmed, as MoF-LoRA does in tutorial 2) and **clipped**: `clip_sigma=3.0` cuts every weight tensor to ±3 standard deviations before mapping, so the rare very large weights no longer stretch the conductance range of all the others:

```python
print(lora.expert_names(llm), lora.active_names(llm))
lora.set_merge(llm, True)
sim = PyRRAMSimulator(llm, G_min=1e-6, G_max=100e-6, n_levels=256, device=device,
                      target_modules=lora.DEFAULT_TARGET_MODULES, exclude_modules=("lm_head",),
                      clip_sigma=3.0, copy_model=False, low_memory=True)
after = evaluate_flip_rate(sim, scorer, pairs, alphas=(0.0, 0.004, 0.008), n_chips=3)
for a in ("0.0", "0.004", "0.008"):
    r = after["per_alpha"][a]
    print(f"alpha {a:<6} flip rate {r['flip_rate']['mean']:5.2f}% +- {r['flip_rate']['ci95']:4.2f}   "
          f"chip accuracy {r['hw_acc']['mean']:5.2f}%")
```

```
['dpo'] ['dpo']
[PreferenceScorer] dropped 2 pairs whose prompt exceeds max_length
alpha=0 chip 1/3: flip=0.00% clean=53.1% hw=53.1%
alpha=0 chip 2/3: flip=0.00% clean=53.1% hw=53.1%
alpha=0 chip 3/3: flip=0.00% clean=53.1% hw=53.1%
alpha=0.004 chip 1/3: flip=1.92% clean=53.1% hw=59.2%
alpha=0.004 chip 2/3: flip=1.92% clean=53.1% hw=55.1%
alpha=0.004 chip 3/3: flip=1.92% clean=53.1% hw=56.1%
alpha=0.008 chip 1/3: flip=5.77% clean=53.1% hw=58.2%
alpha=0.008 chip 2/3: flip=1.92% clean=53.1% hw=55.1%
alpha=0.008 chip 3/3: flip=1.92% clean=53.1% hw=56.1%
alpha 0.0    flip rate  0.00% +- 0.00   chip accuracy 53.06%
alpha 0.004  flip rate  1.92% +- 0.00   chip accuracy 56.80%
alpha 0.008  flip rate  3.21% +- 2.51   chip accuracy 56.46%
```

Plot both:

```python
import matplotlib.pyplot as plt

for label, res in (("instruction-tuned model", before), ("after HARD-DPO", after)):
    xs = [100 * float(a) for a in res["per_alpha"]]
    ys = [r["flip_rate"]["mean"] for r in res["per_alpha"].values()]
    es = [r["flip_rate"]["ci95"] for r in res["per_alpha"].values()]
    plt.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=label)
plt.xlabel("programming error (% of G_max)")
plt.ylabel("flip rate (%)")
plt.legend()
plt.show()
```

![Flip rate with and without HARD-DPO](../figures/tutorial3_hard_dpo.png)

HARD-DPO cuts the flips at 0.8% programming error from 14.7% to 3.2%, and at 0.4% from 5.8% to 1.9%, while the preference accuracy on the chip rises from 52% to 56%. Without programming error, neither model has any flips. The preference ordering of the model now survives the chip.

To keep the expert, save it with `torch.save(lora.expert_state_dict(llm), "hard_dpo.pt")` and load it into a fresh model with `lora.add_lora(llm)` and `lora.load_expert_state_dict(llm, torch.load("hard_dpo.pt"))`.

## Summary

| Call | What it does |
|---|---|
| `load_ultrafeedback(split, n)` | Preference pairs |
| `PreferenceScorer(tok, max_length, batch_size)` | `encode(pairs)` and `score(model, encoded)`: log-likelihoods of chosen and rejected |
| `preference_metrics(*clean, *chip)` | Accuracy, flips and flip rate of one chip |
| `evaluate_flip_rate(sim, scorer, pairs, alphas, n_chips)` | The flip rate over many chips and error levels |
| `train_hard_dpo(llm, scorer, pairs, HardDPOConfig(...))` | Trains the HARD-DPO expert |
| `PyRRAMSimulator(..., target_modules, clip_sigma, low_memory)` | An LLM on a chip, with deployment clipping |

## Things to try

1. A harder chip: `alphas=(0.012, 0.016)`.
2. Is it the clipping or the training? Evaluate the original model with `clip_sigma=3.0` and no expert.
3. Train with the paper's settings: `HardDPOConfig()` (1000 steps, batches of 4) on `load_ultrafeedback("train_prefs", n=10000)`, about 35 minutes of training on the RTX A5500. Your paper's trained checkpoint gives 0.0% flips at all three error levels in this test.
4. A bigger model: `Qwen/Qwen2.5-1.5B-Instruct` (more memory; use a GPU).

The same steps as scripts: `python llm_main.py eval ...` and `python llm_main.py train-hard-dpo ...` (options: `--help`). The paper's exact evaluation protocol is in [Reproducing selected papers](../reproducing_the_papers.md#hard-dpo-tcad-2026).

**Next:** [Tutorial 4](4_llm_performance.md) puts the LLM on a chip with broken cells and drift, and rescues it with the experts of tutorial 2.
