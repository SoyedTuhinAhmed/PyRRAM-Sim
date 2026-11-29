# Tutorial 4: An LLM on a Faulty Chip, Rescued by Experts (HAT-FI)

This tutorial combines the previous two. The model is the LLM of [tutorial 3](3_llm_alignment.md); the chip now has everything of [tutorial 1](1_first_simulation.md): broken cells, programming error, drift and read noise. The protection is the expert bank of [tutorial 2](2_fault_tolerant_experts.md), trained on preference pairs, deployed as MoF-LoRA or selected by the chip itself (Sparse-MoF), as in the HAT-FI paper.

**You will learn to:**

* evaluate an LLM's preferences on a chip with every non-ideality at once;
* train the expert chain on an LLM with a preference (DPO) objective;
* let Sparse-MoF choose the experts per chip inside `evaluate_flip_rate`;
* compare MoF-LoRA and Sparse-MoF on a damaged and on a healthy chip.

**Time:** about 50 minutes on an NVIDIA GPU (the outputs below come from an RTX A5500 with 24 GB), most of it for training the four experts; several hours on a laptop.
**Papers:** HAT-FI [18] and MoF-LoRA [17] (see the [bibliography](../bibliography.md)).
**Before this:** [tutorial 2](2_fault_tolerant_experts.md) and [tutorial 3](3_llm_alignment.md).

## 1. Setup

As in tutorial 3:

```python
import sys
sys.path.insert(0, "src")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pytorchrram import PyRRAMSimulator
from alignment import (PreferenceScorer, load_ultrafeedback, evaluate_flip_rate,
                       dpo_expert_loss, batches, HardDPOConfig)
import lora
import mof

device = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")
name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
llm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(device).eval()
for p in llm.parameters():
    p.requires_grad_(False)
pairs = load_ultrafeedback("test_prefs", n=100)
scorer = PreferenceScorer(tok, max_length=1024, batch_size=8)
```

## 2. The faulty chip

One chip, used in every step:

```python
stuck = {"p_on": 0.015, "p_off": 0.015, "fault_seed": 7}   # 3% stuck cells
relax = {"alpha_ind": 0.0}
drift = {"relative_drift": 0.05}                           # 5% drift
prog_alpha = 0.004                                         # 0.4% programming error
read_alpha = 0.005                                         # 0.5% read noise


def make_chip(model):
    sim = PyRRAMSimulator(model, G_min=1e-6, G_max=100e-6, n_levels=256, device=device,
                          target_modules=lora.DEFAULT_TARGET_MODULES, exclude_modules=("lm_head",),
                          copy_model=False, low_memory=True)
    sim.set_read_noise(read_alpha)
    return sim


def report(res):
    r = res["per_alpha"][str(prog_alpha)]
    print(f"preference accuracy: computer {r['clean_acc']['mean']:.2f}%, chip {r['hw_acc']['mean']:.2f}%, "
          f"flip rate {r['flip_rate']['mean']:.2f}% +- {r['flip_rate']['ci95']:.2f}")
```

HAT-FI switches its stuck-cell expert on from 2% stuck cells, so 3% makes sure the chip's test sees them. `fault_seed=7` fixes which cells are broken. Measure the unprotected model on three such chips (same fault map, different programming error, drift and read noise). `evaluate_flip_rate` takes the other non-idealities as arguments; the read noise is set on the simulator:

```python
sim = make_chip(llm)
unprotected = evaluate_flip_rate(sim, scorer, pairs, alphas=(prog_alpha,), n_chips=3,
                                 stuck_at_params=stuck, relaxation_params=relax, drift_params=drift)
report(unprotected)
```

```
[PreferenceScorer] dropped 2 pairs whose prompt exceeds max_length
alpha=0.004 chip 1/3: flip=53.85% clean=53.1% hw=40.8%
alpha=0.004 chip 2/3: flip=50.00% clean=53.1% hw=54.1%
alpha=0.004 chip 3/3: flip=32.69% clean=53.1% hw=62.2%
preference accuracy: computer 53.06%, chip 52.38%, flip rate 45.51% +- 12.75
```

On this chip, 46% of the preference orderings flip, three times as many as with 0.8% programming error alone in tutorial 3 (15%). The three chips share the same broken cells but differ in programming error, drift and read noise, and their flip rates range from 33% to 54%. The average preference accuracy (52.4%) is close to that of the error-free chip (53.1%), and on the third chip it is even higher (62%): accuracy alone would hide that the chip changed almost half of the model's judgements.

## 3. Add the expert bank

As in tutorial 2, but now on the projection layers of the LLM. The simulator has to see the expert bank, so build a new one after `add_lora`, and inject the stuck cells that the `saf` expert will learn:

```python
del sim
adapted = lora.add_lora(llm, lora.DEFAULT_TARGET_MODULES)
print(len(adapted), "layers adapted")
sim = make_chip(llm)
counts = sim.apply_stuck_at_faults(**stuck)              # the chip whose faults the saf expert learns
print(f"stuck cells: {counts['rate_stuck_on'] + counts['rate_stuck_off']:.2%}")
print(mof.RECIPES["hat-fi-llm"])
```

```
168 layers adapted
stuck cells: 3.00%
{'rank': 64, 'lora_alpha': 128, 'prog': 0.06, 'drift': 0.03, 'p_saf': 0.02, 'read': 0.03, 'temp': 0.06, 'prog_target': 'effective'}
```

The `hat-fi-llm` recipe has the settings of HAT-FI for Llama-3.1-8B-Instruct: rank 64, `lora_alpha` 128, and much weaker training noise than for the ResNet of tutorial 2 (`prog=0.06`: 6% of the weights' standard deviation), because a language model is more sensitive to noise.

## 4. Train the experts

In tutorial 2 the experts learned image classification. Here they learn the preference task of tutorial 3: `dpo_expert_loss` turns the HARD-DPO objective into a `loss_fn(model, batch)` for the `mof` trainers, and `batches` yields shuffled batches of encoded pairs forever. `mof.train_experts` then trains the four experts in their pipeline order, `prog → drift → saf`, then `read`, exactly like sections 5 to 8 of tutorial 2:

```python
train_scorer = PreferenceScorer(tok, max_length=512, batch_size=2)
train_pairs = train_scorer.encode(load_ultrafeedback("train_prefs", n=2000))
loss_fn = dpo_expert_loss(train_scorer, HardDPOConfig())

llm.config.use_cache = False
llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
history = mof.train_experts(llm, loss_fn, batches(train_pairs, batch_size=2), steps=500,
                            experts=("prog", "drift", "saf", "read"), recipe="hat-fi-llm", sim=sim,
                            train_mode=True, log_every=25)
llm.gradient_checkpointing_disable()
llm.eval()
print({k: round(sum(h["loss"] for h in v[-10:]) / 10, 4) for k, v in history.items()})   # last 10 steps
torch.save(lora.expert_state_dict(llm), "llm_experts.pt")
```

```
[PreferenceScorer] dropped 157 pairs whose prompt exceeds max_length
[prog] step 25/500 loss=0.6942 reg=0
[prog] ...
[prog] step 500/500 loss=0.6323 reg=0
[drift] step 25/500 loss=0.8525 reg=11.2
[drift] ...
[drift] step 500/500 loss=0.7014 reg=4.557e-06
[saf] step 25/500 loss=0.6046 reg=3.524e-05
[saf] ...
[saf] step 500/500 loss=0.6833 reg=1.006e-06
[read] step 25/500 loss=0.6859 reg=0
[read] ...
[read] step 500/500 loss=0.6073 reg=0
{'prog': 0.6788, 'drift': 0.6501, 'saf': 0.6936, 'read': 0.6846}
```

The output is shortened: each expert prints its loss every 25 steps. The drift expert's regularizer (`reg`) starts at 11 and falls to almost zero: the expert has moved the merged weights back inside the ±3σ clipping range, where drift does the least damage. 500 steps per expert, the default of `llm_main.py train-experts`, take about 40 minutes for all four on the RTX A5500. `train_mode=True` is needed for gradient checkpointing; Qwen has no dropout, so it does not change the training otherwise.

## 5. Sparse-MoF: the chip chooses

Pass a `SparseMoF` controller to `evaluate_flip_rate`. For every chip it runs one `step()` of tutorial 2 (telemetry → selection → reprogramming) before scoring:

```python
controller = mof.SparseMoF(sim)
sparse = evaluate_flip_rate(sim, scorer, pairs, alphas=(prog_alpha,), n_chips=3, stuck_at_params=stuck,
                            relaxation_params=relax, drift_params=drift, controller=controller)
report(sparse)
```

```
[PreferenceScorer] dropped 2 pairs whose prompt exceeds max_length
alpha=0.004 chip 1/3: flip=1.96% clean=52.0% hw=59.2% experts=['prog', 'drift', 'saf', 'read']
alpha=0.004 chip 2/3: flip=1.96% clean=52.0% hw=60.2% experts=['prog', 'drift', 'saf', 'read']
alpha=0.004 chip 3/3: flip=1.96% clean=52.0% hw=60.2% experts=['prog', 'drift', 'saf', 'read']
preference accuracy: computer 52.04%, chip 59.86%, flip rate 1.96% +- 0.00
```

The line printed for every chip ends with `experts=[...]`, the set that the chip's test switched on. With a controller, flips are counted against the digital model with only the always-on expert (`prog`).

The chip test switched on all four experts on every chip: 3% stuck cells, 5% drift and 0.5% read noise are all above HAT-FI's thresholds. The flips drop from 46% to 2.0%. The chip's preference accuracy (59.9%) is even higher than its reference (52.0%): the reference has only the always-on `prog` expert, while the chip runs all four, and experts trained on preference pairs also make the model prefer the better answers more often.

## 6. MoF-LoRA: all chain experts merged

```python
lora.set_active(llm, ["prog", "drift", "saf"])
lora.set_merge(llm, True)
mof_lora = evaluate_flip_rate(sim, scorer, pairs, alphas=(prog_alpha,), n_chips=3, stuck_at_params=stuck,
                              relaxation_params=relax, drift_params=drift)
report(mof_lora)
```

```
[PreferenceScorer] dropped 2 pairs whose prompt exceeds max_length
alpha=0.004 chip 1/3: flip=1.72% clean=59.2% hw=58.2%
alpha=0.004 chip 2/3: flip=1.72% clean=59.2% hw=58.2%
alpha=0.004 chip 3/3: flip=1.72% clean=59.2% hw=59.2%
preference accuracy: computer 59.18%, chip 58.50%, flip rate 1.72% +- 0.00
```

MoF-LoRA brings the flips down to 1.7%. Its reference is the model with the merged chain (`prog`, `drift`, `saf`), which prefers the better answer in 59% of the pairs, and the chips keep 58.5%. The flip rates of sections 5 and 6 are measured against different references, so compare the chip accuracies as well: 59.9% (Sparse-MoF) and 58.5% (MoF-LoRA), both far above the unprotected 52.4%.

## 7. And on a healthy chip?

In tutorial 2, MoF-LoRA paid for corrections that a healthy chip does not need, and Sparse-MoF did not. Check this for the LLM: the same programming error, but no stuck cells, no drift and no read noise. The unprotected model on this chip is the `alpha 0.004` row of tutorial 3, section 5 (same chips, same seeds):

```python
sim.set_read_noise(0.0)
healthy = {}
lora.set_active(llm, ["prog", "drift", "saf"])
lora.set_merge(llm, True)
healthy["mof-lora"] = evaluate_flip_rate(sim, scorer, pairs, alphas=(prog_alpha,), n_chips=3, verbose=False)
healthy["sparse-mof"] = evaluate_flip_rate(sim, scorer, pairs, alphas=(prog_alpha,), n_chips=3,
                                           controller=mof.SparseMoF(sim), verbose=False)
for k, v in healthy.items():
    print(k, end=": ")
    report(v)
```

```
[PreferenceScorer] dropped 2 pairs whose prompt exceeds max_length
[PreferenceScorer] dropped 2 pairs whose prompt exceeds max_length
mof-lora: preference accuracy: computer 59.18%, chip 58.84%, flip rate 0.57% +- 1.13
sparse-mof: preference accuracy: computer 52.04%, chip 51.36%, flip rate 1.31% +- 1.28
```

Unlike the ResNet of tutorial 2, MoF-LoRA pays nothing on the healthy chip: 0.6% flips and 59% preference accuracy. The difference is the training objective. These experts were trained on preference pairs, so besides tolerating the chip they also improved the model's preferences (53% → 59% without chip errors). Sparse-MoF switches on only `prog` on the healthy chip, with 1.3% flips at 51%. Both have fewer flips than the unprotected model on the same chips (5.8%, tutorial 3).

## Summary

| Step | Call |
|---|---|
| Expert bank on the projections | `lora.add_lora(llm, lora.DEFAULT_TARGET_MODULES)` |
| Preference objective for experts | `dpo_expert_loss(scorer, HardDPOConfig())`, `batches(encoded, batch_size)` |
| Train the chain | `mof.train_experts(llm, loss_fn, data, steps, experts=..., recipe="hat-fi-llm", sim=sim)` |
| Chip-selected experts | `evaluate_flip_rate(..., controller=mof.SparseMoF(sim))` |
| Static experts | `lora.set_active(...)`, `lora.set_merge(llm, True)` |

## Things to try

1. Train longer (`steps=500`, on a GPU). Which deployment gains most?
2. Keep the experts outside the chip: `lora.set_merge(llm, False)` and `mof.SparseMoF(sim, deploy="hybrid")`. They then run digitally next to the crossbar.
3. A different broken chip: evaluate with `fault_seed=8`, while the `saf` expert learned chip 7.
4. A temperature expert: add `"temp"` to `experts` with `temperature_C=85, Ea_eV=0.1`, and evaluate after `sim.set_temperature(85, Ea_eV=0.1)`.

The same steps as scripts: `python llm_main.py train-experts ...` and `python llm_main.py eval ... --select-experts` (options: `--help`).

**Next:** [Tutorial 5](5_space_ai.md) takes an AI chip to space.
