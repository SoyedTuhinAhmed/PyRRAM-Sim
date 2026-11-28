# Tutorial 2: Protect a Network with Fault-Tolerant Experts

In [tutorial 1](1_first_simulation.md) a chip with broken cells destroyed the accuracy of a ResNet18. In this tutorial you win it back. You attach small low-rank add-ons, called **experts**, to the network, train each one against a single non-ideality, and deploy them in the two ways of the MoF-LoRA and HAT-FI papers. Everything is done with the Python API, step by step.

**You will learn to:**

* add a bank of LoRA experts to any PyTorch model with the `lora` module;
* train the programming-error, drift, stuck-at and read-noise experts with the `mof` module;
* deploy them statically (**MoF-LoRA**) or let the chip choose them from its own test results (**Sparse-MoF**);
* save experts and reuse them on other chips.

**Time:** about 15 minutes on a laptop with a GPU (Apple M-series or NVIDIA), plus the CIFAR-10 download if you skipped tutorial 1; slower on a CPU.
**Papers:** MoF-LoRA [17] and HAT-FI [18] (see the [bibliography](../bibliography.md)).
**Background:** [Concepts](../concepts.md) section 5, and [tutorial 1](1_first_simulation.md).

## 1. Setup

The setup is that of tutorial 1, plus a training set. The training images are augmented (random crops and flips), as usual for CIFAR-10:

```python
import sys
sys.path.insert(0, "src")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from main import cifar10_resnet18, CIFAR10_MEAN, CIFAR10_STD
from helper import validate
from pytorchrram import PyRRAMSimulator
import lora
import mof

device = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")
torch.manual_seed(0)
model = cifar10_resnet18().to(device).eval()

norm = T.Normalize(CIFAR10_MEAN, CIFAR10_STD)
train_set = torchvision.datasets.CIFAR10("./data", train=True, download=True, transform=T.Compose(
    [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(), norm]))
test_set = torchvision.datasets.CIFAR10("./data", train=False, download=True,
                                        transform=T.Compose([T.ToTensor(), norm]))
train_loader = torch.utils.data.DataLoader(train_set, batch_size=128, shuffle=True, drop_last=True)
test_loader = torch.utils.data.DataLoader(test_set, batch_size=500)
criterion = nn.CrossEntropyLoss()
```

## 2. Add an expert bank

An expert is a LoRA add-on: two thin matrices `B` (out × r) and `A` (r × in) whose product is added to a weight matrix,

```
W = W0 + (lora_alpha / r) · B · A
```

with a small rank `r`. The base weights `W0` stay frozen; only `A` and `B` are trained. `lora.add_lora` turns layers of a model into expert-bank layers, in place:

```python
adapted = lora.add_lora(model, target_modules=None, exclude=("fc",))
print(len(adapted), "layers adapted, for example:", adapted[:3])
print(type(model.conv1).__name__)
```

```
20 layers adapted, for example: ['conv1', 'layer1.0.conv1', 'layer1.0.conv2']
LoRAConv2d
```

`target_modules=None` adapts every `nn.Linear` and `nn.Conv2d` (for a language model you would name the projections, see tutorial 4). We leave the classifier `fc` out, as HAT-FI does. The bank of each layer is empty for now; experts are added by name when they are trained. Each layer behaves exactly as before until an expert is switched on.

The functions you will use to manage the experts:

| Function | What it does |
|---|---|
| `lora.expert_names(model)` | Names of the experts in the bank |
| `lora.set_active(model, names)` | Switches exactly these experts on |
| `lora.set_merge(model, True)` | *Merged* deployment: the active experts are added to `W0` and programmed into the chip with it. `False`: the chip stores only `W0` and the experts run digitally next to it (*hybrid*) |
| `lora.expert_state_dict(model)` / `lora.load_expert_state_dict(model, state)` | Save and load only the experts |

## 3. The target chip

Put the model on a chip, as in tutorial 1. `copy_model=False` makes the chip use `model` itself as its digital model, so the experts you train and switch on are the ones the chip programs:

```python
chip = PyRRAMSimulator(model, G_min=1e-6, G_max=100e-6, n_levels=256, device=device, copy_model=False)

stuck = {"p_on": 0.02, "p_off": 0.02, "fault_seed": 1}   # 4% stuck cells, this chip's fault map
prog = {"alpha_ind": 0.03}                                # 3% programming error
drift = {"relative_drift": 0.05}                          # 5% drift
read = 0.02                                               # 2% read noise


def chip_accuracy(stuck=None, prog=None, drift=None, read=0.0, seed=0):
    """Programs a fresh copy of the chip and returns the test accuracy in %."""
    torch.manual_seed(seed)
    chip.set_read_noise(read)
    chip.program(stuck_at_params=stuck, programming_error_params=prog,
                 relaxation_params={"alpha_ind": 0.0} if drift else None, drift_params=drift)
    return validate(chip.analog_model, test_loader, criterion, device)[1]


print(f"perfect chip: {chip_accuracy():.2f}%")
print(f"damaged chip: {chip_accuracy(stuck, prog, drift, read):.2f}%")
```

```
perfect chip: 94.99%
damaged chip: 10.06%
```

`chip_accuracy` builds the chip in the order of tutorial 1: stuck cells, programming, relaxation (none here), drift, and read noise on every inference. Because `fault_seed` is fixed, every call gets the same broken cells: one particular chip, whose fault map you will train an expert for. The two numbers bracket the problem: the perfect chip computes like the computer (95%), the damaged one guesses (10%).

## 4. The training recipe

The papers train each expert against a simulated version of its non-ideality. The `mof` module has the published settings as recipes:

```python
print(mof.RECIPES["hat-fi-cnn"])
```

```
{'rank': 4, 'lora_alpha': 4, 'prog': 0.5, 'drift': 0.3, 'p_saf': 0.15, 'read': 0.3, 'temp': 0.5, 'prog_target': 'effective'}
```

For the ResNet18 of HAT-FI: rank 4 (`lora_alpha` = rank, so the scale is 1), and the strength of the training noise for each expert, relative to the weights (for example `prog=0.5`: noise with a standard deviation of half the standard deviation of the layer's weights). The training noise is deliberately much stronger than the chip's noise, so the experts learn to tolerate it with margin.

All experts are trained with the same loss function, the ordinary cross-entropy on a training batch:

```python
def loss_fn(m, batch):
    images, labels = batch
    return F.cross_entropy(m(images.to(device)), labels.to(device))
```

## 5. Expert 1: programming error

`mof.train_prog_expert` adds the expert `"prog"` and trains it while truncated Gaussian noise is added to the weights on every forward pass. AdamW with a cosine schedule updates only the expert's `A` and `B`:

```python
mof.train_prog_expert(model, loss_fn, train_loader, steps=200, alpha=0.5, rank=4, lora_alpha=4)
```

```
[prog] step 50/200 loss=0.1198 reg=0
[prog] step 100/200 loss=0.0195 reg=0
[prog] step 150/200 loss=0.0292 reg=0
[prog] step 200/200 loss=0.0707 reg=0
```

Does it help? Compare the chip with programming error only, without and with the expert:

```python
lora.set_merge(model, True)
for experts in ([], ["prog"]):
    lora.set_active(model, experts)
    print(f"experts {experts}: {chip_accuracy(prog=prog):.2f}%")
```

```
experts []: 93.94%
experts ['prog']: 93.96%
```

No difference. 3% programming error costs this network only one point (95.0% → 93.9%), so there is nothing to win back here. The `prog` expert matters as the first link of the chain: the drift and stuck-cell experts are trained on top of it.

## 6. Expert 2: drift

The drift expert is trained *on top of* the programming-error expert: the two form a chain, `W0 → +prog → +drift`. Before its update is added, the running weights are clipped once to ±3 standard deviations (the long tails are the weights that drift most), and the noise is proportional to each weight, like drift on the chip. A regularizer keeps the merged weights inside the clipping range:

```python
mof.train_drift_expert(model, loss_fn, train_loader, steps=200, alpha=0.3, after=("prog",),
                       rank=4, lora_alpha=4)
```

```
[drift] step 50/200 loss=0.3065 reg=0.3085
[drift] step 100/200 loss=0.1492 reg=0.3086
[drift] step 150/200 loss=0.2386 reg=0.3077
[drift] step 200/200 loss=0.1981 reg=0.3076
```

## 7. Expert 3: the stuck cells of this chip

The stuck-at expert learns one particular chip. It needs that chip's fault map, so first inject the faults (a fresh chip, as in tutorial 1); `train_saf_expert` then reads the map with `chip.fault_map()`, the simulated March test:

```python
chip.apply_stuck_at_faults(**stuck)
mof.train_saf_expert(model, chip, loss_fn, train_loader, steps=200, after=("prog", "drift"),
                     rank=4, lora_alpha=4)
```

```
Warning: stuck-at faults are injected on a fresh chip; resetting the analog model.
[saf] step 50/200 loss=0.1698 reg=0.3033
[saf] step 100/200 loss=0.1167 reg=0.2985
[saf] step 150/200 loss=0.1213 reg=0.2956
[saf] step 200/200 loss=0.0884 reg=0.2951
```

The warning only says that the chip was reset before the faults were injected, as in tutorial 1. During training, every weight with a stuck cell is frozen to the value it takes on this chip. These weights get no gradient, so the expert learns to compute around them with the healthy weights. This also holds after the expert is merged and programmed, because the faulty weights take the same values on the chip.

## 8. Expert 4: read noise

Read noise changes with every inference, so its expert is trained independently on `W0` (not in the chain), with fresh state-proportional noise on every forward pass:

```python
mof.train_read_expert(model, loss_fn, train_loader, steps=200, alpha=0.3, rank=4, lora_alpha=4)
```

```
[read] step 50/200 loss=0.0225 reg=0
[read] step 100/200 loss=0.0086 reg=0
[read] step 150/200 loss=0.0192 reg=0
[read] step 200/200 loss=0.0221 reg=0
```

The bank now holds four experts. Each one is small:

```python
print(lora.expert_names(model))
n_model = sum(p.numel() for n, p in model.named_parameters() if ".experts." not in n)
n_expert = sum(p.numel() for n, p in model.named_parameters() if ".experts.prog." in n)
print(f"network: {n_model:,} weights, one expert: {n_expert:,} ({n_expert / n_model:.2%})")
```

```
['prog', 'drift', 'saf', 'read']
network: 11,173,962 weights, one expert: 143,212 (1.28%)
```

`mof.train_experts(model, loss_fn, data, steps, experts=..., recipe="hat-fi-cnn", sim=chip)` does sections 5 to 8 in one call, with the recipe's settings.

## 9. MoF-LoRA: merge the chain into the weights

MoF-LoRA switches on the chain experts and merges them into the weights before the chip is programmed. It costs nothing at run time: the chip stores one set of weights, as before.

```python
lora.set_merge(model, True)
lora.set_active(model, ["prog", "drift", "saf"])
print(f"MoF-LoRA, damaged chip: {chip_accuracy(stuck, prog, drift, read):.2f}%")
print(f"MoF-LoRA, perfect chip: {chip_accuracy():.2f}%")
```

```
MoF-LoRA, damaged chip: 90.22%
MoF-LoRA, perfect chip: 88.43%
```

MoF-LoRA brings the damaged chip back from 10% to 90%. But on a perfect chip it loses 6.5 points (88.43% instead of 94.99%): the merged corrections are programmed on every chip, also on one that does not have the problems they correct.

## 10. Sparse-MoF: let the chip choose

HAT-FI's Sparse-MoF tests the chip first and switches on only the experts it needs. A `SparseMoF` controller does this in one `step()`:

1. read the chip's **telemetry** with `chip.telemetry()`: the stuck-cell rate (March test), the measured drift and read noise, and the temperature;
2. compare them with thresholds: `prog` is always on; `drift` from 1% measured drift, `saf` from 2% stuck cells, `read` from 0.3% read noise;
3. if the set of experts changed, merge the new set and reprogram the chip.

```python
controller = mof.SparseMoF(chip, deploy="merged")


def sparse_mof_accuracy(stuck=None, prog=None, drift=None, read=0.0, seed=0):
    torch.manual_seed(seed)
    controller.reset()                     # a fresh chip starts with the always-on expert only
    chip.set_read_noise(read)
    relax = {"alpha_ind": 0.0} if drift else None
    chip.program(stuck_at_params=stuck, programming_error_params=prog,
                 relaxation_params=relax, drift_params=drift)
    controller.reprogram_params = {"programming_error_params": prog,
                                   "relaxation_params": relax, "drift_params": drift}
    report = controller.step()             # test the chip, choose experts, reprogram if needed
    acc = validate(chip.analog_model, test_loader, criterion, device)[1]
    return acc, report


acc, report = sparse_mof_accuracy(stuck, prog, drift, read)
print(report)
print(f"Sparse-MoF, damaged chip: {acc:.2f}%")
```

```
{'telemetry': {'saf_rate': 0.040011010043395266, 'drift_alpha': 0.05004570665371319, 'read_alpha': 0.019988576160250685, 'temperature_C': 25.0}, 'active': ['prog', 'drift', 'saf', 'read'], 'changed': True}
Sparse-MoF, damaged chip: 89.77%
```

The chip test measured what was simulated: 4.0% stuck cells, 5.0% drift and 2.0% read noise. All three are above their thresholds, so all four experts were switched on (`changed: True`: the chip was reprogrammed with them), and the accuracy is 89.8%, as good as MoF-LoRA's.

On a chip that has only programming error, the test finds nothing else:

```python
acc, report = sparse_mof_accuracy(prog=prog)
print(report["active"])
print(f"Sparse-MoF, chip with programming error only: {acc:.2f}%")
```

```
['prog']
Sparse-MoF, chip with programming error only: 93.96%
```

Only `prog` is switched on, and the network keeps its 94% accuracy. MoF-LoRA would program the full chain on this chip too, as the next section shows.

## 11. Putting it together

Now degrade the chip one problem at a time and compare the three deployments, each averaged over two chips (seeds):

```python
conditions = {
    "clean": {},
    "+prog": dict(prog=prog),
    "+drift": dict(prog=prog, drift=drift),
    "+stuck cells": dict(prog=prog, drift=drift, stuck=stuck),
    "+read noise": dict(prog=prog, drift=drift, stuck=stuck, read=read),
}


def accuracy(method, cond, seed):
    if method == "sparse-mof":
        return sparse_mof_accuracy(seed=seed, **cond)[0]
    lora.set_merge(model, True)
    lora.set_active(model, [] if method == "unprotected" else ["prog", "drift", "saf"])
    return chip_accuracy(seed=seed, **cond)


methods = ["unprotected", "mof-lora", "sparse-mof"]
table = {}
print(f"{'':<14}" + "".join(f"{m:>14}" for m in methods))
for name, cond in conditions.items():
    table[name] = [sum(accuracy(m, cond, seed) for seed in (0, 1)) / 2 for m in methods]
    print(f"{name:<14}" + "".join(f"{a:13.2f}%" for a in table[name]))
```

```
                 unprotected      mof-lora    sparse-mof
clean                 94.99%        88.43%        94.84%
+prog                 93.80%        88.44%        93.84%
+drift                92.69%        88.81%        91.59%
+stuck cells          10.63%        90.22%        89.91%
+read noise           10.62%        90.12%        89.41%
```

![Accuracy as problems are added to the chip](../figures/tutorial2_experts.png)

Each step of the chip's decline tells something:

1. **Healthy chip (`clean`, `+prog`).** Sparse-MoF switches on only `prog` and matches the unprotected network. MoF-LoRA pays about 6 points for corrections the chip does not need.
2. **Drift.** 5% drift is mild for this network: the unprotected network still has 92.7%, and the experts, trained against much stronger noise, cost a point (Sparse-MoF) or four (MoF-LoRA).
3. **The cliff.** With 4% stuck cells the unprotected network drops to 10.6%, random guessing. Both expert methods stay at about 90%. This is the central result of MoF-LoRA and HAT-FI.
4. **Read noise** costs the protected networks less than a point.

Sparse-MoF gets the best of both: the full accuracy on a healthy chip and the rescue on a damaged one.

## 12. Save the experts and test another chip

Only the experts need to be saved; the base network is the downloaded checkpoint:

```python
torch.save(lora.expert_state_dict(model), "experts.pt")

fresh = cifar10_resnet18().to(device).eval()
lora.add_lora(fresh, target_modules=None, exclude=("fc",))
lora.load_expert_state_dict(fresh, torch.load("experts.pt", map_location=device))
print(lora.expert_names(fresh))
```

```
2.3 MB
['prog', 'drift', 'saf', 'read']
```

The `saf` expert was trained for the fault map of `fault_seed=1`. What happens on a chip with the same number of stuck cells in *other* places (`fault_seed=2`)? Point the code of sections 3 and 10 at the fresh model and evaluate both chips:

```python
chip = PyRRAMSimulator(fresh, G_min=1e-6, G_max=100e-6, n_levels=256, device=device, copy_model=False)
model = fresh
controller = mof.SparseMoF(chip, deploy="merged")
for seed in (1, 2):
    other = dict(stuck, fault_seed=seed)
    lora.set_merge(model, True)
    lora.set_active(model, [])
    unprot = chip_accuracy(other, prog, drift, read)
    lora.set_active(model, ["prog", "drift", "saf"])
    mof_acc = chip_accuracy(other, prog, drift, read)
    sp, rep = sparse_mof_accuracy(other, prog, drift, read)
    print(f"fault map {seed}: unprotected {unprot:.2f}%, MoF-LoRA {mof_acc:.2f}%, Sparse-MoF {sp:.2f}%")
```

```
fault map 1: unprotected 10.06%, MoF-LoRA 90.22%, Sparse-MoF 89.77%
fault map 2: unprotected 12.12%, MoF-LoRA 86.38%, Sparse-MoF 86.06%
```

On its own chip (fault map 1), the reloaded experts give exactly the accuracies of sections 9 and 10, so saving and loading work. On fault map 2, a chip they were not trained for, they still recover 86%, four points less: part of what the stuck-cell expert learned carries over to other chips, and part belongs to chip 1. For the best accuracy, train the `saf` expert for each chip; it only needs that chip's fault map.

## Summary

| Call | What it does |
|---|---|
| `lora.add_lora(model, target_modules, exclude)` | Adds an empty expert bank to the chosen layers |
| `mof.train_prog_expert`, `train_drift_expert`, `train_saf_expert`, `train_read_expert`, `train_temp_expert` | Train one expert against one non-ideality |
| `mof.train_experts(..., recipe=...)` | All experts in pipeline order, with a paper's settings |
| `lora.set_active`, `lora.set_merge` | Choose the experts and how they are deployed |
| `chip.telemetry()` | The chip's online test: stuck-cell rate, drift, read noise, temperature |
| `mof.SparseMoF(chip).step()` | Telemetry → expert selection → reprogramming |

## Things to try

1. Train longer (`steps=500` for each expert). Which method gains most?
2. Deploy hybrid instead of merged: `lora.set_merge(model, False)` and `mof.SparseMoF(chip, deploy="hybrid")`. The experts then run digitally next to the crossbar and are not affected by its errors.
3. A hot chip: train a temperature expert with `mof.train_temp_expert(model, loss_fn, train_loader, 200, temperature_C=85, Ea_eV=0.1, rank=4, lora_alpha=4)` and test with `chip.set_temperature(85, Ea_eV=0.1)`. The activation energy `Ea_eV` depends on the device materials, so it has no default.
4. Change the thresholds of Sparse-MoF: `mof.SparseMoF(chip, thresholds=mof.Thresholds(saf=0.05))`.

The same steps as one script: `python mof_main.py --dataset-path ./data --steps 200` (all options: `python mof_main.py --help`).

**Next:** [Tutorial 3](3_llm_alignment.md) applies the same ideas to a language model.
