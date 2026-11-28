# Tutorial 1: Your First Chip Simulation

In this tutorial you put a PyTorch model on a simulated RRAM chip and use the Python API to inject the non-idealities one by one. You start with a single layer, small enough to print, so you can see exactly what each effect does to the weights. Then you move to a trained ResNet18 and measure what the same effects do to its accuracy.

**You will learn to:**

* map any PyTorch model onto RRAM cells with `PyRRAMSimulator`;
* inject stuck-at faults, programming error, relaxation, drift and read noise;
* read the fault map of a chip and measure accuracy on many simulated chips.

**Time:** about 15 minutes on a laptop, most of it for the CIFAR-10 download. A GPU (NVIDIA or Apple M-series) helps but is not needed.
**Background:** [Concepts](../concepts.md) sections 1 to 3.

## Setup

```bash
git clone https://github.com/SoyedTuhinAhmed/PyRRAM-Sim.git
cd PyRRAM-Sim
pip install torch torchvision matplotlib
```

Start Python (or a Jupyter notebook) in the `PyRRAM-Sim` folder. The library lives in `src/`, so add it to the path:

```python
import sys
sys.path.insert(0, "src")

import torch
import torch.nn as nn
from pytorchrram import PyRRAMSimulator
```

## 1. One layer on a chip

Take a tiny linear layer with 4 inputs and 3 outputs, so 12 weights:

```python
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 3, bias=False))
print(model[0].weight.data)
```

```
tensor([[-0.0037,  0.2682, -0.4115, -0.3680],
        [-0.1926,  0.1341, -0.0099,  0.3964],
        [-0.0444,  0.1323, -0.1511, -0.0983]])
```

Now put it on a chip whose cells have 8 conductance levels between 1 µS and 100 µS:

```python
chip = PyRRAMSimulator(model, G_min=1e-6, G_max=100e-6, n_levels=8, device="cpu")
print(chip.analog_model[0].weight.data)
```

```
tensor([[ 0.0502,  0.2810, -0.4115, -0.4115],
        [-0.1807,  0.1656, -0.0653,  0.3964],
        [-0.0653,  0.1656, -0.1807, -0.0653]])
```

`PyRRAMSimulator` finds every `nn.Linear` and `nn.Conv2d` layer of the model and stores its weights in simulated cells. It keeps two models:

| Attribute | What it is |
|---|---|
| `chip.digital_model` | The model as you gave it (a copy, unless `copy_model=False`) |
| `chip.analog_model` | The same model, with every mapped weight replaced by the value the chip actually stores. It is an ordinary `nn.Module`: call it, evaluate it, or inspect its weights like any PyTorch model |

Every weight is stored in a **differential pair** of cells, `w ∝ G+ − G−`, because a conductance cannot be negative. The weight range of the layer, from its smallest to its largest weight, is spread over the conductance range `[G_min, G_max]`. With 8 levels per cell, a weight can only take 8 values, spaced (0.3964 + 0.4115) / 7 = 0.1154 apart. The smallest and the largest weight (−0.4115 and 0.3964) are stored exactly; every other weight is rounded to the nearest level. This rounding is **quantization error**:

```python
w_digital = chip.digital_model[0].weight
w_chip = chip.analog_model[0].weight
print("largest error, 8 levels:  ", (w_chip - w_digital).abs().max().item())

chip256 = PyRRAMSimulator(model, G_min=1e-6, G_max=100e-6, n_levels=256, device="cpu")
print("largest error, 256 levels:", (chip256.analog_model[0].weight - w_digital).abs().max().item())
```

```
largest error, 8 levels:   0.05534427613019943
largest error, 256 levels: 0.0014829635620117188
```

With 256 levels (8-bit cells) the error is 37 times smaller. From here on we use `chip256`. The main constructor arguments are:

| Argument | Meaning | Default |
|---|---|---|
| `G_min`, `G_max` | Conductance range of a cell, in siemens | required |
| `n_levels` | Levels per cell, e.g. 256 (8-bit) or 2 (binary) | from `delta_G` |
| `cells_per_weight` | Cells per weight and polarity (bit-slicing, see section 6) | 1 |
| `differential`, `diff_style` | Pair of cells per weight; `"two_sided"` (G+ + G− constant) or `"one_sided"` (the idle cell stays at `G_min`) | `True`, `"two_sided"` |
| `target_modules`, `exclude_modules` | Map only some layers, by the last part of their name | all layers |
| `device` | Where the simulation runs | CUDA if available, else CPU |

All arguments are listed in the [Technical reference](../reference.md#python-api).

## 2. Programming error

Writing a conductance into a cell is not exact: the cell ends near its target, not on it. PyRRAM-Sim models this as Gaussian noise on every cell,

```
G_programmed = G_target + N(0, σ²),    σ = alpha_ind · G_max
```

so `alpha_ind=0.03` means σ = 3 µS on a 100 µS range:

```python
torch.manual_seed(1)
chip256.apply_programming_error(alpha_ind=0.03)
print(chip256.analog_model[0].weight.data)
print("largest error:", (chip256.analog_model[0].weight - w_digital).abs().max().item())
```

```
tensor([[-0.0232,  0.2798, -0.4076, -0.3832],
        [-0.1843,  0.1219, -0.0245,  0.3557],
        [-0.0379,  0.1366, -0.1130, -0.1319]])
largest error: 0.04070931673049927
```

Every weight has moved a little, by up to 0.04, which is 27 times the quantization error. The noise is random, so `torch.manual_seed` fixes it: the same seed gives the same chip.

## 3. Stuck-at faults

Some cells are broken from the factory and stuck at `G_max` (*stuck-on*) or at `G_min` (*stuck-off*). Writing does not change them. Because they exist before the weights are written, stuck-at faults are injected on a fresh chip, so first reset the chip to its ideal state:

```python
chip256.reset_analog_model()
counts = chip256.apply_stuck_at_faults(p_on=0.2, p_off=0.1, fault_seed=0)
print(counts)
```

```
{'cells': 24, 'stuck_on': 5, 'stuck_off': 2, 'stuck_int': 0, 'rate_stuck_on': 0.20833333333333334, 'rate_stuck_off': 0.08333333333333333, 'rate_stuck_int': 0.0}
```

Each cell independently becomes stuck-on with probability `p_on` and stuck-off with probability `p_off`. The 12 weights use 24 cells (two per weight), and this chip got 5 stuck-on and 2 stuck-off cells. `fault_seed` fixes *which* cells break, independent of all other random numbers, so `fault_seed=0` always gives this same broken chip.

A real chip is tested for broken cells with a March test. The simulator's equivalent is `fault_map()`, which returns the faulty weights of every layer (here the layer is called `"0"`):

```python
faults = chip256.fault_map()["0"]
print("weights with a stuck cell:", faults.idx.tolist())
print("stuck flags [G+, G-]:")
print(faults.stuck[:, 0].T.int())
print("stuck conductances [G+, G-] in uS:")
print((faults.G_stuck[:, 0].T * 1e6).round())
print(chip256.analog_model[0].weight.data)
```

```
weights with a stuck cell: [0, 1, 2, 3, 6, 7]
stuck flags [G+, G-]:
tensor([[0, 1],
        [0, 1],
        [1, 1],
        [1, 0],
        [0, 1],
        [0, 1]], dtype=torch.int32)
stuck conductances [G+, G-] in uS:
tensor([[ 51., 100.],
        [ 84., 100.],
        [100.,   1.],
        [100.,  95.],
        [ 50., 100.],
        [100.,   1.]])
tensor([[-0.2072, -0.0709,  0.3964,  0.0146],
        [-0.1929,  0.1335, -0.2103,  0.3964],
        [-0.0440,  0.1335, -0.1517, -0.0978]])
```

Six of the 12 weights (indices counted row by row) have a stuck cell. Look at two of them:

* **Weight 2** (row 0, column 2) was the most negative weight, −0.4115. Both of its cells are stuck, G+ at 100 µS and G− at 1 µS, which is the code of the *most positive* weight: it now reads 0.3964.
* **Weight 3** (row 0, column 3) should be −0.3680, so its G− cell holds a high conductance (95 µS) and its G+ cell a low one. But G+ is stuck at 100 µS, so the pair now stores almost zero, 0.0146.

A single stuck cell can move a weight across the whole weight range. This is why stuck-at faults are so harmful.

Now write the weights. The stuck cells ignore the programming error, while their healthy partners get it like every other cell:

```python
torch.manual_seed(1)
chip256.apply_programming_error(alpha_ind=0.03)
print(chip256.analog_model[0].weight.data)
```

```
tensor([[-0.2258, -0.0801,  0.3964,  0.0183],
        [-0.1843,  0.1219, -0.2223,  0.3767],
        [-0.0379,  0.1366, -0.1130, -0.1319]])
```

Weight 2 is still exactly 0.3964 (both cells stuck), the others have moved. The order of the calls follows the life of a real chip: broken cells from the factory, then programming, then everything that happens afterwards (section 7).

## 4. A trained network on a chip

Now the same with a ResNet18 trained on CIFAR-10. `main.py` contains a helper that downloads trained weights (95% test accuracy), and `helper.validate` measures loss and accuracy on a data loader:

```python
import torchvision
import torchvision.transforms as T
from main import cifar10_resnet18, CIFAR10_MEAN, CIFAR10_STD
from helper import validate

device = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")
model = cifar10_resnet18().to(device).eval()

transform = T.Compose([T.ToTensor(), T.Normalize(CIFAR10_MEAN, CIFAR10_STD)])
test_set = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=transform)
test_loader = torch.utils.data.DataLoader(test_set, batch_size=500)
criterion = nn.CrossEntropyLoss()

_, acc = validate(model, test_loader, criterion, device)
print(f"digital accuracy: {acc:.2f}%")
```

```
digital accuracy: 94.98%
```

The first run downloads the CIFAR-10 images (170 MB) into `./data` and the trained weights (45 MB). Put the network on a chip with 8-bit cells:

```python
chip = PyRRAMSimulator(model, G_min=1e-6, G_max=100e-6, n_levels=256, device=device)
_, acc = validate(chip.analog_model, test_loader, criterion, device)
print(f"accuracy on a perfect chip: {acc:.2f}%")
```

```
accuracy on a perfect chip: 94.99%
```

The simulator mapped all 21 convolution and linear layers, 11 million weights on 22 million cells. A chip without errors gives the same accuracy as the computer: quantization to 256 levels costs nothing here. This is the first check that the simulator works.

## 5. A broken chip

A 4 Mb HfO₂ RRAM test chip was measured with about 10.8% stuck cells: 9.04% stuck-on and 1.75% stuck-off (see the [reference](../reference.md#stuck-at-faults)). Simulate a chip like that:

```python
counts = chip.apply_stuck_at_faults(p_on=0.0904, p_off=0.0175, fault_seed=1)
print(f"stuck cells: {counts['rate_stuck_on']:.2%} at G_max, {counts['rate_stuck_off']:.2%} at G_min")
_, acc = validate(chip.analog_model, test_loader, criterion, device)
print(f"accuracy: {acc:.2f}%")
```

```
stuck cells: 9.04% at G_max, 1.75% at G_min
accuracy: 10.00%
```

The accuracy falls to 10%, which is random guessing for 10 classes. With two cells per weight, about one weight in five has at least one stuck cell (1 − (1 − 0.108)² ≈ 20%), and as section 3 showed, a single stuck cell can move a weight across its whole range.

A common repair is **fault-aware mapping** (`compensate=True`): when one cell of a pair is stuck, its healthy partner is reprogrammed so that `G+ − G−` matches the target as closely as the range allows. In weight 3 of section 3, G+ is stuck at 100 µS and the target difference is negative, so G− would be raised to 100 µS as well.

`apply_stuck_at_faults` always starts from a fresh chip. On a chip that already has faults or programmed weights, it resets the chip itself and prints a warning; calling `reset_analog_model()` first says that this is what you want:

```python
chip.reset_analog_model()
chip.apply_stuck_at_faults(p_on=0.0904, p_off=0.0175, fault_seed=1, compensate=True)
_, acc = validate(chip.analog_model, test_loader, criterion, device)
print(f"accuracy with compensation: {acc:.2f}%")
```

```
accuracy with compensation: 10.00%
```

Still 10%: at this rate, compensation cannot help. About 1.2% of the pairs have both cells stuck (0.108²), and many single faults leave no room: in weight 3, G− would have to go above `G_max` to restore the target, so the best the pair can store is zero. Compensation pays off at lower fault rates, as the next section shows.

## 6. How many broken cells can a network take?

Sweep the stuck-cell rate, keep the 84:16 split of stuck-on to stuck-off of the test chip, and average over three chips per rate. Compare three chips: one 256-level cell per weight and polarity (as above), the same with compensation, and each 8-bit weight **bit-sliced** over eight binary cells (`n_levels=2, cells_per_weight=8`), one cell per bit:

```python
rates = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.108]
cells = {"one 256-level cell": (dict(n_levels=256), False),
         "one 256-level cell, compensated": (dict(n_levels=256), True),
         "eight 1-bit cells": (dict(n_levels=2, cells_per_weight=8), False)}
results = {}
for label, (kw, compensate) in cells.items():
    sim = PyRRAMSimulator(model, G_min=1e-6, G_max=100e-6, device=device, **kw)
    results[label] = []
    for rate in rates:
        accs = []
        for seed in range(3):                                  # three chips per rate
            sim.reset_analog_model()
            sim.apply_stuck_at_faults(p_on=rate * 0.84, p_off=rate * 0.16, fault_seed=seed,
                                      compensate=compensate)
            accs.append(validate(sim.analog_model, test_loader, criterion, device)[1])
        results[label].append(sum(accs) / len(accs))
        print(f"{label:>31} | {rate:6.1%} stuck | {results[label][-1]:6.2f}%")
```

```
             one 256-level cell |   0.0% stuck |  94.99%
             one 256-level cell |   0.1% stuck |  94.62%
             one 256-level cell |   0.2% stuck |  94.21%
             one 256-level cell |   0.5% stuck |  92.65%
             one 256-level cell |   1.0% stuck |  86.39%
             one 256-level cell |   2.0% stuck |  69.52%
             one 256-level cell |   5.0% stuck |  11.20%
             one 256-level cell |  10.8% stuck |   9.66%
one 256-level cell, compensated |   0.0% stuck |  94.99%
one 256-level cell, compensated |   0.1% stuck |  94.87%
one 256-level cell, compensated |   0.2% stuck |  94.70%
one 256-level cell, compensated |   0.5% stuck |  94.55%
one 256-level cell, compensated |   1.0% stuck |  93.92%
one 256-level cell, compensated |   2.0% stuck |  91.98%
one 256-level cell, compensated |   5.0% stuck |  34.48%
one 256-level cell, compensated |  10.8% stuck |  10.00%
              eight 1-bit cells |   0.0% stuck |  94.99%
              eight 1-bit cells |   0.1% stuck |  94.64%
              eight 1-bit cells |   0.2% stuck |  94.42%
              eight 1-bit cells |   0.5% stuck |  93.77%
              eight 1-bit cells |   1.0% stuck |  91.33%
              eight 1-bit cells |   2.0% stuck |  80.61%
              eight 1-bit cells |   5.0% stuck |  16.66%
              eight 1-bit cells |  10.8% stuck |  10.00%
```

Plot it:

```python
import matplotlib.pyplot as plt

for label, accs in results.items():
    plt.plot([100 * r for r in rates], accs, marker="o", label=label)
plt.xscale("symlog", linthresh=0.1)
plt.xticks([100 * r for r in rates], [f"{100 * r:g}" for r in rates])
plt.xlabel("stuck cells (%)")
plt.ylabel("test accuracy (%)")
plt.legend(title="each weight is stored in")
plt.grid(alpha=0.3)
plt.show()
```

![Accuracy against the stuck-cell rate](../figures/tutorial1_stuck_cells.png)

Three things stand out:

1. **A cliff.** Up to about 0.5% stuck cells the network hardly notices. Between 1% and 5% it falls off a cliff, and from 5% on it guesses.
2. **Compensation moves the cliff.** At 2% stuck cells it lifts the accuracy from 69.5% to 92.0%. At the 10.8% of the test chip, too many pairs have both cells stuck or no room left, and nothing helps.
3. **Bit-slicing is more robust than one multi-level cell.** With one cell per bit, a stuck cell in a low bit changes the weight only a little, while a stuck 256-level cell always moves the weight to the end of the range: at 1% stuck cells, 91.3% against 86.4%.

## 7. The life of a chip: programming, relaxation and drift

After the factory (stuck cells) a chip goes through three more steps, each modelled as Gaussian noise on every healthy cell:

| Step | Method | Model | Default |
|---|---|---|---|
| Programming | `apply_programming_error(alpha_ind)` | σ = `alpha_ind`·G_max; with `fault_model="both"`, a state-proportional part σ = `alpha_prop`·G is added | 3% |
| Relaxation (seconds after writing) | `apply_conductance_relaxation(alpha_ind)` | σ = `alpha_ind`·G_max, once | 7% |
| Drift (hours to years) | `apply_relative_drift(relative_drift)` | σ = `relative_drift`·G, proportional to the conductance | 20% |

Apply them in this order and measure after each step:

```python
torch.manual_seed(0)
chip.reset_analog_model()
chip.apply_programming_error(alpha_ind=0.03)
print(f"after programming:  {validate(chip.analog_model, test_loader, criterion, device)[1]:.2f}%")
chip.apply_conductance_relaxation(alpha_ind=0.07)
print(f"after relaxation:   {validate(chip.analog_model, test_loader, criterion, device)[1]:.2f}%")
chip.apply_relative_drift(relative_drift=0.2)
print(f"after drift:        {validate(chip.analog_model, test_loader, criterion, device)[1]:.2f}%")
```

```
after programming:  93.94%
after relaxation:   50.36%
after drift:        10.08%
```

Programming error costs one point. Relaxation at the default 7% of `G_max` halves the accuracy, and 20% drift leaves the network at chance level. The defaults describe an unforgiving device; real devices differ, so pass the values measured for yours. Changing one value at a time shows which effect hurts most.

`chip.program(...)` does all steps in one call, on a fresh chip: stuck-at faults (if given), programming, relaxation, drift. Every call is one new chip, so a loop over seeds gives the chip-to-chip spread. With a milder device (2% relaxation, 10% drift):

```python
accs = []
for seed in range(5):
    torch.manual_seed(seed)
    chip.program(programming_error_params={"alpha_ind": 0.03},
                 relaxation_params={"alpha_ind": 0.02},
                 drift_params={"relative_drift": 0.1})
    accs.append(validate(chip.analog_model, test_loader, criterion, device)[1])
accs = torch.tensor(accs)
print("per chip:", [round(a, 2) for a in accs.tolist()])
print(f"mean {accs.mean():.2f}%, std {accs.std():.2f}")
```

```
per chip: [83.92, 83.1, 84.34, 87.17, 77.49]
mean 83.20%, std 3.54
```

The five chips range from 77.5% to 87.2%: chips built the same way differ by up to 10 points. Always average over several chips before drawing conclusions; the next tutorials do.

## 8. Read noise

The effects so far happen once and then stay. **Read noise** is different: every read of a cell gives a slightly different value, so every forward pass sees different weights. `set_read_noise(alpha)` adds noise with σ = `alpha`·G to every cell on every forward pass, without changing the stored conductances:

```python
torch.manual_seed(0)
chip.program(programming_error_params={"alpha_ind": 0.03})
chip.set_read_noise(0.05)
for run in range(3):
    print(f"run {run + 1}: {validate(chip.analog_model, test_loader, criterion, device)[1]:.2f}%")
chip.set_read_noise(0.0)        # switch it off again
```

```
run 1: 92.75%
run 2: 92.59%
run 3: 92.49%
```

The chip is the same in all three runs, but every run reads different noise, so the accuracy changes from run to run. On this chip, 5% read noise costs about 1.3 points (93.94% without it, section 7).

## Summary

| Call | What it simulates |
|---|---|
| `PyRRAMSimulator(model, G_min, G_max, n_levels, ...)` | Maps every `nn.Linear` / `nn.Conv2d` onto cells; `chip.analog_model` computes with the stored values |
| `chip.apply_stuck_at_faults(p_on, p_off, fault_seed, compensate)` | Broken cells, on a fresh chip |
| `chip.fault_map()` | The March test: which weights have stuck cells |
| `chip.apply_programming_error(alpha_ind)` | Writing the weights |
| `chip.apply_conductance_relaxation(alpha_ind)` | Settling after writing |
| `chip.apply_relative_drift(relative_drift)` | Long-term change |
| `chip.set_read_noise(alpha)` | Noise on every read |
| `chip.set_temperature(T, Ea_eV)` | Heat: scales programming error and read noise (Arrhenius) |
| `chip.program(...)` | A fresh chip with all of the above in one call |
| `chip.reset_analog_model()` | Back to an ideal chip |

To use your own network, pass it instead of the ResNet18. For a language model, map only the projection layers with `target_modules` and leave the output layer digital with `exclude_modules=("lm_head",)`; tutorial 3 does this.

## Things to try

1. Repeat section 5 with `diff_style="one_sided"` in the constructor. Which mapping suffers more from stuck-on cells, and why? (Hint: in a one-sided pair, the idle cell sits at `G_min`.)
2. Find the programming error `alpha_ind` at which the ResNet18 drops below 90%.
3. A hot chip: call `chip.set_temperature(85, Ea_eV=0.1)` before `apply_programming_error` and compare with 25 °C. `Ea_eV` is the activation energy of the device, which depends on its materials, so there is no default.
4. Run section 6 with `p_int=...` instead of `p_on` and `p_off`: cells stuck at a random level in the middle of the range.

**Next:** [Tutorial 2](2_fault_tolerant_experts.md) trains small add-ons that win back the accuracy lost to stuck cells, drift and read noise.
