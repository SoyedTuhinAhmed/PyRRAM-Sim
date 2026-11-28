# Tutorial 5: AI in Space, a Year in Orbit for an Analog Chip

A satellite that classifies its own images saves the energy and bandwidth of sending them to the ground. An in-memory computing chip makes this even cheaper, but in orbit the chip is never serviced: it is programmed once and then has to work for years, while its conductances drift and radiation hits its cells. In this tutorial you build that situation with the `spacecim` package of PyRRAM-Sim, the simulator of the Space Data Centers paper [25].

You start with a single crossbar tile and watch its weights over a year: drift in three memory technologies, drift compensation, and radiation. Then you train a small vision transformer on satellite images and fly it through a one-year mission, with and without the protections of the paper.

**You will learn to:**

* convert the `nn.Linear` layers of any model to analog tiles with a device model (PCM, ReRAM, SONOS);
* program a tile once and read it at any later time;
* add radiation (single-event upsets and total ionizing dose) and drift compensation;
* run a mission with `run_mission` and recalibrate the chip in orbit.

**Time:** about 10 minutes on a laptop with a GPU (Apple M-series or NVIDIA), including the 90 MB download.
**Paper:** Space Data Centers [25] (see the [bibliography](../bibliography.md)).
**Background:** [Concepts](../concepts.md) sections 3 to 5.

## 1. Setup

```bash
pip install torch torchvision matplotlib
```

Start Python in the `PyRRAM-Sim` folder:

```python
import sys
sys.path.insert(0, "src")

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from spacecim import tile as T
from spacecim.devices import build_device
```

The `spacecim` tiles follow IBM's AIHWKit: each `nn.Linear` becomes an `AnalogLinear` whose weights are split into tiles of at most 256 × 256, with 6-bit input converters (DAC), 8-bit output converters (ADC) and per-read weight and output noise. The device models are those of the paper.

## 2. One tile, programmed once

Take one linear layer with 256 inputs and 64 outputs, and convert it to an analog layer on phase-change memory (PCM) with a maximum conductance of 25 µS:

```python
torch.manual_seed(0)
layer = nn.Sequential(nn.Linear(256, 64))
pcm = build_device("pcm", g_max=25.0)
analog = T.convert_to_analog(copy.deepcopy(layer), pcm)
print(analog)
```

```
Sequential(
  (0): AnalogLinear(in=256, out=64, tiles=1x1)
)
```

`convert_to_analog` replaces every `nn.Linear` of a model, in place, except those whose name starts with an entry of `exclude` (default `("head",)`, so a classifier called `head` stays digital). This layer fits in one tile. Each weight is stored in a pair of PCM cells, so the tile holds 2 × 256 × 64 = 32,768 cells.

A tile is **programmed** once, at time zero, with `T.program`. `T.drift_to(model, t)` then gives the weights that the tile reads `t` seconds after programming. Every read starts from the programmed state, so you can jump to any time. Let us compare the read weights with their targets, the normalized weights the tile was asked to store (`tile.reference`):

```python
times = [("1 s", 1), ("1 hour", 3600), ("1 day", 86400), ("1 month", 30 * 86400), ("1 year", 365 * 86400)]


def weight_report(tile):
    """Size of the read weights relative to the targets, and their relative error."""
    w, ref = tile.weight * tile.alpha, tile.reference
    size = (w * ref).sum() / (ref ** 2).sum()
    error = (w - ref).norm() / ref.norm()
    return size.item(), error.item()


tile = T.analog_tiles(analog)[0]
T.program(analog)
for label, t in times:
    T.drift_to(analog, t)
    size, error = weight_report(tile)
    print(f"{label:>8}: weights at {size:6.1%} of their size, error {error:6.1%}")
```

```
     1 s: weights at  99.0% of their size, error   8.3%
  1 hour: weights at  77.0% of their size, error  24.2%
   1 day: weights at  65.9% of their size, error  34.9%
 1 month: weights at  55.9% of their size, error  44.7%
  1 year: weights at  49.6% of their size, error  51.0%
```

One second after programming, the weights are nearly right: 8% error from programming noise and read noise. Then they **shrink**. PCM drift lowers every conductance as a power law of time,

```
G(t) = G(t0) · (t / t0)^(−ν)
```

with a drift exponent `ν` of about 0.05 that differs from cell to cell. After a year the weights are at half their size, and since `ν` varies between cells, they do not all shrink by the same amount.

## 3. Three memory technologies

`build_device` also has the ReRAM and SONOS models of the paper. Run the same year on each:

```python
technologies = {
    "PCM": ("pcm", {"g_max": 25.0}),
    "ReRAM": ("reram_cmo_diff", {"g_max": 25.0, "g_min": 9.0}),
    "SONOS": ("sonos", {"g_max": 16.0, "g_min": 0.0, "v_read": 0.1,
                        "extrapolate": True, "retention_law": "log"}),
}
print(f"{'':>8}" + "".join(f"{label:>10}" for label, _ in times))
for name, (kind, kwargs) in technologies.items():
    torch.manual_seed(0)
    a = T.convert_to_analog(copy.deepcopy(layer), build_device(kind, **kwargs))
    T.program(a)
    errors = []
    for label, t in times:
        T.drift_to(a, t)
        errors.append(weight_report(T.analog_tiles(a)[0])[1])
    print(f"{name:>8}" + "".join(f"{e:10.1%}" for e in errors))
```

```
               1 s    1 hour     1 day   1 month    1 year
     PCM      9.0%     25.2%     35.7%     45.4%     51.5%
   ReRAM      5.7%     12.0%     14.9%     17.9%     20.3%
   SONOS      2.5%      2.6%      3.1%      7.9%     14.1%
```

The weight error after one year: 52% for PCM, 20% for ReRAM (`reram_cmo_diff`: a pair of conductive-metal-oxide ReRAM cells per weight), 14% for SONOS, which stores charge and loses it only slowly. In the paper's Fig. 5, SONOS is also the only technology whose network still works after a year without any protection (68% accuracy, while PCM and ReRAM fall to chance level). But the error alone does not decide the ranking, as the next section shows.

## 4. Drift compensation

PCM drift is mostly a common shrinking of all weights, and a common factor is easy to undo. **Global drift compensation** sends a known input (the identity matrix) through the tile right after programming and again at every read, and scales the tile's outputs by the ratio of the two responses, `alpha`. It needs no labels, only one extra read:

```python
torch.manual_seed(0)
analog = T.convert_to_analog(copy.deepcopy(layer), build_device("pcm", g_max=25.0), drift_compensation=True)
tile = T.analog_tiles(analog)[0]
T.program(analog)
for label, t in times:
    T.drift_to(analog, t)
    size, error = weight_report(tile)
    print(f"{label:>8}: alpha = {tile.alpha.item():.3f}, weights at {size:6.1%}, error {error:6.1%}")
```

```
     1 s: alpha = 1.003, weights at  98.1%, error   9.0%
  1 hour: alpha = 1.291, weights at  98.2%, error  10.3%
   1 day: alpha = 1.507, weights at  98.2%, error  11.7%
 1 month: alpha = 1.776, weights at  98.1%, error  13.8%
  1 year: alpha = 2.005, weights at  98.2%, error  15.3%
```

After a year `alpha` is 2.0: the tile doubles its outputs, the weights are back at 98% of their size, and the error falls from 51% to 15%, about the level of ReRAM without compensation. What remains is the part that one factor cannot fix: cells that drifted more or less than the average, and noise. This is why, in the paper, PCM with drift compensation keeps 78% accuracy after a year, far more than ReRAM with the same compensation (44%).

## 5. Radiation

In orbit two radiation effects add to drift (see the [reference](../reference.md#space-environment-and-mission-models)):

* **Single-event upsets (SEU):** a particle hits a cell and sets it to a random conductance (or one of the two bounds). Upsets arrive at a rate per cell and per day, and they accumulate: an upset cell is never repaired.
* **Total ionizing dose (TID):** absorbed radiation, in krad(Si), grows over the mission and makes reads noisier, by a factor `1 + k_tid · dose`.

The paper's nominal orbit has 10⁻⁶ upsets per cell per day and 1 krad(Si) per year. Compare it with a 100 times higher upset rate and with a 100 times higher dose, all with drift compensation, after one year:

```python
from spacecim.environment import TID

radiation = {
    "no radiation": {},
    "nominal orbit": {"seu_rate": 1e-6, "tid": TID(dose_rate_krad_per_year=1.0)},
    "100x the upset rate": {"seu_rate": 1e-4, "tid": TID(dose_rate_krad_per_year=1.0)},
    "100 krad per year": {"seu_rate": 1e-6, "tid": TID(dose_rate_krad_per_year=100.0)},
}
for name, kwargs in radiation.items():
    torch.manual_seed(0)
    a = T.convert_to_analog(copy.deepcopy(layer), build_device("pcm", g_max=25.0),
                            drift_compensation=True, **kwargs)
    T.program(a)
    T.drift_to(a, 365 * 86400)
    hits = T.seu_totals(a)
    print(f"{name:>20}: error after 1 year {weight_report(T.analog_tiles(a)[0])[1]:6.1%}, "
          f"upsets {hits['seu_hits']} of {hits['n_devices']} cells")
```

```
        no radiation: error after 1 year  15.4%, upsets 0 of 32768 cells
       nominal orbit: error after 1 year  16.7%, upsets 12 of 32768 cells
 100x the upset rate: error after 1 year  56.1%, upsets 1193 of 32768 cells
   100 krad per year: error after 1 year  44.4%, upsets 12 of 32768 cells
```

In the nominal orbit, radiation barely matters: 12 of 32,768 cells are hit in a year, and the error grows from 15.4% to 16.7%. A hundred times more upsets hit 3.6% of the cells, which more than triples the error. A hundred times more dose leaves the cells intact but makes every read noisier.

## 6. A satellite-image classifier

Now a real task. [EuroSAT](https://github.com/phelber/EuroSAT) has 27,000 Sentinel-2 satellite images of 64 × 64 pixels in 10 land-use classes. torchvision downloads the RGB version (90 MB). The images fit in memory, so load them once:

```python
import torchvision
import torchvision.transforms.functional as TF

device = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")
eurosat = torchvision.datasets.EuroSAT("./data", download=True)
images = torch.stack([TF.pil_to_tensor(img) for img, _ in eurosat])      # 27,000 x 3 x 64 x 64, uint8
labels = torch.tensor(eurosat.targets)
order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(0))
test_idx, calib_idx, train_idx = order[:5400], order[5400:5650], order[5650:]
mean = images[train_idx].float().mean(dim=(0, 2, 3), keepdim=True)
std = images[train_idx].float().std(dim=(0, 2, 3), keepdim=True)


def batch(idx):
    x = (images[idx].float() - mean) / std
    return x.to(device), labels[idx].to(device)


print(eurosat.classes)
print(f"train {len(train_idx)}, calibration {len(calib_idx)}, test {len(test_idx)}")
```

```
['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial', 'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']
train 21350, calibration 250, test 5400
```

As in the paper, 5,400 images are for testing and 250 labeled images are kept aside: the satellite carries them for recalibration (section 8).

The paper uses Presto, a transformer for multispectral satellite data. Here a small vision transformer that trains in a few minutes on a laptop does the same job. It is written with plain `nn.Linear` layers, so every projection can go on the chip, and its classifier is called `head`, so it stays digital:

```python
class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.norm2(x))


class TinyViT(nn.Module):
    """A small vision transformer for 64 x 64 images: 8 x 8 patches, 4 blocks."""

    def __init__(self, n_classes=10, patch=8, dim=128, depth=4, heads=4):
        super().__init__()
        self.patch = patch
        self.embed = nn.Linear(3 * patch * patch, dim)
        self.pos = nn.Parameter(torch.zeros(1, (64 // patch) ** 2, dim))
        self.blocks = nn.Sequential(*[Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        p = self.patch
        x = x.unfold(2, p, p).unfold(3, p, p).permute(0, 2, 3, 1, 4, 5).flatten(3).flatten(1, 2)
        x = self.blocks(self.embed(x) + self.pos)
        return self.head(self.norm(x.mean(dim=1)))
```

Train it on the ground, as usual:

```python
EPOCHS = 15
torch.manual_seed(0)
vit = TinyViT().to(device)
opt = torch.optim.AdamW(vit.parameters(), lr=1e-3, weight_decay=0.05)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=EPOCHS * (len(train_idx) // 128))
for epoch in range(EPOCHS):
    vit.train()
    perm = train_idx[torch.randperm(len(train_idx))]
    for i in range(0, len(perm) - 127, 128):
        x, y = batch(perm[i:i + 128])
        if torch.rand(()) < 0.5:
            x = x.flip(3)                                  # random horizontal flip
        loss = F.cross_entropy(vit(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    print(f"epoch {epoch + 1}: loss {loss.item():.3f}")
vit.eval()


@torch.no_grad()
def evaluate(model):
    correct = 0
    for i in range(0, len(test_idx), 500):
        x, y = batch(test_idx[i:i + 500])
        correct += (model(x).argmax(1) == y).sum().item()
    return {"accuracy": correct / len(test_idx)}


print(f"digital accuracy: {evaluate(vit)['accuracy']:.2%}")
print(f"{sum(p.numel() for p in vit.parameters()):,} parameters")
```

```
epoch 1: loss 0.909
epoch 2: loss 0.614
epoch 3: loss 0.574
epoch 4: loss 0.518
epoch 5: loss 0.393
epoch 6: loss 0.310
epoch 7: loss 0.349
epoch 8: loss 0.222
epoch 9: loss 0.202
epoch 10: loss 0.151
epoch 11: loss 0.136
epoch 12: loss 0.087
epoch 13: loss 0.103
epoch 14: loss 0.070
epoch 15: loss 0.058
digital accuracy: 93.52%
564,362 parameters
```

## 7. A one-year mission

`run_mission` does what sections 2 to 5 did by hand, for a whole model. It converts the model's linear layers to analog tiles, programs them once, reads them at the paper's eight checkpoints (1 s, 1 h, 1 day, 1 week, 1 month, 3, 6 and 12 months) and calls your `evaluate` function at each. A `MissionConfig` describes the chip and its orbit; its defaults are the paper's nominal orbit (10⁻⁶ upsets per cell per day, 1 krad(Si) per year) on PCM.

Fly three chips: without protection, with drift compensation, and with drift compensation plus **recalibration**. Recalibration retrains only the digital parts of the network, the LayerNorm parameters and the `head`, on the 250 labeled images at every checkpoint; the analog weights are never rewritten. `calib_batches` gives the calibration batches and `loss_on_batch` the loss:

```python
from spacecim import mission as M

calibration = batch(calib_idx)
protections = {
    "no protection": dict(),
    "+ drift compensation": dict(drift_compensation=True),
    "+ recalibration": dict(drift_compensation=True, recalibrate=("layernorm", "head")),
}
missions = {}
for name, extra in protections.items():
    print(name)
    cfg = M.MissionConfig(device="pcm", device_kwargs={"g_max": 25.0}, **extra)
    missions[name] = M.run_mission(
        vit, cfg, seed=0, evaluate=evaluate,
        calib_batches=lambda gen: [calibration],
        loss_on_batch=lambda m, b: F.cross_entropy(m(b[0]), b[1]))
```

```
no protection
    t=   1s acc=0.9294 seu_hits=0 (8.6s)
    t=   1h acc=0.8581 seu_hits=0 (9.4s)
    t=   1d acc=0.7244 seu_hits=1 (9.7s)
    t=  1wk acc=0.6398 seu_hits=5 (7.7s)
    t=  1mo acc=0.5733 seu_hits=30 (6.0s)
    t=  3mo acc=0.5363 seu_hits=90 (5.0s)
    t=  6mo acc=0.4961 seu_hits=212 (4.8s)
    t= 12mo acc=0.4811 seu_hits=418 (5.0s)
+ drift compensation
    t=   1s acc=0.9278 seu_hits=0 (4.1s)
    t=   1h acc=0.9311 seu_hits=0 (4.1s)
    t=   1d acc=0.9298 seu_hits=1 (4.5s)
    t=  1wk acc=0.9261 seu_hits=5 (5.6s)
    t=  1mo acc=0.9220 seu_hits=30 (4.8s)
    t=  3mo acc=0.9230 seu_hits=90 (5.3s)
    t=  6mo acc=0.9209 seu_hits=212 (5.6s)
    t= 12mo acc=0.9211 seu_hits=418 (4.2s)
+ recalibration
    t=   1s acc=0.9276 seu_hits=0 (7.0s)
    t=   1h acc=0.9265 seu_hits=0 (8.5s)
    t=   1d acc=0.9272 seu_hits=1 (7.0s)
    t=  1wk acc=0.9261 seu_hits=5 (8.0s)
    t=  1mo acc=0.9252 seu_hits=30 (9.1s)
    t=  3mo acc=0.9259 seu_hits=90 (12.3s)
    t=  6mo acc=0.9167 seu_hits=212 (13.3s)
    t= 12mo acc=0.9215 seu_hits=418 (14.3s)
```

`run_mission` prints one line per checkpoint and returns them as a list of records (`t_label`, `accuracy`, `seu_hits`, ...). Plot the three missions:

```python
import matplotlib.pyplot as plt

for name, records in missions.items():
    plt.plot([r["t_label"] for r in records], [100 * r["accuracy"] for r in records], marker="o", label=name)
plt.axhline(100 * evaluate(vit)["accuracy"], color="gray", linestyle="--", label="digital")
plt.axhline(10, color="gray", linestyle=":", label="chance")
plt.xlabel("time in orbit")
plt.ylabel("test accuracy (%)")
plt.ylim(0, 100)
plt.legend()
plt.show()
```

![A small vision transformer on a PCM chip over one year in orbit](../figures/tutorial5_mission.png)

What the three missions show:

1. **No protection.** One second after programming the chip is within half a point of the digital network (92.9% against 93.5%). Then the PCM drift of section 2 sets in: 72% after a day, 48% after a year.
2. **Drift compensation** keeps the network at 92% for the whole year. One extra read per tile and checkpoint, no labels.
3. **Recalibration** adds nothing more here: after drift compensation, this small network has little left to win back.

How much each protection matters depends on the network. In the paper, Presto without protection falls to chance level (11%) within a year; drift compensation keeps 67%, and recalibration brings it back to 90%. Radiation barely shows in either: in the nominal orbit, the chip collects 418 upsets in a year, in about 1.1 million cells.

## 8. Other chips and orbits

Every setting of the paper is a field of `MissionConfig`:

| Field | Meaning | Example |
|---|---|---|
| `device`, `device_kwargs` | Memory technology | `"reram_cmo_diff"`, `{"g_max": 25.0, "g_min": 9.0}` |
| `seu_lambda` | Upsets per cell per day | `1e-4` (100 × nominal) |
| `tid` | Dose rate and its effect | `{"enabled": True, "dose_rate_krad_per_year": 100.0, "k_tid": 0.05}` |
| `thermal` | Operating temperature | `{"enabled": True, "T_op_C": 85.0}` |
| `drift_compensation` | Global drift compensation | `True` |
| `recalibrate` | Digital parameters to recalibrate in orbit | `("layernorm", "head")` or `("head",)` |
| `checkpoints` | Times to read the chip | `[("1d", 86400), ("1y", 31536000)]` |

The configurations of the paper are built in: `M.config_missions("E4")` returns the missions of configuration `E4` (PCM with all protections), each with its `MissionConfig` in `["cfg"]`. The list of configurations is in [Reproducing selected papers](../reproducing_the_papers.md#the-configurations).

## Things to try

1. Fly the mission on SONOS and on ReRAM (`device` and `device_kwargs` from section 3). Which one needs the fewest protections?
2. A hot satellite: `thermal={"enabled": True, "T_op_C": 85.0}`. Temperature speeds up PCM drift.
3. Recalibrate only the head: `recalibrate=("head",)`. How much do the LayerNorm parameters add?
4. The paper's third protection is **noise-aware training**: train the network with simulated chip noise before launch, so it tolerates the noise better. Add Gaussian noise to the weights of `vit` during training and fly it again.

## Reproducing the paper

The paper's case study uses Presto on the 13-band EuroSAT images and needs NVIDIA GPUs (about 3.5 hours on 8). The scripts that reproduce all its figures, the list of its configurations and the troubleshooting notes are in [Reproducing selected papers](../reproducing_the_papers.md#space-data-centers-coins-2026).
