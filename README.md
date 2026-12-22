<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/pandora-mark-dark.svg"><img src="docs/pandora-mark-light.svg" width="72" alt="Pandora Lab"></picture></p>

<h1 align="center">facet</h1>
<p align="center"><b>A fly's eye, live, in your terminal.</b><br>Pandora Lab · <a href="https://benmaster82.github.io/facet-fly/">website</a></p>

facet shows your webcam through the eye of a fruit fly. A model of the fly's visual system, built from its
connectome, watches the camera in real time; when something moves or is about to hit, the fly raises an alarm
and a small vision model, d1-2B running locally in [Pithos](https://github.com/benmaster82/Pithos), says what it
was. Everything runs on your own computer.

<p align="center"><img src="docs/screen-danger.png" alt="facet: a hand coming at the webcam, DANGER on while d1 is still looking" width="820"></p>
<p align="center"><img src="docs/screen-passage.png" alt="facet: T4/T5 above their limit and a PASSAGE alarm" width="820"></p>

Real screenshots of facet on a live webcam, in a lit room. Above, a hand comes at the camera: the Giant Fiber
peaks at 1.0, above its 0.8 limit, and DANGER is on at once, while d1 is still looking (a second later it said
hand, 97%). Below, something crosses the view: T4/T5 rise above their limit (PASSAGE) and d1 says face. Each
column of the eye is coloured by the direction of motion its T4/T5 cells see, and the squares are the LPLC2
cells, brighter when they fire. d1's answers are what it really said.

## Who it is for

- **Science communicators, museums and exhibitions**: a live, hands-on way to show how an insect sees. Wave a
  hand and watch the motion detectors light up in the direction you moved; bring a dark object close fast and
  the escape neuron fires.
- **Teachers and students**: neuroscience, biology and computer vision courses. `--json --stream` gives real
  data from a connectome-constrained model on real scenes, ready for exercises.
- **Researchers**: a quick testbed for looming, ON/OFF pathways and escape timing on natural video, before
  more careful work.
- **Developers interested in local AI**: an example of a fast, cheap detector deciding *when* to look and a
  larger model deciding *what* it sees, all on one laptop.
- **Makers and artists**: JSON output and custom labels make it easy to plug into installations and other
  programs.

It is **not** a security or surveillance product: a motion sensor costing a few euros detects movement far more
cheaply, and d1 can only choose among the labels you give it.

## How it works

```
webcam ─► 721 ommatidia ─► T4/T5 ─────────────────────────► PASSAGE ─┐
          (FlyVis)         motion detectors, 8 subtypes                ├─► d1-2B on Pithos: "what is it?"
                           └─► 37 LPLC2 ─► Giant Fiber ───► DANGER  ───┘
                               looming     escape neuron
```

1. **The eye.** Each camera frame (centre square) is stretched over the fly's 150° field of view and sampled by
   its 721 ommatidia.
2. **The optic lobe.** [FlyVis](https://github.com/TuragaLab/flyvis) model 0 (Lappalainen et al., Nature 2024)
   simulates about 45,000 neurons of 65 types, wired from the connectome, every 20 ms. It ends at T4 and T5, the
   motion detectors: T4 sees brightening edges (ON), T5 darkening ones (OFF), each in four directions.
3. **Passage.** When T4/T5 activity rises above its rest level, something is moving.
4. **Danger.** Our construction on top of FlyVis: 37 LPLC2 cells, looming detectors with four arms that respond
   only when edges move outward in all directions at once (Klapoetke et al., Nature 2017), feed the Giant Fiber
   with the number of synapses measured in the [FlyWire](https://flywire.ai) connectome (v783). The Giant Fiber
   is the neuron of the fly's fastest escape (von Reyn et al., Nature Neuroscience 2014); when it crosses its
   threshold, something is about to hit, and the alarm is given there and then, as a reflex. Danger takes priority
   over passage.
5. **What was it.** At the alarm's peak the frame is cropped around what changed and sent to
   [d1-2B](https://huggingface.co/LiquidAI/d1-2B), Liquid AI's decision model, served by Pithos on the GPU. d1
   picks one of your labels and gives the probability of each.

The fly does not wait for d1. It runs on the CPU, keeps watching while d1 looks (about a second) and raises new alarms
meanwhile; a danger can follow another after a second, a passage after two. d1 takes one picture at a time and one more
can wait: when a newer alarm needs that place, the older one is reported as `d1_busy`, without a name. If the computer cannot keep up, the fly skips 100 ms of video rather than fall behind, and the
screen says how much it skipped.

## Requirements

| | |
|---|---|
| System | Windows 10 or 11 (the camera is read through DirectShow) |
| GPU | only for d1, through Pithos (Vulkan). The fly runs on the CPU. Without a GPU d1 runs on the CPU too, and answers more slowly |
| Camera | any webcam, any resolution (the first one found; `--list-cameras` to see them, `--camera "Name"` to choose) |
| Python | 3.12 |
| Disk | d1-2B 1.5 GB and a few hundred MB of Python packages. Converting the fly needs a few GB more under `.cache`, which can then be deleted |
| Pithos | from its [releases page](https://github.com/benmaster82/Pithos/releases), or built from source |

Measured on the reference laptop (Intel i5-10500H, GTX 1650 Max-Q 4 GB): the fly takes about 0.34 s per second of video
on one CPU core (measured in a virtual machine on that laptop), d1 about 1.1 s per picture.

## Install

```powershell
git clone https://github.com/benmaster82/facet-fly.git facet
cd facet
powershell -ExecutionPolicy Bypass -File setup.ps1
```

`setup.ps1` does steps 1–3; each can also be done by hand:

1. **Python environment**: `py -3.12 -m venv .venv`, then `.venv\Scripts\python -m pip install -r requirements.txt`
   (NumPy, SciPy, Pillow, PyAV for the camera).
2. **The fly**: `models\flyvis.npz`, FlyVis's trained network 0 as one sparse matrix. Making it is the only step that
   needs PyTorch and FlyVis, in an environment of its own that you can delete afterwards:

   ```powershell
   py -3.12 -m venv .cache\convert
   .cache\convert\Scripts\python -m pip install -r requirements-convert.txt
   $env:FLYVIS_ROOT_DIR = "$PWD\.cache\flyvis"      # official archive, SHA-256 71c78d40…281db1
   .cache\convert\Scripts\flyvis download-pretrained --skip_large_files
   .cache\convert\Scripts\python convert_fly.py
   ```

   Do not publish `flyvis.npz`: FlyVis states no license for its pretrained networks.
3. **d1-2B**: `d1-2B-Q4_K_M.gguf` and `mmproj-d1-2B-F16.gguf` from
   [LiquidAI/d1-2B-GGUF](https://huggingface.co/LiquidAI/d1-2B-GGUF) into `models\` (1.5 GB, license LFM1.0).
   Use the F16 projector: the Q8_0 one reads pictures a few percent off.
4. **Pithos**: download it from its releases page (or build it), then either put `pithos.exe` on the PATH, set
   `$env:FACET_PITHOS = "C:\path\to\pithos.exe"`, or pass `--pithos`. facet starts it on port 8096 and stops it
   on exit; a Pithos already serving d1 on that port is reused.
5. **Run**: `.venv\Scripts\python facet.py`

## Use

```powershell
python facet.py                                   # the eye; keys p (passage), d (danger), q (quit)
python facet.py --large                           # always the bigger eye
python facet.py --labels "cat, dog, bird"         # what d1 may answer; 'other' is added
python facet.py --labels-file labels.example.txt --question "What is in the garden?"
python facet.py --json                            # no screen: JSON lines, the reflex and then what it was
python facet.py --json --stream                   # plus the fly's signals every 100 ms
python facet.py --log alarms.jsonl                # keep the alarms while watching
```

| Option | |
|---|---|
| `--labels LIST`, `--labels-file FILE` | the answers d1 chooses from; in a file, one per line, `name: what it means` (d1 reads the meaning, facet prints the name) |
| `--question TEXT` | what d1 is asked (default: *What is the main object closest to the camera in this picture?*) |
| `--no-other` | do not add `other` to your labels |
| `--fusion` | d1 looks twice, the second time knowing what the fly felt (experimental, see below) |
| `--no-passage`, `--no-danger` | start with an alarm off |
| `--threshold`, `--passage` | Giant Fiber level for danger (0.8), T4/T5 rise for a passage (0.008) |
| `--camera NAME` | DirectShow camera name (default: the first one found) |
| `--list-cameras` | list the cameras found and exit |
| `--video FILE` | watch a video file instead of the camera, at its real speed |
| `--large`, `--small` | always the large or the small eye (default: the one that fits) |
| `--record FILE` | also save the first 30 s seen by the fly, as an .mp4 video |
| `--save DIR` | save each alarm's picture (off by default: nothing is stored) |
| `--json`, `--stream`, `--log FILE` | machine-readable output, see below |
| `--pithos`, `--model`, `--mmproj`, `--port` | where Pithos and d1 are |

### The screen

- **The bar at the top** says it all: *Watching*, blue for a passage, red for a danger. The alarm shows at once; the
  object's name follows when d1 has looked, and stays for 3 seconds.
- **Eye**: the 721 columns as a hexagon of coloured blocks. Each column takes the colour of the direction its T4/T5
  cells see moving (legend under the eye); the 37 LPLC2 cells light up white. The large eye is used when the window has
  room for it (about 127 x 40 characters).
- **Signals**, the last seconds: motion (T4/T5 above rest), looming (LPLC2) and escape (the Giant Fiber). For motion and
  escape half way up is the alarm's limit, and what is over it is red; the scale tightens towards the top, so a strong
  signal never leaves the plot.
- **Circuit**: T4 (ON) and T5 (OFF), each subtype with the direction it prefers in this model. Dark objects drive T5
  more, which is why they trigger danger more easily. *Flow* is the motion summed over the eye; *Looming* is where the
  most active LPLC2 cell looks (degrees right, degrees up).
- **Alarms**: the log, with d1's answer, how sure it is and how long it took.

In a small window the parts that do not fit are left out.

### JSON

Status and errors go to stderr, so stdout carries only JSON lines. Every alarm gives two, with the same `id`. The
reflex, at once:

```json
{"event": "reflex", "id": 7, "time": "2026-12-22T15:42:07.310", "kind": "danger", "signal": 0.874, "camera_s": 42.1,
 "delay_s": 0.02, "camera_fps": 30.0, "brightness": 121,
 "fly": {"...": 0}}
```

Then, when d1 has looked, what it was:

```json
{"event": "identified", "id": 7, "time": "2026-12-22T15:42:08", "kind": "danger", "signal": 1.552, "camera_s": 42.2,
 "fly": {"t4t5": {"T4a": 0.05, "T4b": 0.30, "...": 0}, "on_share": 0.37,
         "translation": [-0.40, 0.10], "expansion": 0.21, "rotation": 0.01,
         "lplc2_active": 3, "lplc2_hotspot": {"azimuth_deg": 19.2, "elevation_deg": -32.2},
         "giant_fiber_rise_ms": 120},
 "d1": {"label": "hand", "p": 0.86, "top": [["hand", 0.86], ["clothing", 0.05], ["face", 0.03]]},
 "latency_s": 0.9}
```

Act on `reflex`; use `identified` to know what it was. `signal` and `camera_s` are those of the threshold in the first
and of the peak in the second. `delay_s` is the time between the camera's frame and the reflex. A passage is confirmed
0.4 s after its peak, once it is clear that nothing is approaching.

With `--stream`, every 100 ms: `camera_s`, `passage`, `giant_fiber` and the same fields as `fly` above.

Example, in PowerShell: `python facet.py --json | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { $_.event -eq 'reflex' -and $_.kind -eq 'danger' }`.

### Fusion (experimental)

By default d1 sees only a still picture. With `--fusion` it looks twice:

1. at the close-up alone, as usual (`d1` in the JSON);
2. at the whole view and the close-up, with the fly's report in words as `state`, for example *something dark is
   approaching the camera fast, in the lower right part of the view*. It names the object again and says whether
   a solid object is really there.

The alarm then carries a `fusion` field:

```json
"fusion": {"verdict": "confirmed", "real": 0.94, "label": "hand", "p": 0.91, "state": "The first picture is..."}
```

`rejected`: d1 thinks nothing solid is there (`real` up to 0.3). `confirmed`: `real` from 0.7 and the same label
twice. `uncertain`: anything else. `unavailable`: the second pass gave no usable answer. No alarm is ever
suppressed. These thresholds are starting points, not measured, and whether fusion improves the answers has not
been measured either. The second pass takes longer than the first, so more alarms
find d1 busy.

## Files

| | |
|---|---|
| `facet.py` | the terminal, the alarms, d1 through Pithos |
| `fly_stream.py` | the fly as a child process: frames in, signals out |
| `fly.py` | FlyVis model 0 as a sparse matrix, the eye, LPLC2 and the Giant Fiber |
| `convert_fly.py` | makes that matrix from FlyVis's trained network, once |
| `data/lplc2-calibration.npz` | preferred direction and selectivity of each T4/T5 subtype in FlyVis's 50 networks, measured with moving edges |
| `data/lplc2-to-gf.csv` | LPLC2 → Giant Fiber synapses, FlyWire v783 |
| `labels.example.txt` | an example of custom labels |
| `CITATIONS.bib` | the works facet is built on, in BibTeX |
| `docs/index.html` | the project's landing page |
| `tests/` | tests of facet's pure functions (alarms, crop, labels, camera frames) and of the fly's equations; no GPU or camera needed |

If the fly or Pithos stops, facet says why: the fly's last error lines, or the end of `.cache/pithos.log`.

### Tests

```
pip install numpy scipy pillow av pytest
python -m pytest tests
```

They also run on every push, on Windows and Linux (`.github/workflows/tests.yml`).

## Honest limits

- FlyVis is a model of the fly's optic lobe, validated on known neuron properties, not a recording from flies.
- LPLC2 and the Giant Fiber are our construction on FlyVis's T4/T5 and FlyWire's synapse counts; LC4, the Giant
  Fiber's second visual input, is not modelled. The danger threshold (0.8) was chosen on a handful of webcam
  clips: approaches peaked at 1.0–2.3, the worst control (a fast pass close to the lens) at 0.7.
- The fly counts 30 pictures a second. In little light many webcams drop to 10 or 15: motion then looks two or three
  times faster than it is. The screen shows the camera's real rate, in amber when it is low; more light helps.
- In the dark the camera's noise looks like motion. When the picture's mean brightness is under 32 (of 255) the limit for
  a passage rises in proportion, and the screen says *too dark*: only larger movements are then reported. The limit for
  danger does not change. This was set on simulated noise, after an hour in a dark room had given ten false passages a
  minute.
- The webcam sees about 60°, the fly 150°: the picture is stretched over the eye, so angles are not the fly's.
- The Giant Fiber reacts to fast approaches of dark objects; slow or light ones often stay below threshold, as in
  real flies, whose slower escapes do not use it.
- d1 picks one of the labels it is given; something not in the list becomes `other` or the closest label.

## Citations

If you use facet in teaching, an exhibition or a publication, please cite the work it is built on. All
entries, with BibTeX, are in [`CITATIONS.bib`](CITATIONS.bib); metadata from Crossref and from the authors'
own pages.

**The fly's visual system.** [FlyVis](https://github.com/TuragaLab/flyvis), cited as its authors ask:

- Lappalainen, J. K., Tschopp, F. D., Prakhya, S., McGill, M., Nern, A., Shinomiya, K., Takemura, S., Gruntman,
  E., Macke, J. H. & Turaga, S. C. Connectome-constrained networks predict neural activity across the fly visual
  system. *Nature* 634, 1132–1140 (2024). https://doi.org/10.1038/s41586-024-07939-3

**The connectome.** [FlyWire](https://codex.flywire.ai/about_flywire) asks every user to co-cite Dorkenwald et
al. and Schlegel et al., and to credit the papers behind the data used. facet uses synapses and connectivity of
release v783 (synapses predicted before July 2025) and cell type annotations:

- Dorkenwald, S., Matsliah, A., Sterling, A. R. et al. Neuronal wiring diagram of an adult brain. *Nature* 634,
  124–138 (2024). https://doi.org/10.1038/s41586-024-07558-y
- Schlegel, P., Yin, Y., Bates, A. S. et al. Whole-brain annotation and multi-connectome cell typing of
  Drosophila. *Nature* 634, 139–152 (2024). https://doi.org/10.1038/s41586-024-07686-5
- Zheng, Z., Lauritzen, J. S., Perlman, E. et al. A complete electron microscopy volume of the brain of adult
  Drosophila melanogaster. *Cell* 174, 730–743.e22 (2018). https://doi.org/10.1016/j.cell.2018.06.019
- Buhmann, J., Sheridan, A., Malin-Mayor, C. et al. Automatic detection of synaptic partners in a whole-brain
  Drosophila electron microscopy data set. *Nature Methods* 18, 771–774 (2021).
  https://doi.org/10.1038/s41592-021-01183-7
- Heinrich, L., Funke, J., Pape, C., Nunez-Iglesias, J. & Saalfeld, S. Synaptic cleft segmentation in
  non-isotropic volume electron microscopy of the complete Drosophila brain. *MICCAI 2018*, LNCS, 317–325
  (2018). https://doi.org/10.1007/978-3-030-00934-2_36
- Matsliah, A., Yu, S., Kruk, K. et al. Neuronal parts list and wiring diagram for a visual system. *Nature* 634,
  166–180 (2024). https://doi.org/10.1038/s41586-024-07981-1

The v783 connectivity comes from the export of Shiu et al. ([philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model)),
whose whole-brain model also gives the Giant Fiber's 20 ms time constant, and the annotations from
[flyconnectome/flywire_annotations](https://github.com/flyconnectome/flywire_annotations):

- Shiu, P. K., Sterne, G. R., Spiller, N., Franconville, R., Sandoval, A. et al. A Drosophila computational brain
  model reveals sensorimotor processing. *Nature* 634, 210–219 (2024). https://doi.org/10.1038/s41586-024-07763-9

**LPLC2 and the Giant Fiber.**

- Klapoetke, N. C., Nern, A., Peek, M. Y., Rogers, E. M., Breads, P., Rubin, G. M., Reiser, M. B. & Card, G. M.
  Ultra-selective looming detection from radial motion opponency. *Nature* 551, 237–241 (2017).
  https://doi.org/10.1038/nature24626
- von Reyn, C. R., Breads, P., Peek, M. Y., Zheng, G. Z., Williamson, W. R., Yee, A. L., Leonardo, A. & Card,
  G. M. A spike-timing mechanism for action selection. *Nature Neuroscience* 17, 962–970 (2014).
  https://doi.org/10.1038/nn.3741

**The vision model.** [d1-2B](https://huggingface.co/LiquidAI/d1-2B) and
[its GGUF files](https://huggingface.co/LiquidAI/d1-2B-GGUF), cited as Liquid AI asks:

- Liquid AI. Open d1: Edge decision models for text, vision, and audio. *Liquid AI Blog* (2026).
  https://www.liquid.ai/blog/open-d1

**The inference engine.** [Pithos](https://github.com/benmaster82/Pithos), which serves d1 on the GPU.

## License and terms

facet's code is under the MIT License (`LICENSE`). facet does not redistribute models: `setup.ps1` downloads
them, and they keep their own terms.

- **FlyVis**: code under the MIT License, Copyright (c) 2023 Janne K. Lappalainen, Fabian D. Tschopp, Mason
  McGill, Jakob H. Macke, Srinivas C. Turaga. No separate license is stated for the pretrained networks.
- **FlyWire**: no license for the connectome data is stated on its pages; credit it as above, and ask
  flywire@princeton.edu for questions on data credits. `data/lplc2-to-gf.csv` holds synapse counts derived from
  release v783.
- **d1-2B**: [LFM Open License v1.0](https://huggingface.co/LiquidAI/d1-2B/blob/main/LICENSE) (Liquid AI, Inc.).
  Its rights for commercial use are conditioned on annual revenue below 10 million US dollars; read the license
  before using facet commercially.
