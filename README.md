<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/pandora-mark-dark.svg"><img src="docs/pandora-mark-light.svg" width="72" alt="Pandora Lab"></picture></p>

<h1 align="center">facet</h1>

<p align="center"><b>Real-time motion and collision alarms from a model of the fruit fly's visual system.</b></p>

<p align="center">
<a href="https://github.com/benmaster82/facet-fly/actions/workflows/tests.yml"><img src="https://github.com/benmaster82/facet-fly/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests"></a>
<img src="https://img.shields.io/badge/python-3.12-3776ab" alt="Python 3.12">
<img src="https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-555" alt="Windows 10 and 11">
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2ea44f" alt="MIT License"></a>
<a href="https://doi.org/10.5281/zenodo.25595249"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25595249-1f6feb" alt="DOI 10.5281/zenodo.25595249"></a>
</p>

<p align="center"><a href="https://benmaster82.github.io/facet-fly/">Website</a> · <a href="#quick-start">Quick start</a> · <a href="#usage">Usage</a> · <a href="#json-output">JSON output</a> · <a href="#limitations">Limitations</a> · <a href="#citations">Citations</a></p>

facet watches a webcam through a connectome-based model of the fly's visual system, about 45,000 simulated neurons
running on the CPU. When something moves across the view, or is about to hit the camera, the fly raises an alarm at
once. A small vision model, d1-2B, then says what it was. Everything runs locally, and no picture is stored unless you
ask for it.

<p align="center"><img src="docs/screen-danger.png" alt="facet: a hand coming at the webcam, DANGER on while d1 is still looking" width="820"></p>
<p align="center"><sub><b>Danger.</b> A hand comes at the camera. The Giant Fiber peaks at 1.0, above its 0.8 limit, and the alarm is on while d1 is still looking; a second later it said <i>hand</i>, 97%.</sub></p>

<p align="center"><img src="docs/screen-passage.png" alt="facet: T4/T5 above their limit and a PASSAGE alarm" width="820"></p>
<p align="center"><sub><b>Passage.</b> Something crosses the view. The motion detectors rise above their limit and d1 says <i>face</i>. Both are real screenshots from a live webcam, with d1's answers as it gave them.</sub></p>

facet was tested in a [report on Zenodo](https://doi.org/10.5281/zenodo.25595249), together with
[fly-corridor](https://github.com/benmaster82/fly-corridor), a simulated benchmark of the same idea: a fast fly-like
reflex next to a slow AI model.

## Features

- **A reflex, then a name.** The alarm does not wait for the vision model: the fly keeps watching while d1 looks.
- **Two alarms.** *Passage* for something moving across the view, *danger* for something large and fast close to the
  camera, meant for approaches ([it also fires on other things](#limitations)).
- **A live view of the fly's eye** in the terminal: 721 columns coloured by the direction of motion they see.
- **Your own labels.** d1 chooses among the names you give it.
- **Machine-readable output.** JSON lines for alarms and, optionally, the fly's signals every 100 ms.

facet is meant for science communication, teaching, research prototypes and local-AI projects. It is **not** a security
or surveillance product: a motion sensor costing a few euros detects movement far more cheaply, and d1 can only choose
among the labels you give it.

## Requirements

| Component | Needed |
|---|---|
| System | Windows 10 or 11 (the camera is read through DirectShow) |
| Python | 3.12, with the `py` launcher |
| Camera | any webcam, any resolution |
| GPU | optional, used only by d1 through Vulkan; without one d1 runs on the CPU and answers more slowly |
| Disk | 1.5 GB for d1-2B and a few hundred MB of Python packages; a few GB more during installation |
| [Pithos](https://github.com/benmaster82/Pithos) | the inference engine that serves d1, from its [releases page](https://github.com/benmaster82/Pithos/releases) or built from source |

## Quick start

```powershell
git clone https://github.com/benmaster82/facet-fly.git facet
cd facet
powershell -ExecutionPolicy Bypass -File setup.ps1
```

`setup.ps1` creates the Python environment, converts the fly's network and downloads d1-2B, checking its SHA-256. Then
download Pithos and start facet:

```powershell
.venv\Scripts\python facet.py --pithos C:\path\to\pithos.exe
```

`--pithos` is not needed if `pithos.exe` is on the PATH or `$env:FACET_PITHOS` holds its path. facet starts Pithos on
port 8096 and stops it on exit; a Pithos already serving d1 on that port is reused. When installation is finished, the
`.cache` folder can be deleted.

<details>
<summary><b>Manual installation</b></summary>

1. **Python environment** (NumPy, SciPy, Pillow, and PyAV for the camera):

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```

2. **The fly**: `models\flyvis.npz`, FlyVis's trained network 0 as one sparse matrix. This is the only step that needs
   PyTorch and FlyVis, in an environment of its own:

   ```powershell
   py -3.12 -m venv .cache\convert
   .cache\convert\Scripts\python -m pip install -r requirements-convert.txt
   $env:FLYVIS_ROOT_DIR = "$PWD\.cache\flyvis"      # official archive, SHA-256 71c78d40…281db1
   .cache\convert\Scripts\flyvis download-pretrained --skip_large_files
   .cache\convert\Scripts\python convert_fly.py
   ```

   Do not publish `flyvis.npz`: FlyVis states no license for its pretrained networks.
3. **d1-2B**: `d1-2B-Q4_K_M.gguf` and `mmproj-d1-2B-F16.gguf` from
   [LiquidAI/d1-2B-GGUF](https://huggingface.co/LiquidAI/d1-2B-GGUF) into `models\`. Use the F16 projector: the Q8_0 one
   reads pictures a few percent off.

</details>

## Usage

In the commands below, `python` stands for `.venv\Scripts\python`.

```powershell
python facet.py                                   # the live view
python facet.py --labels "cat, dog, bird"         # what d1 may answer; 'other' is added
python facet.py --labels-file labels.example.txt --question "What is in the garden?"
python facet.py --json                            # no screen, JSON lines only
python facet.py --json --stream                   # plus the fly's signals every 100 ms
python facet.py --log alarms.jsonl                # keep the alarms while watching
```

In the live view, `P` and `D` switch the passage and danger alarms on and off, and `Q` quits.

### Options

| Option | Description |
|---|---|
| **Camera and video** | |
| `--camera NAME` | DirectShow camera name (default: the first one found) |
| `--list-cameras` | list the cameras found and exit |
| `--video FILE` | watch a video file instead of the camera, at its real speed |
| `--record FILE` | also save the first 30 s seen by the fly, as an .mp4 video |
| **Alarms** | |
| `--threshold` | Giant Fiber level for danger (default 0.8) |
| `--passage` | T4/T5 rise for a passage (default 0.008) |
| `--no-passage`, `--no-danger` | start with that alarm off |
| **Identification** | |
| `--labels LIST` | the answers d1 chooses from, comma separated (default: 15 desk objects) |
| `--labels-file FILE` | the same, one per line, as `name: what it means` (d1 reads the meaning, facet prints the name) |
| `--question TEXT` | what d1 is asked (default: *What is the main object closest to the camera in this picture?*) |
| `--no-other` | do not add `other` to your labels |
| `--fusion` | d1 looks twice, the second time knowing what the fly felt ([experimental](#fusion-experimental)) |
| **Output** | |
| `--json`, `--stream`, `--log FILE` | [machine-readable output](#json-output) |
| `--save DIR` | save each alarm's picture (off by default) |
| `--large`, `--small` | always the large or the small eye (default: the one that fits) |
| **Models** | |
| `--pithos`, `--model`, `--mmproj`, `--port` | where Pithos and d1 are |

### Reading the screen

| Panel | What it shows |
|---|---|
| Top bar | *Watching*, blue for a passage, red for a danger. The alarm shows at once; the object's name follows and stays for 3 seconds |
| Eye | the 721 columns, each in the colour of the direction its T4/T5 cells see moving; the squares are the 37 LPLC2 cells, brighter when they fire |
| Signals | the last seconds of motion (T4/T5 above rest), looming (LPLC2) and escape (Giant Fiber). For motion and escape the alarm's limit is half way up, and what is over it is red |
| Circuit | T4 (ON) and T5 (OFF), each subtype with the direction it prefers. *Flow* is the motion summed over the eye; *Looming* is where the most active LPLC2 cell looks, in degrees right and up |
| Alarms | the log, with d1's answer, how sure it is and how long it took |

Panels that do not fit in the window are left out. The large eye needs about 127 × 40 characters.

## JSON output

With `--json`, stdout carries only JSON lines; status and errors go to stderr. Every alarm gives two events with the same
`id`. **Act on `reflex`; use `identified` to know what it was.**

The reflex, as soon as the threshold is crossed:

```json
{"event": "reflex", "id": 7, "time": "2026-12-22T15:42:07.310", "kind": "danger", "signal": 0.874,
 "camera_s": 42.1, "delay_s": 0.02, "camera_fps": 30.0, "brightness": 121,
 "fly": {"...": 0}}
```

The identification, when d1 has looked:

```json
{"event": "identified", "id": 7, "time": "2026-12-22T15:42:08", "kind": "danger", "signal": 1.552,
 "camera_s": 42.2,
 "fly": {"t4t5": {"T4a": 0.05, "T4b": 0.30, "...": 0}, "on_share": 0.37,
         "translation": [-0.40, 0.10], "expansion": 0.21, "rotation": 0.01,
         "lplc2_active": 3, "lplc2_hotspot": {"azimuth_deg": 19.2, "elevation_deg": -32.2},
         "giant_fiber_rise_ms": 120},
 "d1": {"label": "hand", "p": 0.86, "top": [["hand", 0.86], ["clothing", 0.05], ["face", 0.03]]},
 "latency_s": 0.9}
```

| Field | Meaning |
|---|---|
| `signal`, `camera_s` | the value and the camera time, at the threshold in `reflex` and at the peak in `identified` |
| `delay_s` | time between the camera's frame and the reflex |
| `d1` | the chosen label, its probability and the runners-up |

A passage is confirmed 0.4 s after its peak, once it is clear that nothing is approaching. With `--stream`, a line every
100 ms carries `camera_s`, `passage`, `giant_fiber` and the same fields as `fly` above.

Example: only the danger reflexes, in PowerShell.

```powershell
python facet.py --json | ForEach-Object { $_ | ConvertFrom-Json } |
    Where-Object { $_.event -eq 'reflex' -and $_.kind -eq 'danger' }
```

## How it works

```
webcam ─► 721 ommatidia ─► T4/T5 ────────────────────► PASSAGE ─┐
          (FlyVis)         motion detectors                     ├─► d1-2B: "what is it?"
                           └─► 37 LPLC2 ─► Giant Fiber ─► DANGER ┘
                               looming     escape neuron
```

1. **Eye.** The centre square of each frame is stretched over the fly's 150° field of view and sampled by its 721
   ommatidia.
2. **Optic lobe.** [FlyVis](https://github.com/TuragaLab/flyvis) model 0 (Lappalainen et al., 2024) simulates about
   45,000 neurons of 65 types, wired from the connectome, every 20 ms. Its outputs here are T4 and T5, the motion
   detectors: T4 sees brightening edges (ON), T5 darkening ones (OFF), each in four directions.
3. **Passage.** T4/T5 activity rises above its rest level: something is moving.
4. **Danger.** Our construction on top of FlyVis. 37 LPLC2 cells, looming detectors that respond only when edges move
   outward in all directions at once (Klapoetke et al., 2017), feed the Giant Fiber, the neuron of the fly's fastest
   escape (von Reyn et al., 2014), with the synapse counts measured in the [FlyWire](https://flywire.ai) connectome
   (v783). When it crosses its threshold the alarm is given there and then. Danger takes priority over passage.
5. **Identification.** The frame at the alarm's peak is cropped around what changed and sent to
   [d1-2B](https://huggingface.co/LiquidAI/d1-2B), Liquid AI's decision model, which picks one of your labels and gives
   the probability of each.

While d1 is busy the fly keeps raising alarms: a danger can follow another after one second, a passage after two. d1
takes one picture at a time and one more can wait; when a newer alarm needs that place, the older one is reported as
`d1_busy`, without a name. If the computer cannot keep up, the fly skips 100 ms of video rather than fall behind, and
the screen says how much it skipped.

### Fusion (experimental)

By default d1 sees only a still picture. With `--fusion` it looks twice: first at the close-up alone, as usual; then at
the whole view and the close-up, with the fly's report in words, for example *something dark is approaching the camera
fast, in the lower right part of the view*. The second time it names the object again and says whether a solid object is
really there. The `identified` event then carries a `fusion` field:

```json
"fusion": {"verdict": "confirmed", "real": 0.94, "label": "hand", "p": 0.91,
           "state": "The first picture is..."}
```

| Verdict | When |
|---|---|
| `confirmed` | `real` from 0.7 and the same label twice |
| `rejected` | `real` up to 0.3: d1 thinks nothing solid is there |
| `uncertain` | anything else |
| `unavailable` | the second pass gave no usable answer |

No alarm is ever suppressed. The second pass takes longer than the first, so more alarms find d1 busy.

**In our tests fusion did not help.** On the same pictures, d1 named the right object as often with the fly's report as
without it: 39 of 46 alarms both ways on composed clips, 20 against 22 of 91 on a real webcam. `real` did not tell
shadows from objects either (0.78 on average for 15 shadows, 0.77 for the objects), so `confirmed` should not be trusted.
The option stays for experiments.

## Performance

Reference laptop: Intel Core i5-10500H, NVIDIA GTX 1650 Max-Q 4 GB.

| Part | Cost |
|---|---|
| The fly, one CPU core | about 0.34 s per second of video (measured in a virtual machine on that laptop) |
| d1-2B, on the GPU | about 1.1 s per picture |

## Limitations

- **A model, not a recording.** FlyVis models the fly's optic lobe and is validated on known neuron properties.
- **The danger circuit is ours.** LPLC2 and the Giant Fiber are built on FlyVis's T4/T5 and FlyWire's synapse counts.
  LC4, the Giant Fiber's second visual input, is not modelled.
- **Danger is not only approaches.** In a guided webcam session with eight objects, danger fired within 4.5 s of the cue
  for 18 of 24 approaches, but also for 10 of 16 sideways passes and 3 of 4 changes of light. The gestures were cued, not
  timed, so these are rough figures. The 0.8 threshold came from a few cleaner clips, where approaches peaked at 1.0–2.3
  and the fastest sideways pass at 0.7.
- **Slow or light objects can be missed.** The Giant Fiber reacts to fast approaches of dark objects, as in real flies,
  whose slower escapes do not use it.
- **Low light slows the camera.** The fly counts 30 pictures a second, but many webcams drop to 10 or 15 in little light:
  motion then looks two or three times faster than it is. The screen shows the camera's real rate, in amber when low.
- **Darkness hides small movements.** The camera's noise looks like motion: an hour in a dark room gave ten false
  passages a minute. When the picture's mean brightness is under 32 (of 255) the passage limit rises in proportion and the
  screen says *too dark*, but this is not enough: a later test in the dark still gave about eight a minute. Use facet with
  the light on.
- **Angles are not the fly's.** The webcam sees about 60°, the fly 150°: the picture is stretched over the eye.
- **d1 only knows your labels.** Something not in the list becomes `other` or the closest label.

## Development

| Path | Contents |
|---|---|
| `facet.py` | the terminal, the alarms, d1 through Pithos |
| `fly_stream.py` | the fly as a child process: frames in, signals out |
| `fly.py` | FlyVis model 0 as a sparse matrix, the eye, LPLC2 and the Giant Fiber |
| `convert_fly.py` | makes that matrix from FlyVis's trained network, once |
| `data/lplc2-calibration.npz` | preferred direction and selectivity of each T4/T5 subtype in FlyVis's 50 networks, measured with moving edges |
| `data/lplc2-to-gf.csv` | LPLC2 → Giant Fiber synapses, FlyWire v783 |
| `labels.example.txt` | an example of custom labels |
| `experiments/regions/` | [can the fly choose where to look?](experiments/regions/README.md) An experiment facet does not use: level with a classic filter when the camera moves, behind it with a still webcam |
| `docs/` | the website |
| `tests/` | tests of the alarms, crop, labels, camera frames and the fly's equations |

```powershell
pip install numpy scipy pillow av pytest
python -m pytest tests
```

The tests need no GPU, camera or model, and run on Windows and Linux at every push. If the fly or Pithos stops, facet
says why: the fly's last error lines, or the end of `.cache/pithos.log`.

## Citations

The report on facet and fly-corridor:

- Mallamaci, B. A fly-inspired reflex for a slow AI planner: a simulated benchmark, a wiring control, and what failed on a
  webcam. *Zenodo* (2026). https://doi.org/10.5281/zenodo.25595249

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

## License

facet is a Pandora Lab project by Benito Mallamaci. Its code is under the MIT License (`LICENSE`). facet does not redistribute models: `setup.ps1` downloads
them, and they keep their own terms.

- **FlyVis**: code under the MIT License, Copyright (c) 2023 Janne K. Lappalainen, Fabian D. Tschopp, Mason
  McGill, Jakob H. Macke, Srinivas C. Turaga. No separate license is stated for the pretrained networks.
- **FlyWire**: no license for the connectome data is stated on its pages; credit it as above, and ask
  flywire@princeton.edu for questions on data credits. `data/lplc2-to-gf.csv` holds synapse counts derived from
  release v783.
- **d1-2B**: [LFM Open License v1.0](https://huggingface.co/LiquidAI/d1-2B/blob/main/LICENSE) (Liquid AI, Inc.).
  Its rights for commercial use are conditioned on annual revenue below 10 million US dollars; read the license
  before using facet commercially.
