<p align="center"><img src="docs/pandora-mark.svg" width="72" alt="Pandora Lab"></p>

<h1 align="center">facet</h1>
<p align="center"><b>A fly's eye, live, in your terminal.</b><br>Pandora Lab</p>

facet shows your webcam through the eye of a fruit fly. A model of the fly's visual system, built from its
connectome, watches the camera in real time; when something moves or is about to hit, the fly raises an alarm
and a small vision model, d1-2B running locally in [Pithos](https://github.com/benmaster82/Pithos), says what it
was. Everything runs on your own computer.

```
            ▄▄███▄▄                         ▄█████▄
        ▄▄███████████▄▄                    ████████▀▄
    ▄▄███████████████████▄▄               █████████ █   Pandora Lab
▄▄███████████████████████████▄▄          ▄██████  ███   facet · a fly's eye, live
███████████████████████████████         ▄███████▄▄██▀   FlyVis on CUDA · d1-2B on Pithos
███████████████████████████████          ▀▀▀▀▀████▀
███████████████████████████████
███████████████████████████████         status  watching   skipped 0%
███████████████████████████████         keys    [p] passage ●  [d] danger ●  [q] quit
███████████████████████████████         d1 picks hand, face, phone, book, cup, ball, paper…
███████████████████████████████
▀█████████████████████████████▀         T4/T5  ▁▁▁▂▁▁▃▇▅▂▁▁▁▁▁  +0.004 / 0.008
   ▀▀█████████████████████▀▀            LPLC2  ▁▁▁▁▁▁▁▃█▂▁▁▁▁▁  3/37 active
       ▀▀█████████████▀▀                GF     ▁▁▁▁▁▁▁▂█▃▁▁▁▁▁  1.55 / 0.8
           ▀▀█████▀▀
               ▀                        T4 ON  →▄ ↗▁ ↑▁ ←▁    T5 OFF →█ ↑▁ ←▁ ↓▁
                                        ON share 37%   whole field ← 0.41  exp +0.21  rot +0.01
            → ↑ ← ↓                     LPLC2 hotspot az +19° el -32°

        DANGER → hand 86%               15:42:07  danger  1.552  → hand 86% 0.9 s
```
In the terminal each column of the eye is coloured by the direction of motion its T4/T5 cells see, and the LPLC2
cells glow white.

## Who it is for

- **Science communicators, museums and exhibitions**: a live, hands-on way to show how an insect sees. Wave a
  hand and watch the motion detectors light up in the direction you moved; bring a dark object close fast and
  the escape neuron fires.
- **Teachers and students**: neuroscience, biology and computer vision courses. `--json --stream` gives real
  data from a connectome-constrained model on real scenes, ready for exercises.
- **Researchers**: a quick testbed for looming, ON/OFF pathways and escape timing on natural video, before
  more careful work.
- **Developers interested in local AI**: an example of a fast, cheap detector deciding *when* to look and a
  larger model deciding *what* it sees, all on one laptop GPU.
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
   threshold, something is about to hit. Danger takes priority over passage.
5. **What was it.** At the alarm's peak the frame is cropped around what changed and sent to
   [d1-2B](https://huggingface.co/LiquidAI/d1-2B), Liquid AI's decision model, served by Pithos on the GPU. d1
   picks one of your labels and gives the probability of each.

While d1 looks (about a second), the fly closes its eyes; if the computer cannot keep up, the fly skips 100 ms
of video rather than fall behind, and the screen says how much it skipped.

## Requirements

| | |
|---|---|
| System | Windows 10 or 11 (the camera is read through DirectShow) |
| GPU | NVIDIA with 4 GB or more, driver 560 or newer (CUDA 12.6 for the fly, Vulkan for Pithos). Without one, both run on the CPU, but the fly falls behind real time |
| Camera | any webcam (`--camera "Name"`; the default is `HD Webcam`) |
| Python | 3.12 |
| Disk | about 6 GB: Python packages 4 GB, FlyVis models 0.8 GB, d1-2B 1.5 GB |
| Pithos | built from [github.com/benmaster82/Pithos](https://github.com/benmaster82/Pithos) |

Measured on the reference laptop (Intel i5-10500H, GTX 1650 Max-Q 4 GB): the fly at 0.31× real time on the GPU,
d1 about 0.9 s per picture, 3.2 GB of video memory for both.

## Install

```powershell
git clone <this repository> facet
cd facet
powershell -ExecutionPolicy Bypass -File setup.ps1
```

`setup.ps1` does steps 1–3; each can also be done by hand:

1. **Python environment**: `py -3.12 -m venv .venv`, then `.venv\Scripts\python -m pip install -r requirements.txt`
   (PyTorch for CUDA 12.6, FlyVis 1.2.0, PyAV for the camera).
2. **The fly**: FlyVis's pretrained networks, from its official archive (SHA-256 `71c78d40…281db1`):
   `$env:FLYVIS_ROOT_DIR = "$PWD\.cache\flyvis"; .venv\Scripts\flyvis download-pretrained --skip_large_files`.
   facet uses network 0.
3. **d1-2B**: `d1-2B-Q4_K_M.gguf` and `mmproj-d1-2B-F16.gguf` from
   [LiquidAI/d1-2B-GGUF](https://huggingface.co/LiquidAI/d1-2B-GGUF) into `models\` (1.5 GB, license LFM1.0).
   Use the F16 projector: the Q8_0 one reads pictures a few percent off.
4. **Pithos**: build it as its README explains, then either put `pithos.exe` on the PATH, set
   `$env:FACET_PITHOS = "C:\path\to\pithos.exe"`, or pass `--pithos`. facet starts it on port 8096 and stops it
   on exit; a Pithos already serving d1 on that port is reused.
5. **Run**: `.venv\Scripts\python facet.py`

## Use

```powershell
python facet.py                                   # the eye; keys p (passage), d (danger), q (quit)
python facet.py --large                           # a bigger eye
python facet.py --labels "cat, dog, bird"         # what d1 may answer; 'other' is added
python facet.py --labels-file labels.example.txt --question "What is in the garden?"
python facet.py --json                            # no screen: one JSON line per alarm
python facet.py --json --stream                   # plus the fly's signals every 100 ms
python facet.py --log alarms.jsonl                # keep the alarms while watching
```

| Option | |
|---|---|
| `--labels LIST`, `--labels-file FILE` | the answers d1 chooses from; in a file, one per line, `name: what it means` (d1 reads the meaning, facet prints the name) |
| `--question TEXT` | what d1 is asked (default: *What is the main object closest to the camera in this picture?*) |
| `--no-other` | do not add `other` to your labels |
| `--no-passage`, `--no-danger` | start with an alarm off |
| `--threshold`, `--passage` | Giant Fiber level for danger (0.8), T4/T5 rise for a passage (0.008) |
| `--camera NAME` | DirectShow camera name |
| `--save DIR` | save each alarm's picture (off by default: nothing is stored) |
| `--json`, `--stream`, `--log FILE` | machine-readable output, see below |
| `--pithos`, `--model`, `--mmproj`, `--port` | where Pithos and d1 are |

### The screen

- **The eye**: the 721 columns as a hexagon of coloured blocks. Each column takes the colour of the direction its
  T4/T5 cells see moving (legend `→ ↑ ← ↓` under the eye); the 37 LPLC2 cells light up white.
- **Signals**: T4/T5 above rest (passage), LPLC2, Giant Fiber, red above threshold.
- **T4 ON / T5 OFF**: the eight subtypes, each with the direction it prefers in this model. Dark objects drive
  T5 more, which is why they trigger danger more easily.
- **Whole field**: the flow summed over the eye, as wide-field cells would: translation, expansion and rotation
  about the centre. An object passing off-centre also gives some expansion; LPLC2 is the local looming detector.
- **LPLC2 hotspot**: where on the eye the most active LPLC2 cell looks (azimuth right/left, elevation up/down).
- **Under the eye**: the last alarm and d1's answer, for 3 seconds.

### JSON

Status and errors go to stderr, so stdout carries only JSON lines. An alarm:

```json
{"time": "2026-12-16T15:42:07", "kind": "danger", "signal": 1.552, "camera_s": 42.1,
 "fly": {"t4t5": {"T4a": 0.05, "T4b": 0.30, "...": 0}, "on_share": 0.37,
         "translation": [-0.40, 0.10], "expansion": 0.21, "rotation": 0.01,
         "lplc2_active": 3, "lplc2_hotspot": {"azimuth_deg": 19.2, "elevation_deg": -32.2},
         "giant_fiber_rise_ms": 120},
 "d1": {"label": "hand", "p": 0.86, "top": [["hand", 0.86], ["clothing", 0.05], ["face", 0.03]]},
 "latency_s": 0.9}
```

With `--stream`, every 100 ms: `camera_s`, `passage`, `giant_fiber` and the same fields as `fly` above.

Example, in PowerShell: `python facet.py --json | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object kind -eq danger`.

## Files

| | |
|---|---|
| `facet.py` | the terminal, the alarms, d1 through Pithos |
| `fly_stream.py` | the fly as a child process: frames in, signals out |
| `fly.py` | FlyVis model 0, LPLC2 and the Giant Fiber |
| `data/lplc2-calibration.npz` | preferred direction and selectivity of each T4/T5 subtype in FlyVis's 50 networks, measured with moving edges |
| `data/lplc2-to-gf.csv` | LPLC2 → Giant Fiber synapses, FlyWire v783 |
| `labels.example.txt` | an example of custom labels |
| `docs/index.html` | the project's landing page |

## Honest limits

- FlyVis is a model of the fly's optic lobe, validated on known neuron properties, not a recording from flies.
- LPLC2 and the Giant Fiber are our construction on FlyVis's T4/T5 and FlyWire's synapse counts; LC4, the Giant
  Fiber's second visual input, is not modelled. The danger threshold (0.8) was chosen on a handful of webcam
  clips: approaches peaked at 1.0–2.3, the worst control (a fast pass close to the lens) at 0.7.
- The webcam sees about 60°, the fly 150°: the picture is stretched over the eye, so angles are not the fly's.
- The Giant Fiber reacts to fast approaches of dark objects; slow or light ones often stay below threshold, as in
  real flies, whose slower escapes do not use it.
- d1 picks one of the labels it is given; something not in the list becomes `other` or the closest label.

## Related projects and references

- [FlyVis](https://github.com/TuragaLab/flyvis): Lappalainen et al., *Connectome-constrained networks predict
  neural activity across the fly visual system*, Nature 2024.
- [FlyWire](https://flywire.ai): Dorkenwald et al., *Neuronal wiring diagram of an adult brain*, Nature 2024;
  synapse counts from release v783.
- Klapoetke et al., *Ultra-selective looming detection from radial motion opponency*, Nature 2017 (LPLC2).
- von Reyn et al., *A spike-timing mechanism for action selection*, Nature Neuroscience 2014 (Giant Fiber
  escapes).
- Shiu et al., *A Drosophila computational brain model reveals sensorimotor processing*, Nature 2024 (the 20 ms
  membrane time constant).
- [d1-2B](https://huggingface.co/LiquidAI/d1-2B) and [its GGUF files](https://huggingface.co/LiquidAI/d1-2B-GGUF),
  Liquid AI.
- [Pithos](https://github.com/benmaster82/Pithos): the C inference engine that serves d1 on the GPU.

## License

facet's code is under the MIT License (`LICENSE`). The models and data it downloads keep their own terms: FlyVis
(see its repository), FlyWire data (see flywire.ai), d1-2B (LFM Open License v1.0).
