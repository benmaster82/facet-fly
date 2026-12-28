# Can the fly choose where to look?

An experiment next to facet: `facet.py` does not use any of it.

An object detector is slow, so it helps to show it only part of each frame. Can a model of the fly's visual system choose
that part as well as a classic motion filter, also when the camera moves? The idea comes from
[FlyRouter](https://arxiv.org/abs/2612.16211). The picture is divided into 8 × 6 cells and every method chooses 6 of them,
12.5% of the frame, using only the past.

**The answer.** With a moving camera, the system built around the fly's eye is level with the classic filter or slightly
ahead. With a still webcam it loses. And the simulated neurons are not what helps: the same system does better on the light
alone.

## What was compared

| Method | What it does |
|---|---|
| `classic` | difference between two frames, after undoing the camera's motion. No training, no memory |
| `pair_read` | the fly. The network sees the real view and the view predicted if only the camera had moved; a small trained network reads the difference in T4/T5, the motion detectors, and a tracker follows one object |
| `pair_t3_read` | the same, also reading T2, T2a and T3 |
| `pair_all_read` | the same, reading all these neurons and the light |
| `pair_eye_read` | the control: the light on the 721 ommatidia and no neurons. Same prediction, training and tracker |

`regions.py` also holds the simpler methods tried first, which did worse than `classic`.

## Results on real video

Share of the chosen area that falls on the target. In brackets, the difference from `classic` with its 95% interval,
resampling videos:

| | eight webcam recordings, still camera | 57 DAVIS videos, camera mostly moving |
|---|---|---|
| by chance, best possible | 21%, 86% | 16%, 67% |
| `classic` | **75.3%** | 39.4% |
| `pair_read` | 66.9% (-8.5; -12.4 to -4.6) | 42.8% (+3.4; 0.0 to +7.2) |
| `pair_t3_read` | 67.5% (-7.8; -11.5 to -3.9) | 43.4% (+4.1; +0.3 to +8.3) |
| `pair_all_read` | 68.7% (-6.6; -10.1 to -3.0) | 43.9% (+4.5; +0.8 to +8.9) |
| `pair_eye_read` (control) | 71.7% (-3.7; -7.4 to -0.5) | **46.0%** (+6.6; +2.6 to +11.2) |

- **Webcam.** One person brings eight objects to the camera or across the view. The target is the object or the hand, marked by eye
  in 167 frames before any method was run.
- **DAVIS.** The 60 training videos of [DAVIS 2017](https://davischallenge.org): people, animals, vehicles. The target is every
  annotated object; three videos have no usable frame. They were not used to train these readers or to choose settings.
- **Do the neurons help?** No. Every reader with neurons is behind the control on both sets, by 2 to 5 points. Adding
  T2, T2a and T3, and then the light, narrows the gap without closing it.

The rules were written down before each test. The first comparison on each set was `classic`, `pair_read` and the control; the
two richer readers came later, on videos already used, so their figures are a comparison and not a new confirmation.

## Results on made-up clips

A textured square on a textured background, 20 clips of 3 s per scene. Part of the object inside the chosen cells:

| | still camera | pan | pan + shake | pan + roll | pan + parallax |
|---|---|---|---|---|---|
| `classic` | 100% | 100% | 100% | 100% | 87.9% |
| `pair_read` | 99.8% | 99.8% | 99.9% | 99.9% | **99.3%** |
| `pair_eye_read` (control) | 99.9% | 99.9% | 99.9% | 99.9% | **99.1%** |

Parallax, nearer things moving faster than the background, is where one estimate of the camera's motion is not enough and
memory and training pay. These clips did not predict the webcam result.

## Limits

- One person, one webcam and two backgrounds for the still camera; no moving webcam of our own.
- No method is good on DAVIS: six cells always in the middle, looking at nothing, get 34%.
- `classic` has neither training nor a tracker, so this is not a comparison at equal means.
- The tracker follows one object and always points somewhere, even when nothing moves.
- This says that these simulated neurons, read and trained this way, do not help. It does not say that they carry no
  information. FlyVis was trained to estimate motion, not to find objects.

## Run it

From the root of the repository, after facet's installation (the fly's network, `models\flyvis.npz`, is needed; d1 is not):

```powershell
.venv\Scripts\python experiments\regions\regions_benchmark.py --camera auto --scenes object,both,shake,rotation,parallax --modes classic,pair_read,pair_eye_read --seeds 20
.venv\Scripts\python experiments\regions\regions_benchmark.py --video clip.mp4 --modes classic,pair_read --camera auto     # the chosen cells, drawn on a video of yours
.venv\Scripts\python experiments\regions\regions_train.py .cache\regions     # only to train the readers again: over an hour
```

Results go to `regions_out\`. The made-up clips can be reproduced exactly. The webcam test cannot: the recordings show a person
at home and are not published. The DAVIS videos are not included; their license is CC BY-NC.

| File | Contents |
|---|---|
| `regions.py` | the methods |
| `regions_benchmark.py` | the made-up clips and the comparison |
| `regions_scenes.py`, `regions_train.py` | the made-up webcam scenes and the training: 840 clips, no real video |
| `readout.npz` | the trained readers. They learned from FlyVis's activity and do not contain its weights |
| `tests/` | the tests |

## References

- FlyVis: Lappalainen et al., *Nature* 634 (2024). https://doi.org/10.1038/s41586-024-07939-3
- T2 and T3 and small objects: Keleş et al., *Cell Reports* 30 (2020). https://doi.org/10.1016/j.celrep.2020.01.061
- T3 and turning towards objects: Frighetto and Frye, *eLife* 12 (2023). https://doi.org/10.7554/eLife.83656
- DAVIS 2017: Pont-Tuset et al. (2017). https://arxiv.org/abs/1704.00675
