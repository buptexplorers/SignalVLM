# SignalVLM — Example Data

A small, self-contained excerpt of the SignalVLM dataset, included so that the data format can be inspected and the loading code exercised without downloading the full release. Everything described below is what is actually in `ExampleData/`; counts are measured from the files, not from the paper 'SignalVLM: Multi-Modal Enhanced Vision-Language Model for Joint Signal Detection and Modulation Recognition'.

```
Note: the complete dataset of our study is currently in the public compliance review process involving confidential information and scientific research achievements of our affiliated institution. The full approval procedures have not been completed, so the complete dataset cannot be immediately released on public repositories for the time being. We are simultaneously advancing all review formalities, and it is expected that before the manuscript is accepted, we will finish all approval procedures, upload the complete de-identified research dataset to this GitHub public repository.
```

## What is included

| Item | Count |
|---|---|
| IQ waveforms (`bin/`) | **180** |
| Spectrogram images (`images/`) | **540** (= 180 waveforms × 3 STFT configurations) |
| YOLO label files (`labels/`) | **180** (one per waveform) |
| Annotation rows (`valid_annotations.jsonl`) | **540** (one per image) |
| Modulation classes | **18** |

The file name `valid_annotations.jsonl` indicates the validation split. This excerpt is single-target only: every waveform carries exactly one labelled signal.

## Directory layout

```
ExampleData/
├── bin/
│   ├── iq_data10301.npz
│   ├── iq_data10302.npz
│   └── ...
├── images/
│   ├── spectrogram_10301_win512_hop256.png
│   ├── spectrogram_10301_win1024_hop512.png
│   ├── spectrogram_10301_win2048_hop1024.png
│   └── ...
├── labels/
│   ├── 10301.txt
│   └── ...
└── valid_annotations.jsonl
```

Naming rule: each waveform has one integer ID (`10301` in the example). The IQ file is `iq_data<ID>.npz`, the label file is `<ID>.txt`, and each spectrogram is `spectrogram_<ID>_win<W>_hop<H>.png`, so the three artefacts of one waveform share the same ID.

## File formats

### `bin/iq_data<ID>.npz`

| Key | Shape / dtype | Meaning |
|---|---|---|
| `iq` | `(2, 50000)` float32 | I and Q rows of one 50 000-sample capture |
| `center_freq` | scalar float64 | receiver centre frequency in **Hz** (constant `1.02e9` throughout this excerpt) |
| `bandwidth` | scalar float64 | occupied-bandwidth estimate in **MHz** (0.001–38.9 in this excerpt) |
| `signal_center` | scalar float64 | signal centre frequency in **MHz** (1010–1030 in this excerpt) |

```python
import numpy as np
z = np.load("ExampleData/bin/iq_data10301.npz")
iq = z["iq"]                      # (2, 50000)
complex_iq = iq[0] + 1j * iq[1]
```

### `images/spectrogram_<ID>_win<W>_hop<H>.png`

RGB spectrogram of the same waveform, rendered from the STFT with `W` = window length and `H` = hop length. The shipped files are **610 × 609** RGBA; the original renderings are **640 × 640** (see Notes).

### `labels/<ID>.txt`

YOLO detection format, one line per target:

```
<class_id> <cx> <cy> <w> <h>
```

All coordinates are normalised to `[0, 1]`. `cx`, `cy` are the box centre and `w`, `h` its size, with **x = frequency axis and y = time axis**. Every file in this excerpt has exactly one line.

### `valid_annotations.jsonl`

One JSON object per image (540 rows):

```json
{
  "messages": [
    {"role": "user", "content": "<image>Identify all signal targets in this spectrogram, and annotate their positions and modulation types."},
    {"role": "assistant", "content": "The signal targets identified in this spectrogram are: 2FSK position: <boxstart>175,0,211,640<boxend>"}
  ],
  "images": ["images/spectrogram_10301_win512_hop256.png"]
}
```

The user turn is a fixed instruction; the assistant turn is the reference answer in `CLASS position: <boxstart>x1,y1,x2,y2<boxend>` form. Coordinates are integers in the **640 × 640** reference frame, origin at the top-left, `x1 < x2` and `y1 < y2`. In this excerpt every box spans the full time extent (`y1 = 0`, `y2 = 640`), i.e. the signals are continuous in time and the box only delimits their frequency band.

## Classes

The class IDs are consistent across all files in this excerpt (derived by pairing each label file with its annotation):

| ID | Class | Waveforms | ID | Class | Waveforms |
|---:|---|---:|---:|---|---:|
| 0 | DSB-AM | 10 | 9 | QPSK | 15 |
| 1 | FM | 6 | 10 | 8PSK | 13 |
| 2 | Single | 6 | 11 | OQPSK | 15 |
| 3 | Comb | 6 | 12 | 16QAM | 9 |
| 4 | Pulse | 11 | 13 | 64QAM | 14 |
| 5 | StepChirp | 8 | 14 | 2ASK | 13 |
| 6 | AWGN | 7 | 15 | 16APSK | 5 |
| 7 | RampChirp | 6 | 16 | 32QAM | 9 |
| 8 | BPSK | 10 | 17 | 2FSK | 17 |

Total 180 waveforms. The class balance here is an artefact of the small excerpt and is not representative of the full dataset. This is to showcase the hardware's capabilities, and only 15 types are applied in the final paper.

## STFT configurations

The full dataset renders each waveform with five configurations; this excerpt ships three:

| Suffix | Window (`nperseg`) | Hop (`noverlap`) |
|---|---:|---:|
| `win512_hop256` | 512 | 256 |
| `win1024_hop512` | 1024 | 512 |
| `win2048_hop1024` | 2048 | 1024 |

(Not shipped: `win256_hop192` and `win4096_hop3072`.) The three variants of one waveform always share the same class label; only the time–frequency resolution changes.

## Loading example

```python
import json
from pathlib import Path

import numpy as np
from PIL import Image

root = Path("ExampleData")
rows = [json.loads(line) for line in (root / "valid_annotations.jsonl").read_text(encoding="utf-8").splitlines()]

row = rows[0]
image_path = root / row["images"][0]
image = Image.open(image_path).convert("RGB")          # 610 x 609 as shipped
answer = row["messages"][1]["content"]

stem = image_path.stem.split("_")[1]                    # e.g. "10301"
labels = np.loadtxt(root / "labels" / f"{stem}.txt", ndmin=2)
cls_id, cx, cy, w, h = labels[0]
left, top = (cx - w / 2) * 640, (cy - h / 2) * 640
right, bottom = (cx + w / 2) * 640, (cy + h / 2) * 640
iq = np.load(root / "bin" / f"iq_data{stem}.npz")["iq"]
```

## Notes and caveats

1. **Images are downscaled.** The shipped PNGs are 610 × 609 while the annotations use a 640 × 640 frame. For pixel-accurate work either restore the 640 × 640 renderings from the IQ files or rescale coordinates by `610/640` and `609/640`.
2. **Single target per waveform.** The full dataset also contains waveforms with 2 or 3 simultaneous signals; this excerpt does not.
3. **Three of five STFT configurations** are included, so the multi-resolution setting can be inspected but not reproduced in full.
4. **Thin-band classes have degenerate text boxes.** All 18 `RampChirp` and 10 of 18 `Single` instances are annotated with `x1 == x2` (zero-width), because a near-vertical ridge rounds to a single frequency column. The YOLO files are not affected in the same way; clamp the width or drop these instances before computing IoU.
5. **Excerpt, not a benchmark split.** The counts here are much smaller than the full release (thousands of waveforms, five spectrograms each) and are not balanced.
