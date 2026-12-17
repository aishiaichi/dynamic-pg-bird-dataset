# Dynamic PG Bird Micro-Doppler Dataset

A dataset of **1000 synthetic complex bird radar responses** generated using a dynamic propagation graph (PG) model. The dataset varies wingbeat frequency, initial wingbeat phase, and body translation velocity to support micro-Doppler analysis and data augmentation for radar target recognition.

This dataset accompanies the study **“Dynamic Propagation Graph Modeling for Micro-Doppler Data Augmentation.”**

## Overview

The bird torso and wings are represented by three-dimensional scattering nodes. Body translation and wing rotation update the propagation geometry and the resulting complex frequency response, denoted by `H(f,t)`.

Each sample contains a complex frequency response rather than a spectrogram image or an ADC recording. The complex data support delay-domain processing and slow-time time–frequency analysis.

- **1000 samples**, numbered `001`–`1000`.
- **160 MHz bandwidth**, centered at **77 GHz**.
- **512 frequency points** and **256 slow-time samples** per response.
- **17 kHz slow-time sampling rate**, providing approximately **15 ms** per sample.
- Per-sample motion parameters provided in `sample_parameters.csv`.

These are synthetic realizations derived from a shared model and calibration reference, not 1000 independent radar measurements.

## Radar and Sampling Configuration

| Parameter | Value |
|---|---|
| Radar configuration | Monostatic |
| Frequency-band center | 77 GHz |
| Frequency limits | 76.92–77.08 GHz |
| Bandwidth | 160 MHz |
| Number of frequency points | 512 |
| Frequency spacing | 160 MHz / 511 ≈ 313.112 kHz |
| Slow-time sampling rate | 17 kHz |
| Slow-time sample spacing | 1 / 17,000 s ≈ 58.824 μs |
| Slow-time samples per response | 256 |
| First-to-last timestamp span | 255 / 17,000 s = 15 ms |
| Slow-time arrangement | Continuous, uniformly spaced; no interframe gaps |
| MATLAB response dimensions | 1 × 1 × 512 × 256 |
| Dimension order | Transmit channel × receive channel × frequency × slow time |

The sampling configuration follows the nominal 77 GHz, 160 MHz, and 17 kHz settings of the public SAAB radar dataset((https://doi.org/10.5281/zenodo.5896641).). The stored responses are sampled channel frequency responses, rather than FMCW ADC recordings.


## Motion and Model Parameters

| Parameter | Setting |
|---|---|
| Sample `001` | Wingbeat frequency 9.49 Hz; initial phase 0 rad; zero body velocity |
| Wingbeat frequency, samples `002`–`1000` | Stratified sampling over 8–11 Hz |
| Initial wingbeat phase, samples `002`–`1000` | Random sampling over 0–2π rad |
| Body translation | Constant three-dimensional velocity within each sample |
| Body speed range | 0–0.05 m/s |
| Scattering nodes in this generated batch | 115: 75 torso, 20 left wing, 20 right wing |
| Maximum wing angular displacement in this batch | π/12 rad = 15° |
| Target scattering-amplitude coefficient | `S_bird = 0.35` |


Body speed is the magnitude of the three-dimensional translation velocity, not the radial velocity or wing-tip speed. 




At 9.49 Hz, one wingbeat lasts approximately 105 ms. A 15 ms response therefore captures only a portion of a wingbeat cycle; initial phase determines the portion represented.

## File Organization

The dataset is organized as follows:

```text
dynamic-pg-bird-dataset/
├── README.md
└── data/
    ├── sample_parameters.csv
    ├── generation_plan.mat
    ├── sample_001/
    │   ├── H_bird.mat
    │   └── sample_metadata.mat
    ├── sample_002/
    │   ├── H_bird.mat
    │   └── sample_metadata.mat
    ├── ...
    └── sample_1000/
        ├── H_bird.mat
        └── sample_metadata.mat
```

### `H_bird.mat`

The response files use MATLAB v7.3 (HDF5) format. Main variables include:

| Variable | Description |
|---|---|
| `H_ft` | Complex frequency response; MATLAB size `1 × 1 × 512 × 256` |
| `frequency_axis_hz` | 512 absolute radio-frequency coordinates in Hz |
| `time_axis_s` | 256 slow-time coordinates in seconds |
| `Tx`, `Rx` | Transmitter and receiver coordinates in meters |
| `flap_frec` | Wingbeat frequency in Hz |
| `theta_max` | Maximum wing angular displacement in radians |
| `radar_timing` | Sampling and timing metadata |
| `calibration_config` | Motion, model, and reference-delay settings |

### `sample_metadata.mat`

Contains the per-sample generation configuration (`cfg`), parameter-table row (`sample_parameters`), and calibration provenance. Original absolute paths in this metadata document the generation environment; they are not required to load `H_ft`.

### `sample_parameters.csv`

| Column | Meaning |
|---|---|
| `sample_id` | Sample number, 1–1000 |
| `flap_hz` | Wingbeat frequency in Hz |
| `phase_rad` | Initial wingbeat phase in radians |
| `vx_mps`, `vy_mps`, `vz_mps` | Body velocity components in m/s |
| `speed_mps` | Magnitude of the body velocity in m/s |
| `end_displacement_m` | Translation distance at the final slow-time sample, in meters |

`generation_plan.mat` records the generation plan, random seed, configuration, and reference calibration information.

## Loading the Data

### MATLAB

```matlab
s = load(fullfile('data', 'sample_086', 'H_bird.mat'));
parameters = readtable(fullfile('data', 'sample_parameters.csv'));

H = squeeze(s.H_ft);          % 512 frequency points × 256 slow-time samples
f = s.frequency_axis_hz(:);   % Hz
t = s.time_axis_s(:);         % s

assert(isequal(size(H), [512 256]));
fprintf('Frequency limits: %.3f–%.3f GHz\n', f(1)/1e9, f(end)/1e9);
fprintf('Slow-time span: %.3f ms\n', 1e3*(t(end)-t(1)));


disp(parameters(parameters.sample_id == 86, :));
```

### Python

Dependencies: `numpy` and `h5py`.

```python
from pathlib import Path
import h5py
import numpy as np

path = Path('data') / 'sample_086' / 'H_bird.mat'

with h5py.File(path, 'r') as file:
    raw = file['H_ft'][()]
    response = raw['real'] + 1j * raw['imag']
    # MATLAB v7.3 dimensions appear in reverse order through h5py.
    H = response.transpose(3, 2, 1, 0)[0, 0]  # frequency × slow time
    f = file['frequency_axis_hz'][()].ravel()
    t = file['time_axis_s'][()].ravel()

assert H.shape == (512, 256)
print('Frequency limits (GHz):', f[[0, -1]] / 1e9)
print('Slow-time span (ms):', (t[-1] - t[0]) * 1e3)
```

## Processing and Power Convention

An inverse Fourier transform along the frequency axis produces a delay-domain response. A slow-time signal selected from the target delay region can then be analyzed using the short-time Fourier transform (STFT).

The 512 frequency points form the PG frequency grid; they are **not** fast-time ADC samples. Windowing, delay-bin selection, STFT settings, and normalization should be documented when producing derived representations.

The `H_bird.mat` files contain the native synthetic complex response without added measured background noise. Background-added signals and spectrograms are separate derived products. The reference observer power-scale coefficient is retained in metadata, not directly applied to `H_ft`; these values should not be interpreted as received power in watts or dBm.

## Computational Cost

The 1000 synthetic echoes were generated sequentially on an AMD Ryzen 9 9950X 16-core CPU without GPU acceleration or explicit parallelization. Total generation time was 2 h 59 min 42 s,
averaging 10.78 s per sample.Timing includes channel generation, MAT-file saving, and output checks, excluding spectrogram computation,
background injection, and dataset upload.

## Suggested Use

- Studying how prescribed wingbeat parameters affect complex echoes and micro-Doppler representations.
- Developing radar preprocessing and feature-extraction methods.
- Evaluating synthetic-data augmentation alongside independently acquired measurements.

The dataset contains bird responses only and does not by itself define a bird–drone classification benchmark. Recognition benefits should be assessed using independent measured evaluation data. 

## Citation

Please acknowledge this dataset and the associated study, “Dynamic Propagation Graph Modeling for Micro-Doppler Data Augmentation,” when using the data.

## References

A. Karlsson, M. Jansson, and M. Hämäläinen, “Model-Aided Drone Classification Using Convolutional Neural Networks,” 2022 IEEE Radar Conference (RadarConf22), pp. 1–6, 2022.
https://doi.org/10.1109/RadarConf2248738.2022.9764194
