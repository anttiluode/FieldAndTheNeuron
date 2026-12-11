# E6 — Does the field rotate on a cortical sheet?

**Question (Antti / Sol):** Can a leaky field that spans neighbouring cortical stacks, together with the slow Martinotti brake, generate rotating waves without a programmed rotation? This extends Opus's 1D casebook; the original E1–E5 and `lock.py` are unchanged.

## Model

A periodic 24 × 24 sheet, four two-compartment cells at each site (2,304 cells), dt = 1 ms. Same soma, tuft, calcium plateau, backpropagation, shunting, refractory period and burst-driven Martinotti facilitation as `lock.py`. No direct pyramidal–pyramidal synapses, no directional connections. The 1D cosine modes are replaced by a 2D real, even Gaussian Fourier filter, with the zero-frequency mode excluded unless specified. The field is an exponentially filtered spatially blurred plateau occupancy, with tau = 100 ms. Its signed tilt raises the tuft and lowers the soma; Martinotti blocks the tuft and shunts its field response. The brake averages local facilitation (width 1.5 sites, tau = 1 s). 

The field kernel is symmetric; changing the field sign does not prescribe a travelling direction. A single central disk is cued from 200 to 500 ms, then all input returns to background. The boundary wraps around (opposite edges meet), so an activation patch split between edges is not necessarily several patches. The model describes a spatial coupling kernel, **not** voltage or currents calculated from real cortical conductivity and anatomical geometry.

## Verdict

Seven conditions × three seeds × 16 seconds (21 simulations, ~121 s on this CPU). A small pilot checked activity levels; this is exploratory, not preregistered. The subsequent seven-condition comparison is reported in full.

| Condition | Bursts/s/cell | Spatial SD of mean plateau occupancy | Local 0.3–3 Hz amplitude | Persistent winding candidates (all 3 seeds) |
|---|---:|---:|---:|---:|
| Field off | 0.74 | .0025 | .0071 | 0 |
| Field sign reversed | 0.78 | .0024 | .0058 | 0 |
| Positive + weak brake (.5) | 1.97 | .0193 | .0070 | 0 |
| Positive + brake (2) | 1.54 | .0036 | .0453 | 0 |
| Positive + strong brake (4) | 1.27 | .0023 | .0471 | 0 |
| Wider field (width 4 vs 2 sites) | 1.11 | .0049 | .0218 | 0 |
| Positive + global mode | 3.90 | .0014 | .0921 | 0 |

![E6 snapshots](results/e6_snapshots.png)

Rows are seed 0, sampled every 1.8 s after the cue; the color scale is shared (0–16% plateau occupancy, saturated above it). **No rotation was prescribed.** Positive coupling creates localized patches; with a stronger delayed brake, activity alternates between spatial regions. The global-mode regime instead largely oscillates together (SD of sheet-wide plateau occupancy .093 vs .004 in the spatial field/brake condition). Wider field produces broader, weaker activity. Off/reversed coupling yields background activity. Local band amplitude in the field/brake condition is ~6.4× field off. Thus the slow field plus brake changes the dynamical regime, but this implementation **does not demonstrate a spontaneous spiral**.

### How rotation was checked

Gaussian-smooth the local plateau occupancy (1 site), temporal bandpass 0.3–3 Hz, Hilbert phase. Discard first/last 2 s (cue and filter edges), examine winding of phase around each plaquette every 100 ms, require all four corner amplitudes ≥ .015. Track equal-sign cores within two sites; require persistence ≥ 2 s. A further diagnostic checks at least one accumulated cycle and ≥65% positive temporal phase advance around the core. Synthetic rotating phase passes; a planar wave and uniform phase do not. This is a candidate detector, not a proof of physical propagation. Independently time-shifted local phase trajectories give false positives (especially in the global-mode condition) because dense random singularities can be stitched together by the tracker. None of the actual runs had a track ≥ 2 s, so no claimed positive rests on this detector. The longest actual tracks were 0.3 s (field/brake and strong brake). Raw metrics and shuffle counts are in `results/e6.json`.

The 1D casebook's result (local activity switching) therefore extends to a 2D sheet. But spatial oscillations or a moving patch are not the same as a spiral phase singularity. A next test could use a transient broken-wave cue or sweep the relative recovery times, then compare the same cue with field off/reversed, and compare symmetric field-only coupling against a separate, independently justified axonal geometry. Do not prescribe rotational motion or infer a cortical mechanism from this toy. Ye et al. (2026, Science, doi:10.1126/science.adx1369) found cortical rotating waves associated with circular axonal circuitry; the present model tests a possible complementary coupling mechanism, not a replacement for that finding.

## Run

```sh
pip install numpy scipy matplotlib
python field2d/experiment.py
python -m unittest discover -s field2d -p 'test_*.py' -v
```

All 21 seeds/conditions recorded in `results/e6.json`. Four deterministic verification tests pass. No GPU needed.
