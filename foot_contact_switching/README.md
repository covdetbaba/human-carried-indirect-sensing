# Foot-contact switching study

Scripts and simulated spectra for the paper "Foot-Contact Switching Blurs Structural Modes in Human-Carried Vibration Records: A Numerical Study of Sensor Placement" by Jovdat Babazade and Furkan Lüleci.

The folder uses the model in `src/` of this repository without changing it (tested with commit c1011ee).

## Use

```
cd foot_contact_switching
python3 unpack_spectra.py       # rebuild the simulated spectra from the packed files in data/
python3 check_one_case.py       # simulate three baseline cases again and compare them (about 30 s)
bash run_all.sh results         # recompute all numbers, tables, and figures (about 5 minutes)
bash run_all.sh simulate        # repeat the simulations as well (about 2.5 hours on two cores)
```

Requirements: the packages in `requirements.txt`, pandas, Pillow, the Liberation Sans font, and the C compiler gcc. Tested on Linux with Python 3.13, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5, Matplotlib 3.11.2, and OpenSeesPy 3.8.0.

## Contents

| File | Purpose | In the paper |
|---|---|---|
| `solver.py`, `kern.c`, `kern2.c` | Fast version of the repository solver, contact conditions, and coupling between the hips | Sections 2.5, 2.6, 2.8 |
| `spectra.py` | Removal of gait lines and sensor spectra | Section 2.9 |
| `scoring.py`, `score_all.py` | Distinguishability index of all modes and mode-free frequencies | Section 2.10 |
| `run_walk_stand.py`, `run_controls.py` | Simulations of walking, standing, control cases, calibration decks, and body parameters | Sections 2.1, 2.6, 3.4 |
| `run_hip_coupling.py`, `run_step_times.py`, `step_times.py` | Coupling between the hips, and step times estimated from each record | Sections 3.4.3, 3.4.4, Appendix C |
| `theory_body.py`, `theory_spectra.py`, `theory_all_cases.py` | Linear time-periodic theory and its comparison with the simulations | Sections 2.7, 3.2, Fig. 10 |
| `result_gap.py` | Wrist and hip index by frequency band and contact condition | Section 3.1, Table 6, Fig. 9 |
| `group_bandwidth.py`, `result_bandwidth.py` | Loss against modal bandwidth, and smoothing width | Sections 3.3, 3.4.5, Fig. 11(a) |
| `result_sensitivity.py`, `result_hip_loss.py` | Body parameters, switching depth, hip coupling, and walking speed | Sections 3.3, 3.4, Figs. 11(b), 12(a) to 12(c) |
| `result_step_times.py`, `check_step_times.py` | Index with estimated step times, and accuracy of these step times | Section 3.4.4, Fig. 12(d), Appendix C |
| `result_conditions.py` | Damping, vibration level, sensor noise, and other deck parameters, index of each baseline mode, and walking and standing together | Sections 3.5, 3.6, Table 5, Figs. 13, 14 |
| `result_detection.py` | False-alarm thresholds and detected modes | Sections 2.11, 3.6, Fig. 15 |
| `false_peaks.py` | Scores at multiples of the stride frequency from each mode | Section 3.7, Table 7 |
| `published_checks.py`, `plate_check.py` | Comparison with published measurements and with a plate model | Sections 2.2, 2.4, Tables 2, 4 |
| `other_numbers.py` | Vibration level under the feet, bias error, copies against walking speed, and standing resonance | Sections 2.4, 2.8, 2.12, 3.2, 3.3 |
| `tables.py`, `figures.py`, `outline.py` | All tables, and Figs. 2 and 4 to 15 | |
| `data/` | Packed spectra of all 1340 simulated sets of 20 records and of the 90 sets with estimated step times, and the outline of the body model in Fig. 5 | |
| `results/` | Computed values used in the paper | |

## Points to know

- **Standing cases.** They use a vertical leg stiffness of 160 kN/m and a damping of 3960 N s/m, which match the published resonance of standing people. The file `data/explorer_standing.json` in the root folder and the standing page of the parameter explorer still use the softer walking leg (20 kN/m, 1400 N s/m), so they do not match the standing results of the paper.
- **Name of the index.** The distinguishability index of the paper is computed exactly as the observability index of the repository. The paper does not score modes that share one reference peak, and it scores lateral modes on the lateral axis.
- **Contact conditions.** `switch` is alternating contact, `mean` is average contact, `both` is two-foot contact, and `left` is one-foot contact.
- **Sensor positions.** `hip` and `wrist` are the mean spectra of the left and right sensors, `torso` is the trunk, and `hipM` is the mean signal of two synchronized hip sensors.
- **Realizations.** `r0` to `r4` are five independent sets of random forces, step times, crossing speeds, and sensor noise. The random numbers are fixed, so a repeated run gives the same result.
- **Rounding.** The stored spectra are rounded to 0.1 dB. All index values are the same as from the original spectra, because the index is computed after the same rounding. The comparison between theory and simulation (0.59 dB instead of 0.58 dB) and a few vibration levels (by 0.1 dB) change slightly.
