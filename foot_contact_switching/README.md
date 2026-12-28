# Foot-contact switching study

Scripts, simulated spectra, and computed results on how alternating foot contact affects the structural modes in the records of sensors worn at the wrist, hip, and trunk.

The folder uses the model in `src/` of this repository without changing it (tested with commit c1011ee).

## Use

```
cd foot_contact_switching
python3 unpack_spectra.py       # rebuild the simulated spectra from the packed files in data/
python3 check_one_case.py       # simulate three baseline cases again and compare them (about 30 s)
bash run_all.sh results         # recompute all numbers, tables, and figures (about 10 minutes)
bash run_all.sh simulate        # repeat the simulations as well (about 4 hours on two cores)
```

Requirements: the packages in `requirements.txt`, pandas, Pillow, the Liberation Sans font, and the C compiler gcc. Tested on Linux with Python 3.13, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5, Matplotlib 3.11.2, and OpenSeesPy 3.8.0.

## Contents

| File | Purpose |
|---|---|
| `solver.py`, `kern.c`, `kern2.c` | Fast version of the repository solver, contact conditions, and coupling between the hips |
| `spectra.py` | Removal of gait lines and sensor spectra |
| `scoring.py`, `score_all.py` | Distinguishability index of all modes and mode-free frequencies |
| `run_walk_stand.py`, `run_controls.py` | Simulations of walking, standing, control cases, calibration decks, and body parameters |
| `run_hip_coupling.py`, `run_step_times.py`, `step_times.py` | Coupling between the hips, and step times estimated from each record |
| `theory_body.py`, `theory_spectra.py`, `theory_all_cases.py` | Linear time-periodic theory and its comparison with the simulations |
| `result_gap.py` | Wrist and hip index by frequency band and contact condition |
| `group_bandwidth.py`, `result_bandwidth.py` | Loss against modal bandwidth, and smoothing width |
| `result_sensitivity.py`, `result_hip_loss.py` | Body parameters, switching depth, hip coupling, and walking speed |
| `result_step_times.py`, `check_step_times.py` | Index with estimated step times, and accuracy of these step times |
| `result_conditions.py` | Damping, vibration level, sensor noise, and other deck parameters, index of each baseline mode, and walking and standing together |
| `run_single_sensors.py`, `result_single_sensors.py` | Spectra of every single sensor, and detection with single sensors: thresholds, false-alarm rates, detected modes, equal record length, and false peaks |
| `result_detection.py` | The same thresholds and detected modes from the mean spectra of the left and right sensors, for comparison |
| `false_peaks.py` | Scores at multiples of the stride frequency from each mode, from the mean spectra |
| `published_checks.py`, `plate_check.py` | Comparison with published measurements and with a plate model |
| `check_person_frequencies.py` | Shift of the deck frequencies caused by the person |
| `check_walking_force.py` | Origin of the maxima near 4 and 6 Hz with average contact at weak vibration |
| `other_numbers.py` | Vibration level under the feet, bias error, sidebands against walking speed, and standing resonance |
| `tables.py`, `figures.py`, `outline.py` | All tables and figures |
| `data/` | Packed spectra of all 1340 simulated sets of 20 records, of the 90 sets with estimated step times, and of the single sensors in 855 of the sets, and the outline of the body model |
| `results/` | Computed values |

## Points to know

- **Standing cases.** They use a vertical leg stiffness of 160 kN/m and a damping of 3960 N s/m, which match the published resonance of standing people. The file `data/explorer_standing.json` in the root folder and the standing page of the parameter explorer still use the softer walking leg (20 kN/m, 1400 N s/m), so they do not match the standing results in this folder.
- **Name of the index.** The distinguishability index in this folder is computed exactly as the observability index of the repository. Modes that share one reference peak are not scored, and lateral modes are scored on the lateral axis.
- **Contact conditions.** `switch` is alternating contact, `mean` is average contact, `both` is two-foot contact, and `left` is one-foot contact.
- **Sensor positions.** `hip` and `wrist` are the mean spectra of the left and right sensors, `torso` is the trunk, and `hipM` is the mean signal of two synchronized hip sensors.
- **Mean spectra and single sensors.** The index results use the mean spectra of the left and right sensors, which are more stable. The detection results (`results/single_sensors.json`, `detection` and `scoring` in `figures.py`, and the false-peak table in `tables.py`) use single sensors, as in practice. Each sensor is scored separately, and the results of the two sides are averaged afterwards.
- **Equal record length.** `short` denotes standing records cut to the length of the walking records on the same deck.
- **Realizations.** `r0` to `r4` are five independent sets of random forces, step times, crossing speeds, and sensor noise. The random numbers are fixed, so a repeated run gives the same result.
- **Rounding.** The stored spectra are rounded to 0.1 dB. All index values are the same as from the original spectra, because the index is computed after the same rounding. The comparison between theory and simulation (0.59 dB instead of 0.58 dB) and a few vibration levels (by 0.1 dB) change slightly.
