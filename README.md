# Human-carried indirect sensing

**Jovdat Babazade and Furkan Lüleci** · Louisiana State University

Contributors: [@covdetbaba](https://github.com/covdetbaba) (Jovdat Babazade) · [@furkan-luleci](https://github.com/furkan-luleci) (Furkan Lüleci)

A person carries a smartwatch and a smartphone across a flexible deck. This code simulates the person and the deck as one coupled system and records the signals that the devices measure.

![Simulated crossing of the deck by a walking person. The lower panel shows the simulated vertical acceleration at the left-wrist and left-hip devices, without sensor noise.](media/crossing.gif)

| | |
|---|---|
| Authors | Jovdat Babazade and Dr. Furkan Lüleci, Department of Civil and Environmental Engineering, Louisiana State University |
| License | All rights reserved by Jovdat Babazade and Furkan Lüleci. This work may be run and studied free of charge, provided that credit is given to the authors. The full terms are given in [LICENSE](LICENSE). |

## 1. Model description

**Deck.** The structure is any flexible deck on which a person walks or stands, such as a floor slab, a footbridge or a walkway. The deck is a simply supported model in OpenSeesPy. The baseline deck is a concrete slab with a span of 14 m, a nominal width of 3 m and a nominal thickness of 0.2 m. The nominal section gives a cross-sectional area of 0.6 m², which sets the mass per unit length. The second moment of area for vertical bending is set to 2.43 × 10⁻³ m⁴, which is 21 % above the 2.0 × 10⁻³ m⁴ of the nominal section. The code therefore computes the section properties from a rectangle of equal area that is 2.72 m wide and 0.22 m thick. These properties are the second moments of area for vertical and lateral bending, the torsion constant and the polar second moment of area.

**Person.** The body is represented by five lumped masses (two hips, the torso and two wrists). Each mass moves in three directions, which gives 15 degrees of freedom (DOF) in total. The walking model includes the step force, the step timing and the arm swing. The person can also stand still at mid-span.

**Coupling.** The person and the deck are solved together at every time step.

**Devices.** A smartwatch is worn on each wrist and a smartphone is carried on each hip. All devices are triaxial and include sensor noise.

**Excitation.** The deck is excited by three ambient shakers and by the person.

**Output.** For each configuration, the code returns the deck spectrum under the shaker excitation alone and one spectrum for each device type over 20 records. Each device spectrum is the first singular value of the triaxial cross-spectral density matrix averaged over the records. The smartwatch spectrum is the mean of the left-wrist and right-wrist spectra, and the smartphone spectrum is the mean of the left-hip and right-hip spectra. The same records on a rigid floor are retained for comparison.

**Spectral lines of the person.** The gait comb, the arm swing, the body modes and the crossing rate are listed once for each configuration. A peak in a device spectrum can therefore be distinguished from a deck mode. The gait comb, the arm swing and the crossing rate are computed from the nominal walking speed and cadence of the configuration, whereas the speed of each record after the first varies at random by up to ±13 %. For a standing configuration, only the body modes are listed.

**Observability index.** A deck mode is scored only when the ambient vibration test of the deck resolves it as a spectral peak with a prominence of at least 2 dB that does not coincide with a shaker line. Each such mode is scored on the smartwatch spectrum and on the smartphone spectrum with the observability index (OI):

OI = 100 · G · (F · P<sub>own</sub> · P<sub>bg</sub>)<sup>1/3</sup>

In this expression, F is the frequency agreement with the deck mode. P<sub>own</sub> is the prominence of the peak on the device curve, and P<sub>bg</sub> is the height of the peak above the rigid-floor curve. G is one when the area under the device curve within the half-power band of the deck mode exceeds the area under the rigid-floor curve in the same band, and zero otherwise. A mode is classified as unobservable when its OI is below 27.5 and as observable when its OI is 92.3 or higher.

## 2. Parameter explorer

The explorer shows three graphs: the deck, the smartwatch and the smartphone. For the swept parameter, it provides the following functions:

- **Mode selection.** A click on a peak in the deck graph selects a mode. The selection snaps to the nearest maximum, and the mode is checked on both devices.
- **Mode shapes.** A deck mode selected with the buttons is shown as an animated 3D mode shape. The animation can be stopped or played, and the view can be rotated by dragging.
- **Gait lines.** When the gait lines are switched on, they indicate which device peaks originate from the person.
- **Observability index.** The observability index of every scored deck mode is reported, and the captured modes are marked on the curves.
- **Rigid-floor curves.** The rigid-floor curves can be switched on.
- **Display smoothing.** An additional Gaussian smoothing of the displayed curves can be set, with a standard deviation between 0 and 0.5 Hz. A value of 0 turns this additional smoothing off. The stored curves already carry a Gaussian smoothing with a standard deviation of 0.05 Hz, which remains in place. The observability index is scored on the stored curves after a further Gaussian smoothing with a standard deviation of 0.06 Hz. This value is also the initial display setting.
- **Curve visibility.** All curves can be shown or hidden at once.

## 3. Web pages

| Page | Content |
|---|---|
| [Explorer, walking](https://covdetbaba.github.io/human-carried-indirect-sensing/explorer-walking.html) | The page covers 10 parameters, with every pair stored. It shows the spectra, the mode selection, the mode shapes, the gait lines and the observability index. |
| [Explorer, standing](https://covdetbaba.github.io/human-carried-indirect-sensing/explorer-standing.html) | The same content for a person standing at mid-span, with two differences. The page covers 9 parameters, because the walking speed does not apply, and every pair is stored. The lines of the person are the body modes only. The leg is that of the walking person, so the page does not match the standing results of the study in Section 5. |
| [Animations](https://covdetbaba.github.io/human-carried-indirect-sensing/walk-2d.html) | The walking and standing cases in side view and in 3D. |

## 4. Usage

Requirements: Linux, macOS or the Windows Subsystem for Linux (WSL), and Python 3.10 or newer.

```bash
git clone https://github.com/covdetbaba/human-carried-indirect-sensing.git
cd human-carried-indirect-sensing
pip install -r requirements.txt
cd src
```

The following command starts the explorer on a local server. Combinations that are not stored are computed on request.

```bash
python3 explorer.py --serve
```

Then open the following address in a web browser: http://localhost:8770. The option `--standing` selects the standing study, which is served on port 8771.

Further commands are listed below.

```bash
python3 explorer.py --rebuild     # rebuild the page from data/
python3 explorer.py               # run the whole walking study again (long)
python3 animations.py             # rebuild the animation pages and the GIF
```

## 5. Foot-contact switching study

The folder [`foot_contact_switching/`](foot_contact_switching) contains the scripts, the simulated spectra and the computed values of the paper "Foot-Contact Switching Blurs Structural Modes in Human-Carried Vibration Records: A Numerical Study of Sensor Placement" by Jovdat Babazade and Furkan Lüleci. The study uses the model in `src/` and examines why a deck mode that is clear at the wrist of a walking person can be blurred at the hip. It repeats the walking cases with the contact of each foot held constant, compares the spectra with linear time-periodic theory and sets detection thresholds for a false-alarm rate of 5 %. The [description of the folder](foot_contact_switching/README.md) explains how the numbers, the tables and the figures of the paper are computed.

**Standing leg.** The standing cases of this study use a vertical leg stiffness of 160 kN/m and a damping of 3960 N s/m, which reproduce the published resonance of standing people. The stored standing configurations and the standing explorer still use the leg of the walking person (20 kN/m and 1400 N s/m).

## 6. Repository contents

| File | Role |
|---|---|
| `src/human_di.py` | The model, which comprises the deck, the person, the coupled solver, the ambient vibration test, the spectra, the gait lines and the observability index. The settings are defined in `CONFIG`. |
| `src/deck_bench.py` | Runs the ambient vibration test of each deck and caches the result. |
| `src/explorer.py` | Defines the parameter levels, runs the study and provides the local server. |
| `src/explorer_page.py` | Generates the explorer page. |
| `src/animations.py` | Generates the animation pages and the animated Graphics Interchange Format (GIF) file. |
| `src/sheet_style.py` | Defines the page style. |
| `data/explorer_walking.json` | 1207 stored walking configurations, with their curves, deck modes, gait lines and observability index. |
| `data/explorer_standing.json` | 1015 stored standing configurations. |
| `foot_contact_switching/` | Scripts, simulated spectra and results of the study in Section 5. |

© 2026 Jovdat Babazade and Furkan Lüleci. All rights reserved.
