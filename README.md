# Human-carried indirect sensing

**Jovdat Babazade and Furkan Lüleci** · Louisiana State University

Contributors: [@covdetbaba](https://github.com/covdetbaba) (Jovdat Babazade) · [@furkan-luleci](https://github.com/furkan-luleci) (Furkan Lüleci)

A person carries a smartwatch and a smartphone across a flexible deck. This code simulates the person and the deck as one coupled system and records the signals that the devices measure.

![Simulated crossing of the deck by a walking person. The lower panel shows the vertical acceleration measured by the left-wrist and left-hip devices.](media/crossing.gif)

| | |
|---|---|
| Authors | Jovdat Babazade and Dr. Furkan Lüleci, Department of Civil and Environmental Engineering, Louisiana State University |
| License | All rights reserved by Jovdat Babazade and Furkan Lüleci. This work may be run and studied free of charge, provided that credit is given to the authors. The full terms are given in [LICENSE](LICENSE). |

## 1. Model description

**Deck.** The structure is any flexible deck on which a person walks or stands, such as a floor slab, a footbridge or a walkway. The deck is a simply supported model in OpenSeesPy. The baseline deck is a concrete slab with a span of 14 m, a width of 3 m and a thickness of 0.2 m.

**Person.** The body is represented by five lumped masses (two hips, the torso and two wrists). Each mass moves in three directions, which gives 15 degrees of freedom (DOF) in total. The walking model includes the step force, the step timing and the arm swing. The person can also stand still at mid-span.

**Coupling.** The person and the deck are solved together at every time step.

**Devices.** A smartwatch is worn on each wrist and a smartphone is carried on each hip. All devices are triaxial and include sensor noise.

**Excitation.** The deck is excited by three ambient shakers and by the person.

**Output.** For each configuration, the code returns the deck spectrum under the shaker excitation alone and the spectrum of each device over 20 records. The same walk on a rigid floor is retained for comparison.

**Spectral lines of the person.** The gait comb, the arm swing, the body modes and the crossing rate are listed for every record. A peak in a device spectrum can therefore be distinguished from a deck mode.

**Observability index.** Each deck mode is scored on each device with the observability index (OI):

OI = 100 · G · (F · P<sub>own</sub> · P<sub>bg</sub>)<sup>1/3</sup>

In this expression, F is the frequency agreement with the deck mode. P<sub>own</sub> is the prominence of the peak on the device curve, and P<sub>bg</sub> is the height of the peak above the rigid-floor curve. G is zero when the device curve does not rise above the rigid-floor curve within the band of the mode. A mode is classified as unobservable when its OI is below 27.5 and as observable when its OI is 92.3 or higher.

## 2. Parameter explorer

The explorer shows three graphs: the deck, the smartwatch and the smartphone. For the swept parameter, it provides the following functions:

- **Mode selection.** A click on a peak in the deck graph selects a mode. The selection snaps to the nearest maximum, and the mode is checked on both devices.
- **Mode shapes.** A deck mode selected with the buttons is shown as an animated 3D mode shape. The animation can be stopped or played, and the view can be rotated by dragging.
- **Gait lines.** When the gait lines are switched on, they indicate which device peaks originate from the person.
- **Observability index.** The observability index of every mode is reported, and the captured modes are marked on the curves.
- **Rigid-floor curves.** The rigid-floor curves can be switched on.
- **Display smoothing.** The smoothing of the displayed curves can be changed, and a value of 0 turns it off. The observability index is scored with a smoothing of 0.06 Hz.
- **Curve visibility.** All curves can be shown or hidden at once.

## 3. Web pages

| Page | Content |
|---|---|
| [Explorer, walking](https://covdetbaba.github.io/human-carried-indirect-sensing/explorer-walking.html) | The page covers 10 parameters, with every pair stored. It shows the spectra, the mode selection, the mode shapes, the gait lines and the observability index. |
| [Explorer, standing](https://covdetbaba.github.io/human-carried-indirect-sensing/explorer-standing.html) | The same content for a person standing at mid-span. |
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

## 5. Repository contents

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

© 2026 Jovdat Babazade and Furkan Lüleci. All rights reserved.
