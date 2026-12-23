# XCFmodulation

Analysis tools for GPD (Gas Pixel Detector) calibration runs taken at the X-ray Calibration Facility (XCF).

They read the event FITS files and compute the Stokes parameters, modulation and polarization angle of each event, plus binned Q/U maps. With a run at **0°** and one at **90°** they build the **spurious modulation map**, the map of fake modulation the detector adds by itself.

## Requirements

Python 3.7+ with matplotlib 3.0+ (tested with Python 3.8, numpy 1.17, scipy 1.4, astropy 4.0, matplotlib 3.1, as in an older Anaconda, and with current versions), and:

```bash
pip install -r requirements.txt
```

(`numpy`, `scipy`, `astropy`, `matplotlib`)

## Input data

Each event file is a FITS file with an `EVENTS` extension that has the columns
`DETPHI2`, `ABSX`, `ABSY`, `PHA`, `NUM_CLU`, `LIVETIME`, `TRK_SIZE`, `TIME`.

Wherever a path is asked for, you can give **one file** or **a directory**. With a directory, every `*.fits` file inside is read and stacked (`XCFconjugate.py` reads the `*_recon.fits` files; in Python, `GRun(path, pattern='*_recon.fits')`).

Standard cuts, applied on reading (`GRun(path, sCut=False)` turns them off):
`|ABSX| < 7.5 mm`, `|ABSY| < 7.5 mm`, `PHA > 0`, `NUM_CLU > 0`, `LIVETIME > 15`, `TRK_SIZE > 0`.

## Files

| File | What it does |
|---|---|
| `XCFreader.py` | `GRun`: reads a run, applies cuts (PHA peak, edges, ellipse, lines, functions), computes q/u and the Q/U/counts maps |
| `XCFspurious.py` | `SpuriousMap`: spurious and intrinsic maps from 0°/90° runs, MDP map, saves `SpMap*.fits` (**main script**) |
| `XCFconjugate.py` | Conjugate modulation from two polarization angles: m = 2 and m = 4 spurious maps, corrected M2/M4 maps, K<sub>m,+2</sub>, K<sub>m,−2</sub>, r, Δψ |
| `XCFgpd.py` | `GPD`: detector geometry and spurious maps read from file; `Track`: draws single event tracks |
| `XCFGraph.py` | `GFigure`: small matplotlib wrapper; `GPDMaps`: standard plots of a run |
| `XCFfit.py` | `GF1`: functions written as strings (`"[0] + [1]*x"`); `GFit`: iterative chi2 fit |
| `HotSpot.py` | Modulation inside the beam spot (elliptic cut around the gaussian centre) |
| `Diagnostic.py` | Q/U maps and q/u distributions before and after the 7 mm edge cut |
| `XCFdiagnostic.py` | PHA spectrum, with an optional gaussian fit of the peak |
| `MapComparison.py` | Compares two spurious maps (ratio, Z compatibility, distributions) |
| `ShowEqMaps.py` | `EqMap`: ASIC equalization maps (`EQ_SLOPE` per pixel): map, distribution, column/row projections, ratio of two maps |
| `SpMap.fits` | Example spurious map (GPD 35, 300x300 bins) |

## Command line usage

Every script prints its options with `-h`.

**Spurious map** (writes `<out>/SpMap_<suffix>.fits` and opens the plots):

```bash
python XCFspurious.py --deg0 /data/GPD35/0Deg/ --deg90 /data/GPD35/90Deg/ --out ./ --s MoEn
```

Options: `--d` PHA diagnostic plots · `--intrinsic` also makes the intrinsic map · `--target-mdp 0.08` rebins to reach this MDP per bin · `--no-show` computes and saves without opening any window (useful on a server).

**Quick look of one run:**

```bash
python XCFreader.py /data/GPD35/0Deg/run.fits --peak
```

**Other scripts:**

```bash
python Diagnostic.py --inFile /data/GPD35/0Deg/run.fits
```

```bash
python XCFdiagnostic.py --path /data/GPD35/0Deg/ --fit --fit-min 5370 --fit-max 7550
```

```bash
python MapComparison.py --map1 SpMap_low.fits --map2 SpMap_high.fits
```

```bash
python HotSpot.py --deg0 /data/0Deg/ --deg90 /data/90Deg/ --p --sp-deg0 /data/TMC5/0Deg/ --sp-deg90 /data/TMC5/90Deg/ --spmap SpMap_spot.fits
```

```bash
python ShowEqMaps.py flat_A.fits --head --projections
```

```bash
python ShowEqMaps.py flat_A.fits flat_B.fits --ratio flat_A.fits flat_B.fits
```

```bash
python XCFgpd.py /data/run_with_pixels.fits --event 49
```

## Python example

```python
import numpy as np
from XCFreader import GRun
from XCFgpd import GPD
from XCFGraph import GPDMaps
from XCFspurious import SpuriousMap

# 1) one run: read, keep only the events under the PHA peak, look at it
run = GRun('/data/GPD35/0Deg/')                  # file or directory
par, cov, gauss, chi2 = run.CutUnderPeak(nSigma=3)
print('modulation:', run.GetModulation(), ' angle [deg]:', np.degrees(run.GetPsi()))

maps = GPDMaps(run)
maps(projections=True, suptitle='0 deg run')     # counts map, PHA, phi + X/Y projections
spot, spot_cov, gauss_xy, chi2_xy = run.FindGaussCenter()
proj = maps.GetProjection()
mu, sig = spot[0][1], spot[0][2]
proj.AddFunctionPlot([mu-3*sig, mu+3*sig], gauss_xy, spot[0], label='X fit',
                     sigma=np.sqrt(np.diag(spot_cov[0])), chi2=chi2_xy[0], position=0)
maps.Save('run0.png')                            # or maps.GDraw() to show every figure
proj.Save('run0_projections.png')

# 2) other cuts (each one recomputes q/u and the maps)
run.CutTheEdges(7., 7.)                          # |x|,|y| < 7 mm
run.EllipticCut(xc=0.2, yc=-0.1, a=2., b=1.5)    # keep inside the ellipse
run.FunctionCut("[0] + [1]*x", (0., 1.), above=True)   # keep y >= x

# 3) spurious map from 0/90 deg runs
sp = SpuriousMap('/data/GPD35/0Deg/', '/data/GPD35/90Deg/', outdir='./', suffix='MoEn')
sp.MdpMap()
sp.MeanSpuriousValue()                           # prints mean spurious/intrinsic modulation
Q_sp, U_sp = sp.MakeSpuriousMap(show=False, save=True)   # -> ./SpMap_MoEn.fits

# 4) correct another run with that map
gpd = GPD()
gpd.ReadSpurious('./SpMap_MoEn.fits')
run2 = GRun('/data/GPD35/45Deg/')
run2.MakeMaps(gpd)                               # q, u, Q, U are now spurious-subtracted (only once)
```

## Conjugate modulation (`XCFconjugate.py`)

Implements the note *"Extracting the kernel elements from two arbitrary polarization angles"*, sections 3–8.
For harmonic m (2 and 4), the moment of a run at polarization angle θ is

```
M_m(θ) = <exp(i m φ)> = K_m,0 + A/2 · K_m,+2 · exp(+2iθ) + A/2 · K_m,−2 · exp(−2iθ)
```

* `K_m,0` is the spurious term, taken from the spurious maps.
* `|K_2,+2|` is the modulation factor μ.
* `K_m,−2` is the conjugate term, quoted as `r = |K_m,−2| / |K_m,+2|` and `Δψ = arg K_m,+2 − arg K_m,−2`.
* `A` is the beam polarization degree (default 1, i.e. Bragg diffraction at 45°).

```bash
python XCFconjugate.py --deg -120 /data/GPD35/pol_m120/ --deg -75 /data/GPD35/pol_m75/ --sp0 /data/GPD35/sp0/ --sp90 /data/GPD35/sp90/ --out plots/ --save-spmap
```

With a spurious map already saved by a previous run (it must contain the m = 4 HDUs, otherwise only m = 2 is done):

```bash
python XCFconjugate.py --deg -120 /data/GPD35/pol_m120/ --deg -75 /data/GPD35/pol_m75/ --spmap plots/SpMap.fits --out plots/
```

What it does:

1. **Reads every run.** `--deg ANGLE PATH` gives a polarized run and its lab angle; repeat it for each angle. `PATH` is one file, or **one directory per angle** (e.g. `/data2/XCF/gpddata/conjugate/deg150/`): every `*_recon.fits` file directly in it is read and stacked into one run; subfolders are not searched. The same holds for `--sp0` and `--sp90`; `--pattern` changes the file name read (e.g. `--pattern '*.fits'`). Every run, spurious ones included, gets the standard cuts and keeps the events within ±3σ (`--nsigma`) of **its own** PHA peak.
2. **Builds the spurious maps** from the unpolarized runs `--sp0` and `--sp90`: `(Q_0 + Q_90)/2` per bin with cos 2φ, sin 2φ (m = 2), and the same with cos 4φ, sin 4φ (m = 4, giving K<sub>4,0</sub>). The m = 2 map is identical to the one `XCFspurious.py` makes from the same runs. `--save-spmap` writes `OUT/SpMap.fits`: the usual HDUs, readable by all the other scripts, plus `Q4_SP`, `U4_SP`, `Q4ERR`, `U4ERR`. Each map is plotted as |K<sub>m,0</sub>| and as its components Q<sub>sp</sub> = ⟨2 cos mφ⟩ and U<sub>sp</sub> = ⟨2 sin mφ⟩, each with map and histogram.
3. **Corrects every run.** The `q`, `u` of each event lose the m = 2 map value of its spatial bin (`GRun.MakeMaps`), and `exp(4iφ)` loses the m = 4 value. It draws the corrected modulation `2|M2|` and angle `½ arg M2` of each run, the standard polarization plots.
4. **Measures m = 2.** For each pair of runs it computes the analytic two-angle inversion (eqs. 34–37), giving `|K_2,+2|`, `|K_2,−2|`, `r` and `Δψ`, globally and per bin.
5. **Measures m = 4** the same way, after the m = 4 correction: corrected `2|M4|`, `½ arg M4`, then `|K_4,+2|`, `|K_4,−2|`, `r_4` and `Δψ_4`.

**Angles.** θ<sub>j</sub> = ψ<sub>1</sub> ± (lab<sub>j</sub> − lab<sub>1</sub>):
* **Absolute phase:** the measured polarization angle ψ<sub>1</sub> of the first `--deg` run (corrected `½ arg M2`).
* **Separation:** taken from the rotation stage.
* **Direction (±):** taken from the data, by comparing the measured angles of the runs.

The relative angle is taken from the stage, not from each run's measured angle, because the conjugate term itself shifts the measured angle by a few degrees; using it would absorb part of the signal. The script prints, for every run, the lab angle, the measured ψ, the θ used and their difference. It warns if they disagree by more than 5°.

Moduli and `r` do not depend on the absolute phase; `Δψ` does (remark 1.2).

**Pairs.** With more than two `--deg` runs every pair is analysed separately. Pairs about 90° apart are skipped, because K<sub>+2</sub> and K<sub>−2</sub> cannot be separated (eq. 22). Pairs at a multiple of 60° get a warning (hexagonal lattice, eq. 25).

**Errors** (printed and in the figure titles):
* **stat:** from the per-event covariance of each run, propagated through the inversion.
* **syst:** from the per-bin errors of the spurious map, weighted by where each run's events fall (section 8). It does not shrink with more events.

**Map binning (automatic).** Every map uses the finest grid where at least half of the events sit in bins whose statistical error is small enough:
* **K maps (r, |K<sub>m,±2</sub>|, Δψ) and spurious-map plots:** the error must be ≤ ½ of the global value, i.e. the value at ≥ 2σ.
* **Corrected M2/M4 maps of each run:** the error must be ≤ 1/5 of the global value (angle error ≲ 6° per bin).

Bins with a larger error are left blank. `--bins N` (K maps) and `--pol-bins N` (run maps) force a fixed grid. The spurious maps saved to `SpMap.fits` and used for the correction always keep their full 300×300 grid; only their plots are rebinned.

**Output.** Each figure shows one quantity: its map on the left and the distribution of the bins on the right. With `--out DIR`, every figure is saved there as PNG (plus `SpMap.fits` with `--save-spmap`). Nothing else is written. File names start with the run or the pair (`deg-120_M2_angle.png`, `deg-120_deg-75_m2_r.png`, `spurious_m4.png`, `spurious_m4_Q.png`, …); the titles show the lab angles as e.g. 150°. `--no-show` skips the windows.

Options: `--A` (beam polarization degree, default 1), `--pattern` (files read in each directory, default `*_recon.fits`), `--nsigma` (PHA cut, default 3), `--bins`, `--pol-bins`, `--out`, `--save-spmap`, `--no-show`.

## What is computed

For each event with emission angle φ (`DETPHI2`):

* `q = 2 cos 2φ`, `u = 2 sin 2φ`
* modulation `m = sqrt(<q>² + <u>²)`, angle `ψ = ½ atan2(<u>, <q>)`
* error of the mean: `σ_q = sqrt((2 − <q>²)/(N − 1))` (same for u)
* maps: events are binned in 300×300 bins over ±7.5 mm, and `Q`, `U` are the mean q, u in each bin

From the 0° and 90° runs:

* spurious: `Q_sp = (Q_0 + Q_90)/2`, `U_sp = (U_0 + U_90)/2`
* intrinsic: `Q_in = (Q_0 − Q_90)/2`, `U_in = (U_0 − U_90)/2`
* per-bin error: `½ sqrt((2 − Q_0²)/(N_0 − 1) + (2 − Q_90²)/(N_90 − 1))`
* MDP map: `4.29 / sqrt(N_0 + N_90)`

### Spurious map file (`SpMap*.fits`)

| HDU | Name | Content |
|---|---|---|
| 0 | PRIMARY | `[μ − σ, μ + σ]` of the PHA peak of the 0° run |
| 1 | Q_SP | spurious Q map |
| 2 | U_SP | spurious U map |
| 3 | M_SP | `sqrt(Q_SP² + U_SP²)` |
| 4 | COUNTS | counts of 0° + 90° |
| 5 | QERR | Q error map |
| 6 | UERR | U error map |

Maps are indexed `[x_bin, y_bin]`. x goes from −7.5 to +7.5 and y from **+7.5 to −7.5**.

## Notes

* **Spurious correction.** `MakeMaps(gpd)` stores `gpd` as the correction and subtracts its map from the **raw** q/u. Calling it again never subtracts twice. Cuts (`CutUnderPeak`, `EllipticCut`, ...) and `RebinAll` keep the correction. `ResetSpurious()` removes it. `GetModulation()`/`GetPsi()` are always the uncorrected totals.
* Every event must fall inside the ±7.5 mm map. With `sCut=False`, events outside it raise a clear `ValueError` (use `CutTheEdges()`).
* The PRIMARY HDU of `SpMap*.fits` stores `μ ± 1σ` of the PHA peak, while the events used are within `μ ± 3σ` (`CutUnderPeak` default).
