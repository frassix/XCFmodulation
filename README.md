# XCFmodulation

Analysis tools for GPD (Gas Pixel Detector) calibration runs taken at the X-ray Calibration Facility (XCF).

They read the event FITS files and compute the Stokes parameters, modulation and polarization angle of each event, plus binned Q/U maps. With a run at **0°** and one at **90°** they build the **spurious modulation map**, the map of fake modulation the detector adds by itself.

## Requirements

Python 3.8+ and:

```bash
pip install -r requirements.txt
```

(`numpy`, `scipy`, `astropy`, `matplotlib`)

## Input data

Each event file is a FITS file with an `EVENTS` extension that has the columns
`DETPHI2`, `ABSX`, `ABSY`, `PHA`, `NUM_CLU`, `LIVETIME`, `TRK_SIZE`, `TIME`.

Wherever a path is asked for, you can give **one file** or **a directory**. With a directory, every `*.fits` file inside is read and stacked.

Standard cuts, applied on reading (`GRun(path, sCut=False)` turns them off):
`|ABSX| < 7.5 mm`, `|ABSY| < 7.5 mm`, `PHA > 0`, `NUM_CLU > 0`, `LIVETIME > 15`, `TRK_SIZE > 0`.

## Files

| File | What it does |
|---|---|
| `XCFreader.py` | `GRun`: reads a run, applies cuts (PHA peak, edges, ellipse, lines, functions), computes q/u and the Q/U/counts maps |
| `XCFspurious.py` | `SpuriousMap`: spurious and intrinsic maps from 0°/90° runs, MDP map, saves `SpMap*.fits` (**main script**) |
| `XCFconjugate.py` | `ConjugateModulation`: kernel elements K<sub>m,0</sub>, K<sub>m,+2</sub>, K<sub>m,−2</sub> (conjugate modulation) from runs at 2 or more polarization angles |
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

Implements the note *"Extracting the kernel elements from two arbitrary polarization angles"*.
For harmonic m (2 or 4), the moment of a run at polarization angle θ (detector frame) is

```
M_m(θ) = <exp(i m φ)> = K_m,0 + A/2 · K_m,+2 · exp(+2iθ) + A/2 · K_m,−2 · exp(−2iθ)
```

* `K_2,+2` is the modulation factor μ.
* `K_m,−2` is the **conjugate** term. It is quoted as `r = |K_m,−2| / |K_m,+2|` and `Δψ = arg K_m,+2 − arg K_m,−2`.
* `K_m,0` is the spurious term.
* `A` is the polarization degree of the beam.

**Spurious map (m = 2), the standard input.** Give the map made by `XCFspurious.py` with `--spmap`. Every run is then corrected exactly like the rest of the code does, with `GRun.MakeMaps(spmap)`: the `q` and `u` of every event lose the `Q_SP` and `U_SP` of the map bin where the event falls. The analysis then continues on those corrected values, so `K_2,0` is the map and only `K_2,±2` are left to solve.

The map's per-bin errors (`QERR`, `UERR`) are propagated as a **systematic**, weighted by where each run's events fall. It is quoted separately from the statistical error because it does not shrink with more events (section 8). Events falling in map bins without information are not corrected, and their fraction is printed.

What is solved:

| K<sub>m,0</sub> | Runs | Mode (`auto` picks it) | Result |
|---|---|---|---|
| known: spurious map (m = 2) or `--k0` | 2 | `known0` | K<sub>m,±2</sub>, exact inversion of eqs. (34)–(37) |
| known: spurious map (m = 2) or `--k0` | 3 or more | `known0` | K<sub>m,±2</sub> by weighted least squares, plus χ²/dof: a check of the map and of the model |
| not known (e.g. m = 4 without `--k0`) | 3 or more | `full` | K<sub>m,0</sub>, K<sub>m,±2</sub> by weighted least squares |
| not known | 2 | `noconj` (only if asked) | assumes K<sub>m,−2</sub> = 0 (section 9); with a 90° pair, K<sub>m,0</sub> is exact even if K<sub>m,−2</sub> ≠ 0 |

`--mode full` with a map fits K<sub>2,0</sub> on top of it: the fitted value is the residual left by the map, which should be ≈ 0.

**Angles.** By default `ANGLE` is θ, the beam polarization angle in the detector frame. With `--clocking`, `ANGLE` is the rotation-stage angle χ and `θ = phi_lab − χ` (eq. 4). Moduli and `r` do not depend on the absolute angle, only `Δψ` does (remark 1.2). Choose Δ = 45° and avoid multiples of 90° (no solution) and of 60° (hexagonal lattice). The script prints the noise amplification `G = 1/|sin 2Δ|` and warns about bad choices.

**Which harmonics are computed:**
* **3 or more angles:** values and kernel maps for **m = 2 and m = 4**. m = 2 uses the spurious map if given; m = 4 has K<sub>4,0</sub> fitted.
* **2 angles plus the spurious map:** **only m = 2**, with a warning. K<sub>4,0</sub> is unknown (the map is m = 2 only) and two angles cannot determine it. Giving `--k0 4 RE IM [SIGMA]` brings m = 4 back.
* **`--harmonics`** overrides this choice.

The kernel maps (counts, |K<sub>m,+2</sub>|, |K<sub>m,−2</sub>|, r, Δψ, |K<sub>m,0</sub>|) are drawn by default on a 20×20 grid. `--maps N` changes the grid, `--maps 0` turns them off.

Three angles (0°, 90°, 45°, the programme of section 9.2) and the spurious map: everything for m = 2 and 4:

```bash
python XCFconjugate.py --run 0 /data/0Deg/ --run 90 /data/90Deg/ --run 45 /data/45Deg/ --spmap SpMap.fits
```

Two angles and the spurious map: m = 2 only:

```bash
python XCFconjugate.py --run 0 /data/GPD35/0Deg/ --run 45 /data/GPD35/45Deg/ --spmap SpMap.fits
```

Check the implementation against the worked example of section 6:

```bash
python XCFconjugate.py --selftest
```

Other options: `--A` (polarization degree, default 1), `--mode`, `--no-peak-cut`, `--nsigma`, `--edge-cut`, `--harmonics`, `--k0 M RE IM [SIGMA]`, `--min-counts` (events per run in a map bin), `--target-r R` (events needed to detect r at 3σ, eq. 55), `--no-show`.

In Python:

```python
from XCFconjugate import ConjugateModulation

cm = ConjugateModulation([(0., '/data/0Deg/'), (90., '/data/90Deg/'), (45., '/data/45Deg/')],  # (angle [deg], GRun or path)
                         A=1., spmap='SpMap.fits')    # harmonics=None: 2 and 4 with 3 angles, 2 with two
cm.SolveAll()                          # prints a table per harmonic
res = cm.results[2]                    # KernelResult
print(res.K2, res.Km2)                 # complex K_2,+2 and K_2,-2
print(res.derived['r'])                # (value, stat, syst)
print(cm.RequiredEvents(r=0.05, nSigma=3, m=2))
cm.PlotSummary()                       # phi distributions + reduced moments with the fitted ellipse
cm.PlotMaps(4, nBins=20)               # counts, |K_4,+2|, |K_4,-2|, r, Δψ, |K_4,0| per bin
cm.PlotMaps(2, nBins=20).GDraw()       # GDraw shows all the figures
```

**What it prints for each harmonic:** Re and Im of every element, plus `|K_m,+2|`, `|K_m,−2|`, `r` and `Δψ`, each with **stat** and **syst** errors. When the system is over-determined it adds χ²/dof. With two angles it also prints `N_cross` (eq. 61), the number of events above which more statistics stops helping because the K<sub>m,0</sub> systematic dominates.

**Statistical errors** come from the measured per-event (co)variance of cos mφ and sin mφ in each run. This is eq. (48) without the isotropic approximation, propagated through the linear solution. For 0°/45° they reproduce the note's Table 2 Monte Carlo (0.0158 for N<sub>tot</sub> = 8000).

**The plots:**
* **Summary.** The φ distribution of every run with its m = 2, 4 Fourier description. For each harmonic, the reduced moments `d_j` in the complex plane together with the model ellipse `M(θ)`, θ ∈ [0°, 180°), on which every run must lie.
* **Maps.** The same solution in every bin. For m = 2 with the spurious map, the |K<sub>2,0</sub>| panel shows the map as seen by the events. Bins with fewer than `--min-counts` events in any run are left empty. In low-count bins `|K_m,−2|` and `r` are biased upward by noise, because a modulus is always positive. Trust the global numbers, and use the maps for spatial trends.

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
