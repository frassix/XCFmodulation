"""Conjugate modulation from two polarization angles (note "Extracting the kernel elements from two arbitrary
polarization angles"): spurious maps for m=2 (cos/sin 2phi) and m=4 (cos/sin 4phi) from unpolarized 0/90 deg runs,
spurious-corrected M2 and M4 maps of every run, and the analytic kernel elements K_m,+2, K_m,-2, r and Delta psi.

Model (eq. 3): M_m(theta) = <exp(i m phi)> = K_m,0 + A/2 K_m,+2 exp(+2i theta) + A/2 K_m,-2 exp(-2i theta)
"""
import argparse
import itertools
import os

import numpy as np
from astropy.io import fits
from matplotlib import pyplot as plt

from XCFGraph import GFigure
from XCFgpd import GPD
from XCFreader import GRun

V_ISO = 0.5          # per-event variance of cos(m phi), sin(m phi) in the isotropic approximation (eq. 49)
HARMONICS = (2, 4)
SNR_K = 2.           # kernel and spurious maps: grid where the value is >= 2 sigma in most bins
SNR_RUN = 5.         # corrected M2/M4 maps of each run: >= 5 sigma, i.e. angle error <~ 6 deg per bin
BIN_CHOICES = (300, 150, 100, 75, 60, 50, 40, 30, 25, 20, 15, 12, 10, 8, 6, 5, 4, 3, 2)
K_NAMES = ('|K+2|', '|K-2|', 'r', 'Delta psi')


# ---------------------------------------------------------------- math
def TwoAngleClosedForm(d1, d2, theta1, theta2, A=1.):
    """Eqs. (33)-(37): (K_m,+2, K_m,-2) from the reduced moments d_j = M_j - K_m,0 of two runs (works on arrays)."""
    c1, s1, c2, s2 = np.cos(2*theta1), np.sin(2*theta1), np.cos(2*theta2), np.sin(2*theta2)
    L = c1*s2 - c2*s1
    P = (s2*np.real(d1) - s1*np.real(d2))/L
    S = (c1*np.real(d2) - c2*np.real(d1))/L
    T = (s2*np.imag(d1) - s1*np.imag(d2))/L
    R = (c1*np.imag(d2) - c2*np.imag(d1))/L
    return ((P+R) + 1j*(T-S))/A, ((P-R) + 1j*(T+S))/A


def Propagate(func, x, cov, h=1e-7):
    """Value and error of func(x) with linear propagation of the covariance cov (numerical gradient)."""
    x = np.asarray(x, dtype=float)
    grad = np.array([(func(x + h*e) - func(x - h*e))/(2*h) for e in np.eye(len(x))])
    return func(x), np.sqrt(max(grad @ cov @ grad, 0.))


def WrapDeg(angle, period=360.):
    """Wraps an angle in degrees to (-period/2, period/2]."""
    return -((-np.asarray(angle) + period/2) % period - period/2)


def BinnedMean(values, idx, nBins):
    """Per-bin mean of (complex) values and per-bin counts; mean is 0 in empty bins."""
    counts = np.bincount(idx, minlength=nBins).astype(float)
    total = np.bincount(idx, np.real(values), nBins) + 1j*np.bincount(idx, np.imag(values), nBins)
    mean = np.divide(total, counts, out=np.zeros(nBins, complex), where=counts > 0)
    return mean, counts


def AutoBins(countsAt, target, choices=BIN_CHOICES):
    """Finest grid in choices where at least half of the events sit in bins with error sqrt(V/n) <= target."""
    for nBins in choices:
        n = countsAt(nBins)
        with np.errstate(divide='ignore'):
            good = (n > 0) & (np.sqrt(V_ISO/n) <= target)
        if n[good].sum() >= 0.5*n.sum():
            return nBins
    return choices[-1]


def Divisors(n):
    """Divisors of n from n down to 2 (grids a map of n x n bins can be rebinned to)."""
    return tuple(d for d in range(n, 1, -1) if n % d == 0)


RECON_PATTERN = '*_recon.fits'   # files read in each run directory (changed with --pattern)


def ReadRun(path, nSigma):
    """Reads a file, or every RECON_PATTERN file in a directory (one directory per angle), with the standard cuts,
    and keeps the events under its own PHA peak (nSigma)."""
    run = GRun(path, pattern=RECON_PATTERN)
    peak = run.CutUnderPeak(nSigma)
    return run, peak


# ---------------------------------------------------------------- spurious maps
class SpuriousMaps():
    """Spurious maps K_m,0 for m=2 and m=4 from unpolarized runs at 0 and 90 deg (or read from a SpMap file)."""

    def __init__(self, grid, Q, U, Qerr, Uerr, counts, primary=None):
        """Q, U, Qerr, Uerr: dicts m -> map in units of 2cos(m phi), 2sin(m phi) (as in SpMap files)."""
        self.grid, self.Q, self.U, self.Qerr, self.Uerr = grid, Q, U, Qerr, Uerr
        self.counts = counts
        self.primary = primary

    @classmethod
    def FromRuns(cls, path0, path90, nSigma=3., mapbins=300):
        """Builds both maps: Q_sp = (Q_0 + Q_90)/2 per bin, error as in XCFspurious (same formula for m=4)."""
        print('\n' + '-'*30 + 'SPURIOUS MAPS (m=2 and m=4)' + '-'*30)
        run0, peak0 = ReadRun(path0, nSigma)
        run90, _ = ReadRun(path90, nSigma)
        grid = GPD(mapbins=mapbins)
        nb = mapbins*mapbins
        Q, U, Qerr, Uerr = {}, {}, {}, {}
        for m in HARMONICS:
            maps = []
            for run in (run0, run90):
                idx = run.BinIndexes(grid)
                counts = np.bincount(idx, minlength=nb).astype(float)
                q = np.divide(np.bincount(idx, 2*np.cos(m*run.GetPhi()), nb), counts, out=np.zeros(nb), where=counts > 0)
                u = np.divide(np.bincount(idx, 2*np.sin(m*run.GetPhi()), nb), counts, out=np.zeros(nb), where=counts > 0)
                maps.append((q.reshape(mapbins, mapbins), u.reshape(mapbins, mapbins), counts.reshape(mapbins, mapbins)))
            (Q0, U0, C0), (Q90, U90, C90) = maps
            Q[m], U[m] = (Q0+Q90)/2., (U0+U90)/2.
            ok = (C0 > 1) & (C90 > 1)
            with np.errstate(divide='ignore', invalid='ignore'):
                Qerr[m] = np.where(ok, 0.5*np.sqrt((2-Q0**2)/(C0-1)+(2-Q90**2)/(C90-1)), 0)
                Uerr[m] = np.where(ok, 0.5*np.sqrt((2-U0**2)/(C0-1)+(2-U90**2)/(C90-1)), 0)
        par0 = peak0[0]
        return cls(grid, Q, U, Qerr, Uerr, C0 + C90, primary=[par0[1]-par0[2], par0[1]+par0[2]])

    @classmethod
    def FromFile(cls, path):
        """Reads a SpMap file: HDUs 1, 2, 5, 6 for m=2 (as GPD.ReadSpurious) and Q4_SP, U4_SP, Q4ERR, U4ERR for m=4."""
        nBins = fits.getheader(path, 1)['NAXIS1']
        sp = GPD(mapbins=nBins)
        sp.ReadSpurious(path)
        Q, U, Qerr, Uerr = {2: sp.GetQ()}, {2: sp.GetU()}, {2: sp.GetQerr()}, {2: sp.GetUerr()}
        with fits.open(path) as hdul:
            counts = np.array(hdul[4].data)
            primary = np.array(hdul[0].data)
            names = [hdu.name for hdu in hdul]
            if all(name in names for name in ('Q4_SP', 'U4_SP', 'Q4ERR', 'U4ERR')):
                Q[4], U[4] = np.array(hdul['Q4_SP'].data), np.array(hdul['U4_SP'].data)
                Qerr[4], Uerr[4] = np.array(hdul['Q4ERR'].data), np.array(hdul['U4ERR'].data)
            else:
                print(f'WARNING: {path} has no m=4 spurious map (Q4_SP, U4_SP, Q4ERR, U4ERR): m=4 is skipped')
        return cls(GPD(mapbins=nBins), Q, U, Qerr, Uerr, counts, primary=primary)

    def Has(self, m):
        """True if the spurious map of harmonic m is available."""
        return m in self.Q

    def Save(self, path, numGPD=35):
        """Writes the SpMap file (same HDUs as XCFspurious.SaveMaps) plus Q4_SP, U4_SP, Q4ERR, U4ERR."""
        hdr = fits.Header()
        hdr['GPD_NUM'] = numGPD
        hdr['PHA_BIN'] = "PHA_MIN, PHA_MAX"
        hdr['Comment'] = 'Q and U spurious map (m=2), plus m=4 (Q4_SP, U4_SP)'
        hdus = [fits.PrimaryHDU(data=self.primary, header=hdr),
                fits.ImageHDU(data=self.Q[2], name='Q_SP'), fits.ImageHDU(data=self.U[2], name='U_SP'),
                fits.ImageHDU(data=np.sqrt(self.Q[2]**2 + self.U[2]**2), name='M_SP'),
                fits.ImageHDU(data=self.counts, name='COUNTS'),
                fits.ImageHDU(data=self.Qerr[2], name='QERR'), fits.ImageHDU(data=self.Uerr[2], name='UERR')]
        if self.Has(4):
            hdus += [fits.ImageHDU(data=self.Q[4], name='Q4_SP'), fits.ImageHDU(data=self.U[4], name='U4_SP'),
                     fits.ImageHDU(data=self.Qerr[4], name='Q4ERR'), fits.ImageHDU(data=self.Uerr[4], name='U4ERR')]
        fits.HDUList(hdus).writeto(path, overwrite=True)
        print(f'Spurious maps saved: {path}')

    def AsGPD(self):
        """GPD carrying the m=2 map, for GRun.MakeMaps (subtracts Q_SP, U_SP from q, u of every event)."""
        gpd = GPD(mapbins=self.grid.GetRows())
        gpd.SetSpuriousMap(self.Q[2], self.U[2])
        gpd.SetSPErrorMap(self.Qerr[2], self.Uerr[2])
        return gpd

    def PerEvent(self, m, run):
        """K_m,0 = (Q_sp + iU_sp)/2 of the map bin of every event of run."""
        idx = run.BinIndexes(self.grid)
        return 0.5*(self.Q[m].ravel()[idx] + 1j*self.U[m].ravel()[idx])

    def ErrorCovariance(self, m, runs):
        """Covariance (2N x 2N) of the reduced moments of runs due to the map errors (systematic, eq. 59)."""
        nb = self.grid.GetRows()*self.grid.GetColumns()
        w = np.array([np.bincount(run.BinIndexes(self.grid), minlength=nb)/len(run.GetPhi()) for run in runs])
        S = np.zeros((2*len(runs), 2*len(runs)))
        for k, err in ((0, self.Qerr[m]), (1, self.Uerr[m])):
            sigma2 = np.nan_to_num(0.5*np.asarray(err, float).ravel())**2   # bins with 1-2 counts can have NaN errors
            S[k::2, k::2] = (w*sigma2) @ w.T   # Cov(eps_j, eps_k) = sum_b w_jb w_kb sigma_b^2
        return S

    def Rebinned(self, m, nBins):
        """K_m,0 and counts of the map merged into nBins x nBins bins (counts-weighted; nBins must divide the grid)."""
        n = self.grid.GetRows()
        f = n//nBins
        C = np.asarray(self.counts, float)
        K = 0.5*(self.Q[m] + 1j*self.U[m])
        Csum = C.reshape(nBins, f, nBins, f).sum(axis=(1, 3))
        Ksum = (C*K).reshape(nBins, f, nBins, f).sum(axis=(1, 3))
        return np.divide(Ksum, Csum, out=np.zeros_like(Ksum), where=Csum > 0), Csum

    def Plot(self, m, out=None, nBins=None):
        """Draws |K_m,0| and the components Q_sp, U_sp of the spurious map (rebinned for display, automatic grid unless nBins)."""
        C = np.asarray(self.counts, float)
        Kmean = np.sum(C*0.5*(self.Q[m] + 1j*self.U[m]))/C.sum()
        Kglob = abs(Kmean)
        if nBins is None:
            nBins = AutoBins(lambda nb: self.Rebinned(m, nb)[1].ravel(), Kglob/SNR_K, Divisors(self.grid.GetRows()))
        K, counts = self.Rebinned(m, nBins)
        with np.errstate(divide='ignore'):
            show = (counts > 0) & (np.sqrt(V_ISO/counts) <= Kglob)
        grid = f'   [{nBins}x{nBins} bins, display only]'
        MapHist(np.where(show, np.abs(K), np.nan), rf'$|K_{{{m},0}}|$',
                rf'Spurious map m={m}: mean $|K_{{{m},0}}|$ = {Kglob:.4f}{grid}', f'spurious_m{m}', out, vmin=0.)
        for comp, z, mean, trig in (('Q', 2*K.real, 2*Kmean.real, 'cos'), ('U', 2*K.imag, 2*Kmean.imag, 'sin')):
            z = np.where(show, z, np.nan)
            finite = z[np.isfinite(z)]
            lim = np.percentile(np.abs(finite), 99) if finite.size else 1.
            label = rf'${comp}_{{sp}}^{{({m})}}$'
            MapHist(z, label, rf'Spurious map m={m}: {label} = $\langle 2\{trig}\,{m}\phi \rangle$ = {mean:+.4f}{grid}',
                    f'spurious_m{m}_{comp}', out, vmin=-lim, vmax=lim)


# ---------------------------------------------------------------- one polarized run
class PolarizedRun():
    """Run at one lab angle: events corrected with the spurious maps, moments M2 and M4."""

    def __init__(self, path, labAngle, spurious, nSigma=3.):
        """Reads the run (own PHA peak cut), subtracts the m=2 map from q, u (GRun.MakeMaps) and the m=4 map."""
        self.lab = labAngle
        self.tag = f'deg{labAngle:g}'                     # file names
        self.label = rf'${labAngle:g}^\circ$'            # titles
        self.run, self.peak = ReadRun(path, nSigma)
        self.run.MakeMaps(spurious.AsGPD())           # q, u of every event minus Q_SP, U_SP of its bin
        self.w = {2: 0.5*(self.run.GetQ() + 1j*self.run.GetU())}
        if spurious.Has(4):
            self.w[4] = np.exp(4j*self.run.GetPhi()) - spurious.PerEvent(4, self.run)

    def Moment(self, m):
        """Mean of the corrected exp(i m phi) and its 2x2 covariance (Re, Im)."""
        w = self.w[m]
        return w.mean(), np.cov(np.vstack((w.real, w.imag)))/len(w)

    def MeasuredAngle(self):
        """Measured polarization angle psi = 1/2 arg M2 (corrected) [deg]."""
        return 0.5*np.degrees(np.angle(self.Moment(2)[0]))

    def Binned(self, m, grid):
        """Per-bin corrected moment and counts on the GPD grid `grid`."""
        nb = grid.GetRows()*grid.GetColumns()
        return BinnedMean(self.w[m], self.run.BinIndexes(grid), nb)

    def PlotMoments(self, m, out=None, nBins=None):
        """Maps and distributions of the corrected amplitude 2|M_m| and angle 1/2 arg M_m (automatic grid unless nBins)."""
        d, cov = self.Moment(m)
        auto = nBins is None
        if auto:
            nBins = AutoBins(lambda nb: self.Binned(m, GPD(mapbins=nb))[1], abs(d)/SNR_RUN)
        M, counts = self.Binned(m, GPD(mapbins=nBins))
        with np.errstate(divide='ignore'):
            show = (counts > 0) & (np.sqrt(V_ISO/counts) <= 2*abs(d)/SNR_RUN) if auto else counts > 0
        show = show.reshape(nBins, nBins)
        amp, samp = Propagate(lambda x: 2*np.hypot(*x), [d.real, d.imag], cov)
        ang, sang = Propagate(lambda x: 0.5*np.degrees(np.arctan2(x[1], x[0])), [d.real, d.imag], cov)
        name = 'Modulation' if m == 2 else 'Amplitude'
        grid = f'   [{nBins}x{nBins} bins]'
        MapHist(np.where(show, 2*np.abs(M).reshape(nBins, nBins), np.nan), rf'$2|M_{m}|$',
                rf'{self.label}: {name} $2|M_{m}|$ (spurious corrected) = {amp:.4f} ± {samp:.4f}{grid}',
                f'{self.tag}_M{m}_amplitude', out, vmin=0.)
        MapHist(np.where(show, 0.5*np.degrees(np.angle(M)).reshape(nBins, nBins), np.nan), rf'$\frac{{1}}{{2}}\arg M_{m}$ [$^\circ$]',
                rf'{self.label}: angle $\frac{{1}}{{2}}\arg M_{m}$ (spurious corrected) = {ang:.2f} ± {sang:.2f}$^\circ${grid}',
                f'{self.tag}_M{m}_angle', out, vmin=-90., vmax=90.)


# ---------------------------------------------------------------- two-angle analysis
class TwoAngleKernel():
    """Analytic two-angle inversion (sections 3-8) for one pair of runs, globally and in spatial bins."""

    def __init__(self, runA, runB, thetaA, thetaB, spurious, A=1.):
        """thetaA, thetaB: polarization angles in the detector frame [deg]."""
        self.runs = (runA, runB)
        self.thetas = np.radians([thetaA, thetaB])
        self.spurious = spurious
        self.A = A
        self.tag = f'{runA.tag}_{runB.tag}'                # file names
        self.label = f'{runA.label} & {runB.label}'        # titles
        self.delta = thetaA - thetaB
        self.sin2d = abs(np.sin(2*np.radians(self.delta)))
        self.results = {}

    def Solve(self, m):
        """Global K_m,+2 and K_m,-2 with statistical and (spurious map) systematic covariances; stores the result."""
        moments = [run.Moment(m) for run in self.runs]
        y = np.array([moments[0][0].real, moments[0][0].imag, moments[1][0].real, moments[1][0].imag])
        C = np.zeros((4, 4))
        C[:2, :2], C[2:, 2:] = moments[0][1], moments[1][1]
        L = np.column_stack([self._Params(e) for e in np.eye(4)])     # the inversion is linear: p = L y
        p = L @ y
        cov = L @ C @ L.T
        syst = L @ self.spurious.ErrorCovariance(m, [run.run for run in self.runs]) @ L.T
        functions = {'|K+2|': lambda x: np.hypot(x[0], x[1]),
                     '|K-2|': lambda x: np.hypot(x[2], x[3]),
                     'r': lambda x: np.hypot(x[2], x[3])/np.hypot(x[0], x[1])}
        ref = WrapDeg(np.degrees(np.arctan2(p[1], p[0]) - np.arctan2(p[3], p[2])))
        functions['Delta psi'] = lambda x: ref + WrapDeg(np.degrees(np.arctan2(x[1], x[0]) - np.arctan2(x[3], x[2])) - ref)
        derived = {}
        for name, f in functions.items():
            value, stat = Propagate(f, p, cov)
            derived[name] = (value, stat, Propagate(f, p, syst)[1])
        self.results[m] = dict(params=p, cov=cov, syst=syst, derived=derived, d=[mo[0] for mo in moments])
        return self.results[m]

    def _Params(self, y):
        """(Re K+2, Im K+2, Re K-2, Im K-2) from y = (Re d1, Im d1, Re d2, Im d2) with the closed form."""
        Kp, Km = TwoAngleClosedForm(y[0] + 1j*y[1], y[2] + 1j*y[3], *self.thetas, self.A)
        return np.array([Kp.real, Kp.imag, Km.real, Km.imag])

    def BinSigma(self, n1, n2):
        """Statistical error of each component of K_m,+-2 in a bin with n1, n2 events (eq. 51)."""
        with np.errstate(divide='ignore'):
            return np.sqrt(V_ISO*(1/n1 + 1/n2))/(self.A*self.sin2d)

    def AutoBins(self, m):
        """Finest grid where at least half of the events sit in bins with sigma <= |K_m,-2|/2 (signal above noise)."""
        target = self.results[m]['derived']['|K-2|'][0]/SNR_K
        for nBins in BIN_CHOICES:
            grid = GPD(mapbins=nBins)
            n1, n2 = (self.runs[j].Binned(m, grid)[1] for j in (0, 1))
            good = (n1 > 0) & (n2 > 0) & (self.BinSigma(n1, n2) <= target)
            if (n1+n2)[good].sum() >= 0.5*(n1.sum()+n2.sum()):
                return nBins
        return BIN_CHOICES[-1]

    def Maps(self, m, nBins=None):
        """Per-bin |K+2|, |K-2|, r, Delta psi on an nBins grid (None: AutoBins); returns (maps, nBins)."""
        auto = nBins is None
        if auto:
            nBins = self.AutoBins(m)
        grid = GPD(mapbins=nBins)
        (d1, n1), (d2, n2) = (run.Binned(m, grid) for run in self.runs)
        if auto:   # show only the bins where the statistical error is below the signal
            show = (n1 > 0) & (n2 > 0) & (self.BinSigma(n1, n2) <= self.results[m]['derived']['|K-2|'][0])
        else:
            show = (n1 >= 10) & (n2 >= 10)
        Kp, Km = TwoAngleClosedForm(d1, d2, *self.thetas, self.A)
        with np.errstate(divide='ignore', invalid='ignore'):
            values = {'|K+2|': np.abs(Kp), '|K-2|': np.abs(Km), 'r': np.abs(Km)/np.abs(Kp),
                      'Delta psi': WrapDeg(np.degrees(np.angle(Kp) - np.angle(Km)))}
        maps = {name: np.where(show, z, np.nan).reshape(nBins, nBins) for name, z in values.items()}
        print(f'{self.tag} m={m}: kernel maps on {nBins}x{nBins} bins ({"automatic" if auto else "given"}), '
              f'{show.sum()} bins shown')
        return maps, nBins

    def Summary(self, m):
        """Text table of the global result of harmonic m."""
        res = self.results[m]
        stat, syst = np.sqrt(np.diag(res['cov'])), np.sqrt(np.diag(res['syst']))
        lines = ['\n' + '='*90,
                 f'{self.tag}   m = {m}   theta = {np.degrees(self.thetas[0]):.2f}, {np.degrees(self.thetas[1]):.2f} deg   '
                 f'Delta = {self.delta:.2f} deg   G = 1/|sin 2Delta| = {1/self.sin2d:.2f}   A = {self.A}',
                 f'{"":16s}{"value":>12s}{"stat":>11s}{"syst":>11s}']
        for k, name in enumerate(('Re K+2', 'Im K+2', 'Re K-2', 'Im K-2')):
            lines.append(f'{name.replace("K", f"K_{m},"):16s}{res["params"][k]:+12.6f}{stat[k]:11.6f}{syst[k]:11.6f}')
        for name, (value, s1, s2) in res['derived'].items():
            label = name.replace('K', f'K_{m},') + (' [deg]' if name == 'Delta psi' else '')
            lines.append(f'{label:16s}{value:+12.6f}{s1:11.6f}{s2:11.6f}')
        value, s1, _ = res['derived']['|K-2|']
        if value < 2*s1:
            lines.append(f'NOTE: |K_{m},-2| is below 2 sigma: its maps show mostly noise')
        lines.append('='*90)
        return '\n'.join(lines)

    def PlotMaps(self, m, nBins=None, out=None):
        """One figure (map + distribution) for each of |K+2|, |K-2|, r and Delta psi of harmonic m."""
        maps, nBins = self.Maps(m, nBins)
        labels = {'|K+2|': rf'$|K_{{{m},+2}}|$', '|K-2|': rf'$|K_{{{m},-2}}|$',
                  'r': rf'$r_{m} = |K_{{{m},-2}}|/|K_{{{m},+2}}|$', 'Delta psi': rf'$\Delta\psi_{m}$ [$^\circ$]'}
        for name in K_NAMES:
            value, stat, syst = self.results[m]['derived'][name]
            unit = r'$^\circ$' if name == 'Delta psi' else ''
            symbol = labels[name].split(' [')[0].split(' = ')[0]
            title = (f'{self.label}  m={m}: {symbol} = {value:.4f} ± {stat:.4f} (stat) ± {syst:.4f} (syst){unit}'
                     f'   [{nBins}x{nBins} bins]')
            limits = dict(vmin=-180., vmax=180.) if name == 'Delta psi' else dict(vmin=0.)
            MapHist(maps[name], labels[name], title, f'{self.tag}_m{m}_{name.replace("|", "").replace(" ", "")}', out, **limits)


# ---------------------------------------------------------------- plotting helper
def MapHist(z, label, title, fileName, out=None, vmin=None, vmax=None, nHist=50):
    """Figure with the map z (NaN = empty bin) and the distribution of its values; saved as out/fileName.png."""
    Fig = GFigure(1, 2, figsize=(13, 5.5))
    finite = z[np.isfinite(z)]
    if vmin is None:
        vmin = np.percentile(finite, 1) if finite.size else 0.
    if vmax is None:
        vmax = np.percentile(finite, 99) if finite.size else 1.
    mapId = Fig.AddMap(z, vmin=vmin, vmax=vmax)
    Fig.AddColorBar(mapId, label)
    Fig.AxesLabels('X [mm]', 'Y [mm]')
    Fig.SetTitle(label)
    if finite.size:
        Fig.AddHist(finite, nHist, (min(vmin, finite.min()), max(vmax, finite.max())), label=f'{finite.size} bins', position=1)
        Fig.TurnOnLegend(1)
    Fig.AxesLabels(label, 'Bins', position=1)
    Fig.TurnOnGrid(1)
    Fig.SetFigureTitle(title)
    if out:
        Fig.Save(os.path.join(out, fileName + '.png'))
    return Fig


def AssignAngles(runs):
    """theta_j = psi_1 + s (lab_j - lab_1): phase from the measured angle of the first run, separation from the stage,
    direction s = +-1 from the measured angles; prints the comparison."""
    psi = np.array([run.MeasuredAngle() for run in runs])
    lab = np.array([run.lab for run in runs])
    deviations = {s: WrapDeg(psi - psi[0] - s*(lab - lab[0]), 180.) for s in (+1, -1)}
    s = min(deviations, key=lambda k: np.abs(deviations[k]).sum())
    thetas = psi[0] + s*(lab - lab[0])
    print('\n' + '-'*30 + 'POLARIZATION ANGLES' + '-'*30)
    print(f'Direction from the data: theta = psi({runs[0].tag}) {"+" if s > 0 else "-"} (lab - {lab[0]:g})')
    print(f'{"run":>12s}{"lab [deg]":>11s}{"measured psi":>14s}{"theta used":>12s}{"psi-theta":>11s}')
    for run, p, t in zip(runs, psi, thetas):
        print(f'{run.tag:>12s}{run.lab:11.2f}{p:14.2f}{WrapDeg(t, 180.):12.2f}{WrapDeg(p - t, 180.):11.2f}')
    if np.abs(deviations[s]).max() > 5.:
        print('WARNING: measured and stage angles differ by more than 5 deg: check the --deg values')
    return thetas


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Conjugate modulation (K_m,+2, K_m,-2, r) from two polarization angles, m = 2 and 4.')
    parser.add_argument('--deg', nargs=2, action='append', metavar=('ANGLE', 'PATH'), default=[], required=True,
                        help='Lab angle [deg] and file or directory of a polarized run (all the --pattern files in the '
                             'directory are stacked); repeat for every angle (2 expected)')
    parser.add_argument('--pattern', type=str, default=RECON_PATTERN,
                        help=f'Files read in every run directory (default {RECON_PATTERN})')
    parser.add_argument('--sp0', type=str, help='Unpolarized run at 0 deg for the spurious maps (file or directory)')
    parser.add_argument('--sp90', type=str, help='Unpolarized run at 90 deg for the spurious maps (file or directory)')
    parser.add_argument('--spmap', type=str, help='Ready spurious map file (instead of --sp0/--sp90); needs the m=4 HDUs for m=4')
    parser.add_argument('--A', type=float, default=1., help='Polarization degree of the beam (default 1)')
    parser.add_argument('--nsigma', type=float, default=3., help='PHA peak cut width in sigma, per run (default 3)')
    parser.add_argument('--bins', type=int, default=None, help='Grid of the kernel maps (default: automatic, see README)')
    parser.add_argument('--pol-bins', type=int, default=None, help='Grid of the corrected M2/M4 maps of every run (default: automatic)')
    parser.add_argument('--out', type=str, default=None, help='Folder where the plots are saved as PNG (created if missing)')
    parser.add_argument('--save-spmap', action='store_true', help='Also save the spurious maps (m=2 and m=4) as OUT/SpMap.fits')
    parser.add_argument('--no-show', action='store_true', help='Do not open the plot windows')
    args = parser.parse_args()

    if bool(args.spmap) == bool(args.sp0 or args.sp90) or (not args.spmap and not (args.sp0 and args.sp90)):
        parser.error('give either --sp0 and --sp90, or --spmap')
    if len(args.deg) < 2:
        parser.error('give at least two --deg ANGLE PATH')
    if args.save_spmap and not args.out:
        parser.error('--save-spmap needs --out')
    if args.out:
        os.makedirs(args.out, exist_ok=True)
    RECON_PATTERN = args.pattern

    Spurious = SpuriousMaps.FromFile(args.spmap) if args.spmap else SpuriousMaps.FromRuns(args.sp0, args.sp90, args.nsigma)
    if args.save_spmap:
        Spurious.Save(os.path.join(args.out, 'SpMap.fits'))
    harmonics = [m for m in HARMONICS if Spurious.Has(m)]
    for m in harmonics:
        Spurious.Plot(m, args.out)

    Runs = [PolarizedRun(path, float(angle), Spurious, args.nsigma) for angle, path in args.deg]
    for run in Runs:
        for m in harmonics:
            run.PlotMoments(m, args.out, args.pol_bins)
    Thetas = AssignAngles(Runs)

    for (i, runA), (j, runB) in itertools.combinations(enumerate(Runs), 2):
        pair = TwoAngleKernel(runA, runB, Thetas[i], Thetas[j], Spurious, args.A)
        if pair.sin2d < 0.2:
            print(f'\nSKIPPED {pair.tag}: Delta = {pair.delta:.1f} deg is close to k*90 deg, K+2 and K-2 cannot be separated (eq. 22)')
            continue
        if abs(WrapDeg(pair.delta, 60.)) < 1.:
            print(f'\nWARNING {pair.tag}: Delta = {pair.delta:.1f} deg is a multiple of 60 deg: lattice systematics (eq. 25)')
        for m in harmonics:
            pair.Solve(m)
            print(pair.Summary(m))
            pair.PlotMaps(m, args.bins, args.out)
    if args.out:
        print(f'\nPlots saved in {args.out}')
    if not args.no_show:
        plt.show(block=True)
