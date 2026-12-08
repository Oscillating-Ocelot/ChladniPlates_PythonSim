"""Generates every result file for the two equal-area plates (180 mm square, 203.1 mm circle, 1 mm Aluminium)."""
import numpy as np, csv, os, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.tri as mtri
from scipy.signal import find_peaks
from chladni import *
OUT = os.environ.get('OUT', 'results'); os.makedirs(OUT, exist_ok=True); G = 9.81
FS = np.arange(50, 3000.01, 0.25)

def gains(P, f, tilt=0.0, eta=0.01):
    w, c = P.response(f, tilt=tilt, eta=eta); a = np.abs(w).max()
    return w, P.rms(w), a, G / ((2 * np.pi * f)**2 * a) * 1e6      # field, rms/q, peak/q, hub amplitude (um) for 1 g at the antinode

def draw(ax, P, wv, title):
    x, y = P.mesh.p * 1e3; tr = mtri.Triangulation(x, y, P.mesh.t.T)
    amp = np.abs(wv); phi = -0.5 * np.angle(np.sum(P.vw * wv**2)); z = wv * np.exp(1j * phi)
    quad = np.sqrt(np.sum(P.vw * z.imag**2) / np.sum(P.vw * z.real**2))
    ax.tripcolor(tr, 1 - amp / amp.max(), shading='gouraud', cmap='gray', vmin=0, vmax=1)
    ax.tricontour(tr, z.real, levels=[0], colors='r', linewidths=0.9)
    ax.add_patch(plt.Circle((0, 0), P.rc * 1e3, fc='none', ec='c', lw=0.8)); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(f'{title}\npeak |w|/hub = {amp.max():.1f}, out-of-phase {quad:.2f}', fontsize=8)

def sheet(S, C, freqs, tilt, name, eta=0.01):
    fig, axs = plt.subplots(len(freqs), 2, figsize=(6, 3 * len(freqs)), facecolor='#444')
    for i, f in enumerate(freqs):
        for P, ax, nm in [(S, axs[i, 0], 'Square'), (C, axs[i, 1], 'Circle')]:
            draw(ax, P, P.response(f, tilt=tilt, eta=eta)[0], f'{nm} {f:g} Hz'); ax.title.set_color('w')
    fig.suptitle(f'Same frequency on both plates | hub tilt {tilt:g}, loss factor {eta:g}\nwhite = near-nodal (powder proxy), red = nodal line', color='w', fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(f'{OUT}/{name}.png', dpi=110, facecolor='#444'); plt.close(fig)

if __name__ == '__main__':
    S, C = Plate('square', nmodes=80), Plate('circle', nmodes=80); rows = {}
    tilt = 0.0
    for nm, P in [('sq', S), ('ci', C)]:
        rows[nm, tilt] = np.array([gains(P, f, tilt)[1:] for f in FS])
    with open(f'{OUT}/sweep_50-3000Hz.csv', 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['f_Hz'] + [f'{n}_{k}_tilt0.0' for n in ['sq', 'ci'] for k in ['rms_over_hubamp', 'peak_over_hubamp', 'hubamp_um_for_1g']])
        for i, f in enumerate(FS):
            wr.writerow([f] + [round(rows[n, tilt][i, j], 6) for n in ['sq', 'ci'] for j in range(3)])
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.semilogy(FS, rows['sq', tilt][:, 0], label='square')
    ax.semilogy(FS, rows['ci', tilt][:, 0], label='circle')

    for P, c in [(S, 'C0'), (C, 'C1')]:
        for fm in P.f[P.f < 3000]:
            ax.axvline(fm, color=c, ls=':', lw=0.5)

    ax.set_title('RMS displacement / hub amplitude (symmetric excitation)')
    ax.set_xlabel('Driving frequency (Hz)')
    ax.set_ylabel('RMS |w| / hub amplitude')
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{OUT}/sweep_response.png', dpi=110)
    plt.close(fig)
    sheet(S, C, [88.75, 93.5, 357, 533.75, 1085.5, 1537.5, 1779.75], 0.0, 'patterns_ideal_symmetric_drive')
    S_fine = Plate('square', h=2.5e-3, nmodes=80)
    C_fine = Plate('circle', h=2.5e-3, nmodes=80)

    print("Original square:", S.f[:5])
    print("Fine square:", S_fine.f[:5])
    print("Original circle:", C.f[:5])
    print("Fine circle:", C_fine.f[:5])
    # mode tables
    Fr = {k: Plate(k, rc=2.5e-3, hub='free', nmodes=24) for k in ['square', 'circle']}
    with open(f'{OUT}/modes.csv', 'w', newline='') as fh:
        wr = csv.writer(fh); wr.writerow(['plate', 'kind', 'n', 'f_Hz', 'excited_by_symmetric_hub_drive'])
        for nm, P in [('square', S), ('circle', C)]:
            gam = np.abs(P.V.T @ (P.M @ P.rigid(1.0)))
            for i, fm in enumerate(P.f): wr.writerow([nm, 'hub-fixed (clamped r=5mm)', i + 1, round(fm, 2), bool(gam[i] > 1e-4 * gam.max())])
            for i, fm in enumerate(Fr[nm].f): wr.writerow([nm, 'free plate, no mount (reference)', i + 1, round(fm, 2), ''])
    # sensitivity to the central constraint
    print('SENSITIVITY: frequencies (Hz) of modes excited by a symmetric hub drive, < 520 Hz')
    sens = []
    for hub in ['clamped', 'pinned']:
        for rc in [2.5e-3, 5e-3, 8e-3, 12e-3]:
            line = {}
            for nm in ['square', 'circle']:
                P = Plate(nm, rc=rc, hub=hub, nmodes=30); gam = np.abs(P.V.T @ (P.M @ P.rigid(1.0)))
                line[nm] = [round(float(f), 1) for f, g in zip(P.f, gam) if f < 520 and g > 1e-4 * gam.max()]
                line[nm + '_all'] = [round(float(f), 1) for f in P.f[:5]]
            sens.append((hub, rc * 1e3, line)); print(f'{hub:8s} r={rc*1e3:4.1f} mm  square {line["square"]}  circle {line["circle"]}   | lowest 5 (all): sq {line["square_all"]} ci {line["circle_all"]}')
    for th, lab in [(0.95e-3, 't=0.95mm'), (1.05e-3, 't=1.05mm')]:
        print(lab, 'square', [round(float(f), 1) for f in Plate('square', thick=th, nmodes=8).f[:3]], 'circle', [round(float(f), 1) for f in Plate('circle', thick=th, nmodes=8).f[:3]])
    print('DAMPING: gain retained 1.5 Hz off the 88.75 Hz square peak (worst case for a 3 Hz step) and 93.5 Hz circle peak')
    for eta in [0.003, 0.01, 0.03]:
        r = [gains(S, f, eta=eta)[2] for f in (88.75, 88.75 + 1.5)]; q = [gains(C, f, eta=eta)[2] for f in (93.6, 93.6 + 1.5)]
        print(f'eta={eta}: square {r[1]/r[0]:.3f}  circle {q[1]/q[0]:.3f}  (peak gain sq {r[0]:.0f}, ci {q[0]:.0f})')
