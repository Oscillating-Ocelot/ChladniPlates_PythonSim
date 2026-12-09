"""Forced response of the two equal-area plates with the FORCE-DRIVEN hub (rigid hub of mass m_hub on the plate centre, point force = wave driver)."""
import numpy as np, csv, os, sys; sys.path.insert(0,'.')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from chladni import *
from run_all import draw
OUT='results_force'; os.makedirs(OUT,exist_ok=True); FS=np.arange(50,3000.01,0.25); ETA=0.02
def build(mh,rc=5e-3):
    S=Plate('square',rc=rc,hub='clamped',h=4e-3,nmodes=0); C=Plate('circle',rc=rc,hub='clamped',h=4e-3,nmodes=0)
    for P in (S,C): P.modes_force(k=80,m_hub=mh)
    return S,C
print('A1 (centrally-drivable) resonances 50-520 Hz, 1 mm Al, equal area 32,400 mm2, clamped hub r=5 mm')
for mh in [0.005,0.010,0.020,0.040]:
    S,C=build(mh); fs_,_=S.driven(); fc_,_=C.driven()
    print(f'  m_hub={mh*1e3:4.0f} g | square {np.round(fs_[(fs_>40)&(fs_<520)],1)} | circle {np.round(fc_[(fc_>40)&(fc_<520)],1)}')
S,C=build(0.020)
print('free-plate (no mount) eigenfrequencies for reference: see modes.csv')
rows={}
for nm,P in [('sq',S),('ci',C)]:
    r=[];h=[]
    for f in FS:
        w,H=P.response_force(f,eta=ETA); r.append(P.rms(w)/abs(H)); h.append(abs(H))
    rows[nm]=(np.array(r),np.array(h))
with open(f'{OUT}/sweep_force_driven_50-3000Hz.csv','w',newline='') as fh:
    wr=csv.writer(fh); wr.writerow(['f_Hz','sq_rms_over_hubamp','sq_hub_receptance_m_per_N','ci_rms_over_hubamp','ci_hub_receptance_m_per_N'])
    for i,f in enumerate(FS): wr.writerow([f,rows['sq'][0][i],rows['sq'][1][i],rows['ci'][0][i],rows['ci'][1][i]])
fig,ax=plt.subplots(1,2,figsize=(11,4))
for a,k,t in [(ax[0],1,'hub receptance |q/F| (what the driver feels; peaks = resonances)'),(ax[1],0,'rms plate displacement / hub displacement')]:
    a.semilogy(FS,rows['sq'][k],label='square'); a.semilogy(FS,rows['ci'][k],label='circle'); a.set_title(t,fontsize=8); a.set_xlabel('driving frequency (Hz)'); a.legend()
fig.tight_layout(); fig.savefig(f'{OUT}/sweep_force_driven.png',dpi=110); plt.close(fig)
fsq,_=S.driven()
fci,_=C.driven()

fsq=fsq[(fsq>=50)&(fsq<=3000)]
fci=fci[(fci>=50)&(fci<=3000)]

freqs=sorted(set(
    [round(float(x),1) for x in list(fsq[:2])+list(fci[:2])]
    + [300.0,450.0,1100.0,1800.0,2400.0,2900.0]
))
fig,axs=plt.subplots(len(freqs),2,figsize=(6,3*len(freqs)),facecolor='#444')
for i,f in enumerate(freqs):
    for P,ax,nm in [(S,axs[i,0],'Square'),(C,axs[i,1],'Circle')]:
        w_,H_=P.response_force(f,eta=ETA); draw(ax,P,w_/abs(H_),f'{nm} {f:g} Hz'); ax.title.set_color('w')
fig.suptitle('Force-driven hub (m=20 g, loss factor 0.02): same frequency, both plates\nwhite = near-nodal (powder proxy), red = nodal line',color='w',fontsize=8); fig.tight_layout(rect=[0,0,1,0.97]); fig.savefig(f'{OUT}/patterns_force_driven.png',dpi=110,facecolor='#444')
print('pattern frequencies shown:',freqs)
# peak-width / sweep-step check with the force-driven model
for eta in [0.005,0.02,0.05]:
    for nm,P,f0 in [('square',S,fsq[0]),('circle',C,fci[0])]:
        pk=abs(P.response_force(f0,eta=eta)[1]); off=abs(P.response_force(f0+1.5,eta=eta)[1]); print(f'  eta={eta}: {nm} first A1 resonance {f0:.1f} Hz, hub receptance 1.5 Hz off-peak keeps {off/pk:.2f} of peak')
