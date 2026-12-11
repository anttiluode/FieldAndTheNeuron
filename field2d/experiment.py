"""E6: can a symmetric endogenous field + slow brake produce rotating waves?

Run: python field2d/experiment.py (numpy, scipy, matplotlib; CPU).
Fixed seven conditions, three seeds. No directional couplings or prescribed path.
Spiral candidates are phase singularities of bandpassed local plateau activity,
tracked over time; a candidate is not proof of a propagating spiral.
"""
import argparse, json, time
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, sosfiltfilt, hilbert
from sheet import Params, Sheet

CASES = {
    'off': dict(gain=0),
    'reverse': dict(sign=-1),
    'weak_brake': dict(brake=.5),
    'field_brake': {},
    'strong_brake': dict(brake=4),
    'wide_field': dict(field_width=4),
    'global_mode': dict(dc=True),
}


def winding(phase):
    """Integer winding around each elementary plaquette on a periodic grid."""
    wrap=lambda x: (x+np.pi)%(2*np.pi)-np.pi
    a=phase; b=np.roll(a,-1,axis=-1); c=np.roll(b,-1,axis=-2); d=np.roll(a,-1,axis=-2)
    return np.rint((wrap(b-a)+wrap(c-b)+wrap(d-c)+wrap(a-d))/(2*np.pi)).astype(np.int8)


def defects(a, dt):
    # Smooth across nearby sites (not time), filter at a fixed 0.3–3 Hz,
    # remove filter edges and the original cue. Sufficient band amplitude at
    # all four corners suppresses spurious defects in quiescence.
    a=gaussian_filter(a, sigma=(0,1.0,1.0), mode='wrap')
    sos=butter(2,[.3,3.],btype='bandpass',fs=1/dt,output='sos')
    z=hilbert(sosfiltfilt(sos,a,axis=0),axis=0)
    z=z[round(2/dt):-round(2/dt):5]; amp=np.abs(z); phase=np.angle(z)
    w=winding(phase)
    corner=np.minimum(amp,np.roll(amp,-1,axis=-1))
    corner=np.minimum(corner,np.roll(corner,-1,axis=-2))
    w=np.where(corner>=.015,w,0)
    return w, phase, amp


def track(w,phase,amp,dt):
    # Greedy nearest-neighbor tracking, same charge, max 2 lattice sites/frame.
    # Require >=2 s persistence; additionally record local phase advance on
    # an annulus around the core, where rotating oscillations should agree.
    n=w.shape[1]; active=[]; done=[]
    for t, frame in enumerate(w):
        pts=[(int(y),int(x),int(frame[y,x])) for y,x in zip(*np.nonzero(frame))]
        edges=[]
        for i,tr in enumerate(active):
            yy,xx,sg=tr[-1][1:]
            for j,(y,x,s) in enumerate(pts):
                d2=min(abs(y-yy),n-abs(y-yy))**2+min(abs(x-xx),n-abs(x-xx))**2
                if s==sg and d2<=4: edges.append((d2,i,j))
        used_i=set();used_j=set(); nxt=[]
        for _,i,j in sorted(edges):
            if i in used_i or j in used_j: continue
            used_i.add(i);used_j.add(j); nxt.append(active[i]+[(t,*pts[j])])
        done.extend(tr for i,tr in enumerate(active) if i not in used_i)
        nxt.extend([(t,*pt)] for j,pt in enumerate(pts) if j not in used_j)
        active=nxt
    done.extend(active)
    long=[]
    yy,xx=np.indices((n,n))
    for tr in done:
        duration=len(tr)*dt
        if duration<2: continue
        increments=[]; good=[]
        for t,y,x,_ in tr[:-1]:
            d=((yy-y+n/2)%n-n/2)**2+((xx-x+n/2)%n-n/2)**2
            mask=(d>=9)&(d<=25)&(amp[t]>.015)&(amp[t+1]>.015)
            if mask.sum()<8: continue
            dphi=np.angle(np.exp(1j*(phase[t+1]-phase[t])))[mask]
            increments.append(float(np.mean(dphi)));good.append(float(np.mean(dphi>0)))
        cycles=float(np.sum(increments)/(2*np.pi))
        # Positive temporal phase advance expected from analytic signal; report
        # coherent advancing annulus, not a physical angular velocity.
        long.append(dict(duration_s=duration,charge=tr[0][-1],cycles=cycles,
                         positive_phase_fraction=float(np.mean(good)) if good else 0.,
                         start_frame=tr[0][0],end_frame=tr[-1][0],start_yx=list(tr[0][1:3])))
    return dict(total_tracks=len(done),long_tracks=len(long),longest_s=max([len(tr)*dt for tr in done],default=0),
                advancing_tracks=sum(q['cycles']>=1 and q['positive_phase_fraction']>=.65 for q in long),tracks=long)


def measure(r):
    a=r['activity']; dt=r['dt']; w,ph,amp=defects(a,dt)
    result=track(w,ph,amp,5*dt)
    post=a[round(2/dt):]; burst=r['bursts'][round(2/dt):]
    result.update(mean_bursts_hz=float(burst.mean()),spatial_sd=float(post.mean(0).std()),
                  mean_band_amplitude=float(amp.mean()),mean_defects=float(np.count_nonzero(w,axis=(1,2)).mean()),
                  global_sd=float(post.mean((1,2)).std()))
    # Shuffle phase trajectories independently by circular time shift of every
    # site; preserves local phase/amplitude histories but destroys coordination.
    rng=np.random.default_rng(413); T,n,m=ph.shape
    ix=(np.arange(T)[:,None,None]+rng.integers(T,size=(n,m)))%T
    sp=np.take_along_axis(ph,ix,axis=0); sa=np.take_along_axis(amp,ix,axis=0)
    sw=winding(sp); c=np.minimum(sa,np.roll(sa,-1,axis=-1)); c=np.minimum(c,np.roll(c,-1,axis=-2))
    sw=np.where(c>=.015,sw,0)
    sh=track(sw,sp,sa,5*dt)
    result['shuffled_long_tracks']=sh['long_tracks'];result['shuffled_advancing_tracks']=sh['advancing_tracks']
    return result


def plot(samples,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=list(samples); fig, axes=plt.subplots(len(labels),6,figsize=(11,2*len(labels)),layout='constrained')
    axes=np.atleast_2d(axes)
    for row,name in enumerate(labels):
        r=samples[name]; a=r['activity']; dt=r['dt']; smooth=gaussian_filter(a,(2,1,1),mode='wrap')
        times=np.linspace(3,min(len(a)*dt-1,12),6)
        for col,t in enumerate(times):
            ax=axes[row,col]; ax.imshow(smooth[int(t/dt)],cmap='magma',vmin=0,vmax=.16,origin='lower');ax.set_xticks([]);ax.set_yticks([])
            if col==0: ax.set_ylabel(name)
            ax.set_title(f'{t:.1f} s',fontsize=8)
    fig.suptitle('E6 • plateau occupancy, seed 0 • common scale 0–16%');fig.savefig(path,dpi=130);plt.close(fig)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seconds',type=int,default=16);ap.add_argument('--seeds',type=int,default=3);ap.add_argument('--out',type=Path,default=Path(__file__).parent/'results');ap.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES));a=ap.parse_args()
    if a.seconds<8: ap.error('minimum 8 s for phase analysis')
    a.out.mkdir(parents=True,exist_ok=True); samples={};results={};t0=time.time()
    for name in a.cases:
        results[name]=[]
        for seed in range(a.seeds):
            p=replace(Params(),seed=seed,**CASES[name]);r=Sheet(p).run(a.seconds);m=measure(r);m['params']=asdict(p);results[name].append(m)
            if seed==0: samples[name]=r
            print(f'{name:14s} seed={seed} bursts={m["mean_bursts_hz"]:.2f} amp={m["mean_band_amplitude"]:.3f} long={m["long_tracks"]} advancing={m["advancing_tracks"]} shuffled={m["shuffled_advancing_tracks"]} longest={m["longest_s"]:.1f} s elapsed={time.time()-t0:.1f}s',flush=True)
        (a.out/'e6.json').write_text(json.dumps({'seconds':a.seconds,'seeds':a.seeds,'conditions':results},indent=2)+'\n')
    plot(samples,a.out/'e6_snapshots.png')

if __name__=='__main__': main()
