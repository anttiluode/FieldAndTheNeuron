"""Two-dimensional extension of lock.py; no directed or rotating connections.

This is a toy cortical sheet, not a physiological field solver. Periodic square
boundary, isotropic Gaussian field modes, and local Martinotti recruitment.
The cellular update is the original two-compartment lock's update.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Params:
    side: int = 24
    per_site: int = 4
    gain: float = 12.
    brake: float = 2.
    sign: int = 1
    field_width: float = 2.0  # lattice sites (Gaussian standard deviation)
    mc_width: float = 1.5
    dc: bool = False
    tau_field: float = 100.  # ms
    tau_brake: float = 1000.
    seed: int = 0

class Sheet:
    def __init__(self, p):
        self.p = p
        self.rng = np.random.default_rng(p.seed)
        n = p.side
        self.shape = (n, n, p.per_site)
        self.v = self.rng.random(self.shape) * .5
        self.u = np.zeros(self.shape)
        self.f = np.zeros(self.shape)
        self.plateau = np.zeros(self.shape, np.int16)
        self.ca_refr = np.zeros_like(self.plateau)
        self.refr = np.zeros_like(self.plateau)
        self.field = np.zeros((n, n))
        self.mc = np.zeros((n, n))
        # Real, even transfer functions: symmetric kernel, no preferred direction.
        ky = 2*np.pi*np.fft.fftfreq(n)[:, None]
        kx = 2*np.pi*np.fft.rfftfreq(n)[None, :]
        self.field_filter = np.exp(-.5*p.field_width**2*(kx*kx+ky*ky))
        self.field_filter[0, 0] = float(p.dc)
        self.mc_filter = np.exp(-.5*p.mc_width**2*(kx*kx+ky*ky))
        y,x = np.indices((n,n)); self.cue = (x-n//2)**2+(y-n//2)**2 <= 3**2

    def smooth(self, a, kernel):
        return np.fft.irfft2(np.fft.rfft2(a)*kernel, s=(self.p.side, self.p.side), axes=(0,1))

    def step(self, tick):
        p = self.p
        inp = self.cue[..., None] if 200 <= tick < 500 else 0.
        inh = (p.brake*self.mc)[...,None]
        e = (p.sign*self.field)[...,None]
        tilt_t = e/(1+2*inh)
        tilt_s = -.3*e
        in_pl = self.plateau > 0
        self.u += (-self.u+.50+.50*inp+tilt_t-inh)/30 + .10/np.sqrt(30)*self.rng.standard_normal(self.shape)
        I = .65+.60*inp+.15*np.maximum(self.u,0)+tilt_s+1.6*in_pl
        self.v += (-self.v+I)/20+.30/np.sqrt(20)*self.rng.standard_normal(self.shape)
        self.v[self.refr>0] = 0
        spk = self.v>1
        self.v[spk] = 0; self.refr[spk] = 2
        self.refr[self.refr>0] -= 1
        self.u[spk] += .35
        start = (self.u>1)&~in_pl&(self.ca_refr==0)
        self.plateau[start]=25; self.ca_refr[start]=150
        self.u[self.plateau==1] -= .6
        self.plateau[self.plateau>0] -= 1
        self.ca_refr[self.ca_refr>0] -= 1
        self.f += start*.10*(1-self.f); self.f -= self.f/p.tau_brake
        self.mc = np.maximum(self.smooth(self.f.mean(-1),self.mc_filter)-.15,0)
        src = self.smooth(in_pl.mean(-1),self.field_filter)
        self.field += (-self.field+p.gain*src)/p.tau_field
        return start.mean(-1), in_pl.mean(-1)

    def run(self, seconds=16, sample_ms=20):
        steps = int(seconds*1000); n = steps//sample_ms
        assert steps % sample_ms == 0
        activity = np.zeros((n,self.p.side,self.p.side),np.float32)
        starts = np.zeros_like(activity); fields = np.zeros_like(activity)
        for t in range(steps):
            b,a = self.step(t); k=t//sample_ms
            activity[k] += a/sample_ms; starts[k] += b*1000/sample_ms
            if t%sample_ms==sample_ms-1: fields[k]=self.field
        return dict(activity=activity, bursts=starts, field=fields, dt=sample_ms/1000)
