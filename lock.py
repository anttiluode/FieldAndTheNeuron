"""The lock and the field: a minimal model to test deductions, not a biophysical model.

A strip of cortex (position x in [0, 1)) with N thick-tufted layer 5 pyramidal neurons, each with two compartments:

    soma  v   leaky integrate-and-fire; feedforward input (what the senses say)
    tuft  u   leaky; feedback input (context from above); a back-propagating spike lifts it

The lock (BAC firing): when the tuft crosses the calcium threshold, a plateau starts (25 ms) and drives the soma
hard: a burst. A plateau needs the tuft high, which in practice needs feedback input + a back-propagated spike, i.e.
both keys.

Martinotti cells (SST): pyramidal spikes recruit them through FACILITATING synapses (each neuron's facilitation f
grows with its own spikes and decays over ~1 s). Their axons inhibit tufts locally (Gaussian kernel): subtractive
inhibition on u, and shunting that also shrinks the field's grip on that tuft. VIP cells release that inhibition
where 'attention' points.

The field: the tufts' calcium/dendritic currents of all neurons, projected on K spatial modes (cosines on the strip;
K=1 is one region-wide number), smoothed in time (tau 100 ms). Felt back by each neuron as a TILT along its axis:
the tuft moves one way and the soma the other way (a uniform field polarises the two ends of a long cell in
opposite directions). No synapse carries it, so no synapse can refuse it; shunting only weakens it.

No pyramidal-to-pyramidal synapses at all: any memory or loop here can only come from the field.
"""
import numpy as np

DT = 1.0                       # ms


class Params:
    N = 200
    n_groups = 4               # thoughts A, B, C, D: groups of neurons
    clustered = True           # True: each group sits together on the strip; False: groups scattered over it
    K = 8                      # field modes (1 = a single region-wide value)
    dc = False                 # include mode 0, the region-wide mean (False: only spatial patterns)
    kappa = 0.0                # field gain (0 = no field)
    sign = +1                  # +1: the field favours the activity that made it; -1: it opposes it
    gamma_t, gamma_s = 1.0, 0.3   # tilt felt by tuft (+) and soma (-) per unit field
    tau_E = 100.0
    g_mc = 0.0                 # Martinotti strength
    tau_f = 1000.0             # facilitation decay (ms): how long Martinotti 'remembers' that a neuron was busy
    df = 0.10                  # facilitation step per burst
    mc_width = 0.06            # Martinotti axon reach on the strip
    theta_mc = 0.15            # Martinotti cells need sustained bursting: they respond to local facilitation above this
    beta_shunt = 2.0           # shunting: field grip on a tuft divided by (1 + beta * inhibition)
    tau_s, tau_t = 20.0, 30.0
    I_ff, I_fb = 0.65, 0.50    # background drive to soma and tuft
    sigma = 0.30               # soma noise (per sqrt(ms) scaled): ~10 Hz spontaneous firing, ~1 burst/s
    sigma_t = 0.10
    g_tuft_soma = 0.15         # passive tuft -> soma coupling
    bap = 0.35                 # back-propagated spike lifts the tuft
    theta_ca = 1.0
    plateau_ms = 25
    ca_refractory = 150        # ms after a plateau starts before the next can (calcium channels recover)
    ahp = 0.6                  # the tuft drops this much when a plateau ends
    plateau_drive = 1.6        # plateau current into the soma
    refractory = 2
    seed = 0

    def __init__(self, **kw):
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, v)


class Cortex:
    def __init__(self, p):
        self.p = p
        rng = self.rng = np.random.default_rng(p.seed)
        N, G = p.N, p.n_groups
        self.group = np.repeat(np.arange(G), N // G)
        if p.clustered:
            self.x = (self.group + 0.2 + 0.6 * rng.random(N)) / G          # group g lives in [g/G, (g+1)/G)
        else:
            self.x = rng.random(N)                                        # same groups, anywhere on the strip
        k = np.arange(p.K)
        self.phi = np.cos(np.pi * k[None, :] * self.x[:, None])           # (N, K) mode shapes
        self.phi[:, 0] = 1.0 if p.dc else 0.0
        d = self.x[:, None] - self.x[None, :]
        self.Kmc = np.exp(-0.5 * (d / p.mc_width) ** 2)
        self.Kmc /= self.Kmc.sum(1, keepdims=True)
        self.v = rng.random(N) * 0.5
        self.u = np.zeros(N)
        self.f = np.zeros(N)
        self.E = np.zeros(p.K)
        self.plateau = np.zeros(N, int)
        self.ca_refr = np.zeros(N, int)
        self.refr = np.zeros(N, int)
        self.mc = np.zeros(N)

    def field_at_neurons(self):
        return self.phi @ self.E

    def step(self, ff=0.0, fb=0.0, vip=0.0, mc_extra=0.0, E_ext=0.0):
        """One ms. ff, fb: extra input per neuron (array or scalar); vip in [0,1] per neuron; mc_extra: forced
        Martinotti inhibition; E_ext: an applied field (same for all, felt as a tilt like the endogenous one)."""
        p, N = self.p, self.p.N
        rng = self.rng
        inh = (p.g_mc * self.mc + mc_extra) * (1.0 - vip)
        e = p.sign * self.field_at_neurons() + E_ext
        tilt_t = p.gamma_t * e / (1.0 + p.beta_shunt * inh)
        tilt_s = -p.gamma_s * e
        in_pl = self.plateau > 0
        # tuft
        du = (-self.u + p.I_fb + fb + tilt_t - inh) / p.tau_t
        self.u += DT * du + p.sigma_t * np.sqrt(DT / p.tau_t) * rng.standard_normal(N)
        # soma
        I = p.I_ff + ff + p.g_tuft_soma * np.maximum(self.u, 0) + tilt_s + p.plateau_drive * in_pl
        self.v += DT * (-self.v + I) / p.tau_s + p.sigma * np.sqrt(DT / p.tau_s) * rng.standard_normal(N)
        self.v[self.refr > 0] = 0.0
        spk = self.v > 1.0
        self.v[spk] = 0.0
        self.refr[spk] = p.refractory
        self.refr[self.refr > 0] -= 1
        # back-propagation and the lock
        self.u[spk] += p.bap
        start = (self.u > p.theta_ca) & ~in_pl & (self.ca_refr == 0)
        self.plateau[start] = p.plateau_ms
        self.ca_refr[start] = p.ca_refractory
        ending = self.plateau == 1
        self.u[ending] -= p.ahp
        self.plateau[self.plateau > 0] -= 1
        self.ca_refr[self.ca_refr > 0] -= 1
        # Martinotti: the pyramidal->Martinotti synapse facilitates with high-frequency trains, i.e. bursts
        self.f += start * p.df * (1.0 - self.f)
        self.f -= DT * self.f / p.tau_f
        self.mc = np.maximum(self.Kmc @ self.f - p.theta_mc, 0.0)
        # the field: dendritic (calcium) currents of all tufts, on K modes, slow
        src = self.phi.T @ in_pl.astype(float) / N
        self.E += DT * (-self.E + p.kappa * src) / p.tau_E
        return spk, start, e

    def run(self, T, inputs=None, record_every=10):
        """T ms. inputs(t, cortex) -> dict of step() kwargs. Returns per-group rates over time and totals."""
        p, G = self.p, self.p.n_groups
        nb = T // record_every
        spikes = np.zeros((nb, G))
        bursts = np.zeros((nb, G))
        tilt = np.zeros((nb, G))
        cnt = np.bincount(self.group, minlength=G)
        tot_spk = np.zeros(self.p.N)
        tot_bur = np.zeros(self.p.N)
        for t in range(T):
            kw = inputs(t, self) if inputs else {}
            spk, start, e = self.step(**kw)
            b = t // record_every
            spikes[b] += np.bincount(self.group, spk, G) / cnt
            bursts[b] += np.bincount(self.group, start, G) / cnt
            tilt[b] += np.bincount(self.group, e, G) / cnt / record_every
            tot_spk += spk
            tot_bur += start
        hz = 1000.0 / record_every
        return {"spikes": spikes * hz, "bursts": bursts * hz, "tilt": tilt, "tot_spk": tot_spk, "tot_bur": tot_bur,
                "dt_rec": record_every}


def cue(group, t0=200, t1=500, ff=0.6, fb=0.5):
    """Both keys for one group for a while, then nothing."""
    def f(t, cx):
        if t0 <= t < t1:
            m = (cx.group == group).astype(float)
            return {"ff": ff * m, "fb": fb * m}
        return {}
    return f
