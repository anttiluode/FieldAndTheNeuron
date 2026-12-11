"""The deduction experiments. Each one tests a deduction from the casebook (README.md).

    python experiments.py            # all (about 10 minutes on a laptop CPU), writes results/*.json and figs/*.png
    python experiments.py e2 e5      # some

E1  memory: can the field alone hold a cued thought (no synapses between pyramidal cells)?
E2  the phase map: field gain x Martinotti strength -> silent / stuck / circling / runaway
E3  what the field can carry: number of field modes, groups clustered or scattered on the strip
E4  breaking a loop: which intervention ends being stuck or circling (E4b: a lasting change of the balance)
E5  can Martinotti say no to the field? and the applied-field signature (bursts vs spikes)
"""
import json
import os
import sys

import numpy as np

from lock import Params, Cortex, cue

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figs")
SEEDS = (0, 1, 2)
WIN = 250                       # ms per dominance window


def dominance(r, win=WIN, on=2.0, off=1.0):
    """Per window: index of the dominant group (bursts/s > on), -1 silent (all < off), -2 mixed."""
    bu, n = r["bursts"], win // r["dt_rec"]
    out = []
    for i in range(0, len(bu) - n + 1, n):
        m = bu[i:i + n].mean(0)
        hi = (m > 3.0).sum()
        if hi >= 3:
            out.append(-3)                                  # many groups at once: runaway
        elif m.max() > on:
            out.append(int(m.argmax()))
        elif m.max() < off:
            out.append(-1)
        else:
            out.append(-2)
    return np.array(out)


def classify(dom):
    """silent / stuck / circling / runaway, from the dominance sequence after the cue."""
    act = dom[dom >= 0]
    if (dom == -3).mean() > 0.3:
        return "runaway"
    if len(act) < 0.2 * len(dom):
        return "silent"
    groups, counts = np.unique(act, return_counts=True)
    switches = int((np.diff(act) != 0).sum())
    if counts.max() > 0.8 * len(act) or switches < 3:
        return "stuck"
    return "circling"


def transitions(dom, G=4):
    act = dom[dom >= 0]
    T = np.zeros((G, G))
    for a, b in zip(act[:-1], act[1:]):
        if a != b:
            T[a, b] += 1
    return T


def letters(dom):
    return "".join("ABCD"[d] if d >= 0 else {-1: ".", -2: "~", -3: "#"}[d] for d in dom)


def save(name, obj):
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, name + ".json"), "w") as f:
        json.dump(obj, f, indent=1)


def plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as p
    os.makedirs(FIG, exist_ok=True)
    return p


# ---------------------------------------------------------------------------------------------------- E1
def e1():
    """Deduction 1: a field that grows from the cells' own dendritic currents and acts back on them is a loop, so it
    can hold activity with no synapses between the cells. Deduction 1b: if its strongest part is the region-wide mean,
    it holds a LEVEL (everything up), not a CONTENT (the cued group)."""
    out = {}
    for name, kw in {"no field": dict(kappa=0), "field, spatial modes only": dict(kappa=12),
                     "field incl. region-wide mean": dict(kappa=12, dc=True),
                     "field with the opposite sign": dict(kappa=12, sign=-1)}.items():
        rows = []
        for s in SEEDS:
            r = Cortex(Params(seed=s, **kw)).run(4000, cue(0))
            b = r["bursts"]
            rows.append({"base": b[:20].mean(0).tolist(), "after_1.5_4s": b[150:400].mean(0).tolist()})
        a = np.mean([x["after_1.5_4s"] for x in rows], 0)
        out[name] = {"after_1.5_4s_bursts_per_group": a.round(2).tolist(),
                     "cued_minus_others": round(float(a[0] - a[1:].mean()), 2),
                     "others_mean": round(float(a[1:].mean()), 2), "seeds": rows}
        print(f"E1 {name:30s} bursts/s after (A B C D): {a.round(2)}  A-others {a[0]-a[1:].mean():+.2f}")
    save("e1_memory", out)
    return out


# ---------------------------------------------------------------------------------------------------- E2
KAPPAS = (0, 4, 8, 12, 16, 24)
GMCS = (0, 0.5, 1, 2, 4, 8)


def e2(T=30000):
    """Deduction 2: the field favours whatever is already active (it is made by it), so alone it makes thoughts
    stick; Martinotti braking grows with how long a group has been bursting, so it unseats the incumbent; the
    balance of the two decides between stuck, circling, and silent. Too much field and everything ignites."""
    grid = {}
    for k in KAPPAS:
        for g in GMCS:
            cells = []
            for s in SEEDS:
                r = Cortex(Params(kappa=k, g_mc=g, seed=s)).run(T, cue(0))
                dom = dominance(r)[4:]                       # after the cue
                cells.append({"phase": classify(dom), "seq": letters(dom), "T": transitions(dom).tolist()})
            phases = [c["phase"] for c in cells]
            grid[f"{k}_{g}"] = {"kappa": k, "g_mc": g, "phases": phases,
                                "phase": max(set(phases), key=phases.count), "runs": cells}
            print(f"E2 kappa {k:2} g_mc {g:<3} {phases}  {cells[0]['seq'][:60]}")
    # neighbour transitions in circling runs: is the order of thoughts set by the field's geometry?
    T = np.zeros((4, 4))
    for c in grid.values():
        for run in c["runs"]:
            if run["phase"] == "circling":
                T += np.array(run["T"])
    nb = sum(T[i, j] for i in range(4) for j in range(4) if abs(i - j) == 1)
    summary = {"transitions_in_circling_runs": T.tolist(), "neighbour_fraction": round(float(nb / max(T.sum(), 1)), 3),
               "chance_neighbour_fraction": 0.5}
    print(f"E2 circling: {int(T.sum())} switches, {summary['neighbour_fraction']:.0%} to a strip neighbour (chance 50%)")
    save("e2_phase_map", {"grid": grid, "summary": summary})
    p = plt()
    names = ["silent", "stuck", "circling", "runaway"]
    M = np.array([[names.index(grid[f"{k}_{g}"]["phase"]) for g in GMCS] for k in KAPPAS])
    fig, ax = p.subplots(figsize=(6.4, 4.6))
    cmap = p.matplotlib.colors.ListedColormap(["#d9d9d9", "#c0504d", "#4f81bd", "#f2a541"])
    ax.imshow(M, cmap=cmap, vmin=-0.5, vmax=3.5, origin="lower", aspect="auto")
    ax.set_xticks(range(len(GMCS)), [str(g) for g in GMCS])
    ax.set_yticks(range(len(KAPPAS)), [str(k) for k in KAPPAS])
    ax.set_xlabel("Martinotti strength (activity-driven veto)")
    ax.set_ylabel("field gain")
    for i, k in enumerate(KAPPAS):
        for j, g in enumerate(GMCS):
            ax.text(j, i, grid[f"{k}_{g}"]["phase"], ha="center", va="center", fontsize=7)
    ax.set_title("What a field + a veto do to one cued thought (majority of 3 seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "e2_phase_map.png"), dpi=130)
    return grid, summary


# ---------------------------------------------------------------------------------------------------- E3
def e3():
    """Deduction 3: the field can only carry what its modes can tell apart. A few smooth modes hold WHERE activity
    is; so it carries content only if a thought is a place (a cluster). Scattered thoughts it cannot hold apart."""
    out = {}
    for clustered in (True, False):
        for K in (2, 3, 4, 8, 16):
            vals = []
            for s in SEEDS:
                r = Cortex(Params(kappa=12, K=K, clustered=clustered, seed=s)).run(4000, cue(0))
                a = r["bursts"][150:400].mean(0)
                vals.append(a)
            a = np.mean(vals, 0)
            spec = float(a[0] - a[1:].mean())
            out[f"{'clustered' if clustered else 'scattered'}_K{K}"] = {
                "bursts_after": a.round(2).tolist(), "cued_minus_others": round(spec, 2)}
            print(f"E3 {'clustered' if clustered else 'scattered'} K={K:2}: after {a.round(2)}  A-others {spec:+.2f}")
    save("e3_what_it_carries", out)
    return out


# ---------------------------------------------------------------------------------------------------- E4
def e4(T=16000, t_int=8000, dur=2000):
    """Deduction 4: a loop made by a field and a veto can be broken (a) by a stronger new input (both keys),
    (b) by releasing the veto somewhere else (VIP: attention), (c) by lowering the field (the level), but (d) not by
    one key alone, which the lock ignores. Tested in a stuck regime and a circling regime."""
    regimes = {"stuck": dict(kappa=12, g_mc=0.5), "circling": dict(kappa=12, g_mc=2)}
    target = 2                                                        # group C
    out = {}

    def make(kind):
        def f(t, cx):
            kw = cue(0)(t, cx)
            if t_int <= t < t_int + dur:
                m = (cx.group == target).astype(float)
                if kind == "both keys to C":
                    kw = {"ff": 0.6 * m, "fb": 0.5 * m} if t < t_int + 300 else {}
                elif kind == "one key to C (feedforward only)":
                    kw = {"ff": 0.6 * m} if t < t_int + 300 else {}
                elif kind == "attention to C (VIP releases the veto there)":
                    kw = {"vip": m}
                elif kind == "lower the field (gain x0.3)":
                    kw = {"__kappa": 0.3}
            return kw
        return f

    kinds = ["nothing", "both keys to C", "one key to C (feedforward only)",
             "attention to C (VIP releases the veto there)", "lower the field (gain x0.3)"]
    for rname, rkw in regimes.items():
        out[rname] = {}
        for kind in kinds:
            res = []
            for s in SEEDS:
                cx = Cortex(Params(seed=s, **rkw))
                k0 = cx.p.kappa
                inp = make(kind)

                def wrapped(t, cx, inp=inp, k0=k0):
                    kw = inp(t, cx)
                    cx.p.kappa = k0 * kw.pop("__kappa", 1.0)
                    return kw
                r = cx.run(T, wrapped)
                dom = dominance(r)
                w0, w1, w2 = t_int // WIN, (t_int + dur) // WIN, T // WIN
                before, during, after = dom[w0 - 8:w0], dom[w0:w1], dom[w1:w2]
                res.append({"before": letters(before), "during": letters(during), "after": letters(after),
                            "C_share_during": round(float((during == target).mean()), 2),
                            "C_share_after": round(float((after == target).mean()), 2),
                            "phase_after": classify(after)})
            out[rname][kind] = res
            print(f"E4 {rname:8s} {kind:46s} C during {np.mean([x['C_share_during'] for x in res]):.2f} "
                  f"after {np.mean([x['C_share_after'] for x in res]):.2f}  after: {[x['phase_after'] for x in res]}")
    save("e4_breaking_loops", out)
    return out


def e4b(T=20000, t_change=8000):
    """Deduction 4b (after E4 showed that inputs only change WHAT it is stuck on): being stuck is a property of the
    balance, not of the content, so only a lasting change of the balance ends it."""
    changes = {"raise the veto to 2 (and keep it)": ("g_mc", 2.0), "lower the field to 4 (and keep it)": ("kappa", 4),
               "lower the field to 8 (and keep it)": ("kappa", 8)}
    out = {}
    for name, (attr, val) in changes.items():
        res = []
        for s in SEEDS:
            cx = Cortex(Params(kappa=12, g_mc=0.5, seed=s))

            def inp(t, cx, attr=attr, val=val):
                if t == t_change:
                    setattr(cx.p, attr, val)
                return cue(0)(t, cx)
            dom = dominance(cx.run(T, inp))
            w = t_change // WIN
            res.append({"before": classify(dom[4:w]), "after": classify(dom[w + 4:]), "seq": letters(dom[w - 4:w + 28])})
        out[name] = res
        print(f"E4b {name:36s} before {[r['before'] for r in res]} after {[r['after'] for r in res]}  {res[0]['seq']}")
    save("e4b_changing_the_balance", out)
    return out


# ---------------------------------------------------------------------------------------------------- E5
def e5():
    """Deduction 5a: Martinotti can veto the burst (the outcome) but not the field's tilt (the bias): under a strong
    forced veto the held group stops bursting, while the field it feels shrinks only by shunting and by losing its
    own source. Deduction 5b: an applied field along the cells tilts tuft and soma in opposite directions, so it
    changes BURSTS (the lock) and SPIKES (the soma) differently, even in opposite directions; under a veto the burst
    effect vanishes and the spike effect stays."""
    out = {}
    # 5a: hold A with the field (no Martinotti), then force a veto on A for 2 s
    rows = []
    for s in SEEDS:
        def inp(t, cx):
            kw = cue(0)(t, cx)
            if 3000 <= t < 5000:
                kw["mc_extra"] = 1.5 * (cx.group == 0)
            return kw
        cx = Cortex(Params(kappa=12, seed=s))
        r = cx.run(7000, inp)
        b, tl = r["bursts"], r["tilt"]
        rows.append({"A_bursts_held": float(b[200:300, 0].mean()), "A_bursts_vetoed": float(b[320:500, 0].mean()),
                     "A_bursts_after": float(b[600:700, 0].mean()),
                     "A_tilt_held": float(tl[200:300, 0].mean()), "A_tilt_vetoed": float(tl[320:500, 0].mean())})
    out["5a_veto_on_held_group"] = {k: round(float(np.mean([x[k] for x in rows])), 3) for k in rows[0]}
    print("E5a", out["5a_veto_on_held_group"])
    # 5b: applied uniform field on a cortex without its own field
    rows = {}
    for veto in (0.0, 1.5):
        for E in (-0.3, -0.15, 0.0, 0.15, 0.3):
            sp, bu = [], []
            for s in SEEDS:
                cx = Cortex(Params(kappa=0, seed=s))
                r = cx.run(6000, lambda t, cx, E=E, veto=veto: {"E_ext": E, "mc_extra": veto})
                sp.append(r["spikes"][50:].mean())
                bu.append(r["bursts"][50:].mean())
            rows[f"veto{veto}_E{E}"] = {"veto": veto, "E": E, "spikes_hz": round(float(np.mean(sp)), 2),
                                        "bursts_hz": round(float(np.mean(bu)), 3)}
            print(f"E5b veto {veto} E {E:+.2f}: spikes {np.mean(sp):5.2f} Hz  bursts {np.mean(bu):.3f} Hz")
    out["5b_applied_field"] = rows
    save("e5_martinotti_and_field", out)
    p = plt()
    fig, axs = p.subplots(1, 2, figsize=(9, 3.6))
    for ax, key, lab in ((axs[0], "spikes_hz", "spikes/s (soma)"), (axs[1], "bursts_hz", "bursts/s (the lock)")):
        for veto, col in ((0.0, "#4f81bd"), (1.5, "#c0504d")):
            Es = [v["E"] for v in rows.values() if v["veto"] == veto]
            ys = [v[key] for v in rows.values() if v["veto"] == veto]
            ax.plot(Es, ys, "o-", color=col, label="strong Martinotti veto" if veto else "no veto")
        ax.set_xlabel("applied field along the cells")
        ax.set_ylabel(lab)
        ax.legend(fontsize=8)
    fig.suptitle("An applied field moves the lock and the soma differently; a veto removes only the lock's part")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "e5_applied_field.png"), dpi=130)
    return out


def figure_examples():
    """Dominance timelines for one stuck, one circling and one runaway run."""
    p = plt()
    cases = [("stuck (field 12, veto 0.5)", dict(kappa=12, g_mc=0.5)),
             ("circling (field 12, veto 2)", dict(kappa=12, g_mc=2)),
             ("runaway (field 12, veto 0, with region-wide mean)", dict(kappa=12, dc=True))]
    fig, axs = p.subplots(len(cases), 1, figsize=(9, 5.2), sharex=True)
    for ax, (name, kw) in zip(axs, cases):
        r = Cortex(Params(seed=0, **kw)).run(20000, cue(0))
        t = np.arange(len(r["bursts"])) * r["dt_rec"] / 1000
        for g, col in enumerate(["#c0504d", "#4f81bd", "#9bbb59", "#8064a2"]):
            sm = np.convolve(r["bursts"][:, g], np.ones(20) / 20, mode="same")
            ax.plot(t, sm, color=col, lw=1, label="ABCD"[g])
        ax.set_title(name, fontsize=9)
        ax.set_ylabel("bursts/s")
    axs[0].legend(ncol=4, fontsize=8)
    axs[-1].set_xlabel("seconds (A cued at 0.2-0.5 s, then nothing)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "examples.png"), dpi=130)


if __name__ == "__main__":
    which = sys.argv[1:] or ["e1", "e2", "e3", "e4", "e4b", "e5", "fig"]
    for w in which:
        {"e1": e1, "e2": e2, "e3": e3, "e4": e4, "e4b": e4b, "e5": e5, "fig": figure_examples}[w]()
