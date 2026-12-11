# FieldAndTheNeuron

A casebook. The method is Sherlock's: write down what is known, deduce what must follow, then put every deduction to
a test and say plainly which ones survived.

## The case

> The frame (the future frame we feed back to LilBuddy, or the one I am stuck in) creates a loop. Thinking in circles
> ensues. Yes, I can steer thoughts, and so can LilBuddy. The similarities are there. LilBuddy's field we simulate
> with a coarse matrix; mine is a real one. — Antti

So the question is: **what does a slow field, made by the neurons and felt back by them, do to a thought, and what
decides whether it lets go, gets stuck, or goes round in circles?** And how does LilBuddy's coarse field compare with
a real one?

Labels used below: **known** (published), **deduced** (follows from the known, not tested), **held** / **failed** (put
to the test in the model here), **open**.

## E6 — The 2D cortical sheet (Sol)

[The field on a 2D sheet: code, 21 runs, results and images](field2d/README.md). Symmetric field coupling and delayed inhibition produce localized and alternating patches and global rhythms, but **no sustained spiral** in the tested conditions. E1–E5 below are unchanged.

## 1. What is known

**The lock.** The thick-tufted layer 5 pyramidal neuron is a tall tree: soma and basal dendrites deep in layer 5,
apical tuft spreading in layer 1. Input from below (the senses, via layer 4) reaches the basal dendrites; input from
above (other areas, higher-order thalamus) reaches the tuft. When both arrive together, the apical trunk fires a
calcium plateau and the neuron bursts (BAC firing; Larkum, Zhu & Sakmann 1999; Larkum 2013). Higher-order thalamus
controls whether tuft and soma are coupled at all, and general anaesthesia uncouples them (Suzuki & Larkum 2020).
The dendritic integration theory of consciousness is built on this (Aru, Suzuki & Larkum 2020). **known**

**The veto.** Martinotti cells (SST) send their axons up into layer 1 and inhibit the tufts. They block the calcium
plateau (Murayama et al. 2009). Their input synapses from pyramidal cells *facilitate*: they are recruited by
sustained high-frequency firing, so the busier a neuron has been, the stronger the brake on it and its neighbours
(Silberberg & Markram 2007). VIP cells inhibit Martinotti cells and are switched on by attention, arousal and
acetylcholine: the veto on the veto (Pi et al. 2013). **known**

**The field.** Layer 5 trees stand in parallel; their summed dendritic currents make most of the local field
potential and the EEG. A field along a long cell pushes its two ends in opposite directions: one end depolarised, the
other hyperpolarised. Natural fields are weak (a fraction of a millivolt at the membrane) but shift spike timing and
pull neurons into step in slices (Anastassiou et al. 2011; Fröhlich & McCormick 2010), and slow activity can even
propagate through a slice with synapses blocked, by a mechanism consistent with field coupling (Chiang et al. 2019).
**known**. Pinotsis & Miller (2023) argue from models fitted to recordings that the field acts as a slow order
parameter that holds a working memory together and links areas: **known as a claim**, model-based, not consensus.

**LilBuddy.** It has a frame (the gist of a thread: a mean layer-15 state of Qwen3-1.7B) that it pushes back into the
network when its look-ahead says it is drifting. In practice the push rarely fires, and the strongest loop is its
own notebook text: grooves where the same thought returns (similarity ~0.9), the "I am a machine" countdown, walks in
the park "again". Its copy block forbids repeating any 6 tokens of its notebook, and it got round it by paraphrase
("Anttti", "a sense của direction"). Build 2 of InnerSpeech2 gave Qwen a coarse 128-dimensional slow field, and it
held the genre of a text, not its specifics.

## 2. The model

`lock.py`: a strip of cortex with 200 two-compartment neurons (soma + tuft), in four groups A, B, C, D that stand for
four thoughts. It has:

- **The lock:** a tuft above threshold starts a 25 ms calcium plateau that drives a burst. It needs both keys in
  practice: feedback to the tuft plus a back-propagated spike.
- **Martinotti:** each neuron's bursts build up facilitation, which decays over about 1 s. Martinotti inhibition hits
  the tufts nearby, only above a threshold (they need sustained bursting), and shunts the field's grip on those tufts.
- **VIP:** releases that inhibition where "attention" points.
- **The field:** the tufts' calcium currents, projected on K smooth spatial modes of the strip and smoothed over
  100 ms. Each neuron feels it as a tilt: tuft up, soma down.

There are **no synapses between the pyramidal cells**, so any memory or loop here can only come from the field. It is
a model built to test deductions, not a biophysical one. Its parameters were tuned only so that the background is
sane (about 10 spikes/s and 1 burst/s per neuron), and are listed in `lock.py`.

![examples](figs/examples.png)

*One cued thought (A, at 0.2–0.5 s), then nothing. Top: stuck. Middle: circling. Bottom: the whole strip ignites.*

## 3. Deductions and verdicts

**D1. A field made by the cells and felt back by them is a loop, so it can hold a thought with no synapses.**
**held.** After a cue to A, with the field on, A keeps bursting at 6.75/s against 0.0–0.06 for the others (E1). With
no field: 0.75 everywhere, the background. Control: a field of the opposite sign, one that works against the activity
that made it, holds nothing, and in the runs tried (brake 0 and 2, 3 seeds each) it never got stuck or
circled: only silence.

**D2. If the field's strongest part is the region-wide mean, it holds a level, not a content.** **held.** With the
mean mode included, all four groups ignite together (6.7/s each) and stay there: the whole strip locked in one rhythm
(E1, bottom panel above). A region-wide loop with no veto is a hypersynchronous state. Without the mean mode, only
spatial patterns are left, and the field holds the cued group alone.

**D3. The field can carry only what its modes can tell apart. A few smooth modes say *where* activity is, so the
field carries content only if a thought is a place.** **held** (E3).

| field | clustered thoughts: A minus others (bursts/s) | scattered thoughts |
| --- | --- | --- |
| 2 modes | +3.7 (smears into the neighbour B) | about 0 |
| 3–8 modes | +6.2 to +6.7 | about 0 |
| 16 modes | +4.4 (a far group lights up as well) | +0.4 |

With scattered thoughts every group rises to about 2 bursts/s (the background is 0.8): the field remembers *that*
something happened, not *what*. With too many modes, two places that look alike in those modes get confused (here C
lit up with A): a false memory made by the field's own shapes.

**D4. The field favours whatever made it, so on its own it makes a thought stick. The Martinotti brake grows with how
long a group has been bursting, so it unseats the incumbent. The balance decides.** **held** (E2, 3 seeds per cell,
30 s each).

![phase map](figs/e2_phase_map.png)

- No field: **silent**.
- Field stronger than brake: **stuck** on the cued thought.
- Brake strong enough: **circling**, where a thought holds for about a second, fades as its brake builds, and the next
  one takes over.

The order of the circle is not random. 67% of 1074 switches went to a neighbour on the strip, against 50% by chance:
the next thought is the one the field already half-supports. So **in circles, the field's geometry decides which
thought comes next.** **held**

**D5. A loop ends with a strong new input, with attention placed elsewhere, or when the field is turned down.**
**failed, and what replaced it is more interesting** (E4, E4b).

- In the stuck regime, a new input with both keys to C made it **stuck on C** (C held 100% afterwards). The content
  changed; the stuckness did not.
- One key alone (feedforward only) did the same, partly (C held 67% afterwards). I deduced the lock would ignore it;
  it did not, because the somas' back-propagated spikes plus the field supplied the second key.
- Attention (VIP) to C did nothing: releasing a brake where nothing drives produces nothing.
- Turning the field down to 30% for two seconds silenced A, and **A came back** when the field returned.
- Only a **lasting** change of the balance ended it (E4b): lower the field for good and the strip goes silent (3/3);
  raise the brake for good and stuck becomes circling (2/3).
- In the circling regime, attention to C made C win 63% of the time while it lasted, then the circle resumed.

So **being stuck is a property of the balance, not of the thought.** A new thought changes what you are stuck on.
A short distraction pauses the loop and it comes back. Attention chooses which thought wins inside a circle, not
whether the circle runs. **held, as the replacement deduction**

**D6. Martinotti cells cannot say no to the field.** **failed in part** (E5a). They cannot refuse the tilt; there is
no synapse to block. But a strong veto on a held group stopped its bursts (6.9 → 0/s) and the memory **did not come
back** when the veto ended. The bursts were the field's own source, so vetoing them starved the field at that place.
What Martinotti truly cannot refuse is the field made **by others**: the tilt at A turned from +1.0 to −0.3 under the
veto, set now by activity elsewhere.

**D7. An applied field along the cells moves the lock and the soma differently.** **held** (E5b).

![applied field](figs/e5_applied_field.png)

- Raising the applied field from 0 to +0.3 took bursts from 0.8 to 4.1/s (×5), but spikes only from 9.7 to 13.0/s
  (×1.3).
- Reversed, bursts vanished while spikes rose slightly: they moved in opposite directions.
- Under a strong veto, bursts stayed at zero and only the soma's part remained, with the opposite sign: spikes now
  *fell* as the field rose (5.5 → 2.9/s).

This is the cleanest prediction for real cortex (section 5).

## 4. Back to the question: the coarse field and the real one

**LilBuddy has two fields, and the strong one is not the one we built.**
- **The frame vector** is a direction in Qwen's 2048-dimensional space. It carries content wherever the content
  lives, a place or not, which is more than a few-mode brain field can do (D3). But it acts only when the push fires,
  and that is rare.
- **The notebook tail** is the one that loops. It is made by what LilBuddy wrote, it biases what it writes next, and it
  decays slowly as text scrolls out of view. That is the stuck regime of D4: a field that favours what made it, with a
  weak brake.

**The copy block is its Martinotti, and it failed the way D6 predicts.** It vetoes the outcome (the exact words) and
leaves the field (the gist in the context) alone. So the thought came back in another form: "Anttti", "a sense của
direction", a walk in the park "again". A veto on the surface does not end a loop held by a field underneath.

**Build 2's coarse field holding genre, not specifics, is D3.** A low-dimensional field remembers that something of a
kind is going on, not what.

**What the model says about getting stuck.** This is not a claim about any person, only what this model does.
- **Stuck** is the field outweighing an activity-driven brake.
- A new topic changes what you are stuck on, not that you are stuck.
- A brief distraction pauses the loop and it returns.
- Attention steers *which* thought wins inside a circle; it does not set *whether* there is one.
- What ends the loop is a lasting change of the balance between field and brake. That balance is a state variable,
  slower than any thought: in a brain it would be the level of the system (arousal, sleep, neuromodulation), not its
  contents.

**On steering and free will.** You can steer, and so can LilBuddy: in the model, steering is VIP choosing which
candidate gets past the brake. But the regime the steering acts in, field against brake, is set by something slower.
This matches the deduction from the previous round: you can choose what not to think, but not the mood you choose
within. That is an interpretation of the model, not a finding about free will.

## 5. Predictions

1. **Real cortex, applied field:** a weak field along the apical axis should change the fraction of bursts far more
   than the firing rate, and reversing the field should move them in opposite directions. With SST cells driven
   optogenetically, the burst effect should vanish and a smaller, opposite-signed effect on firing should remain
   (D7).
2. **Real cortex, persistent activity:** support from the field should be specific only for spatially clustered
   ensembles; distributed ensembles should get only a raised level (D3).
3. **Real cortex, silencing:** vetoing a held representation's bursts (SST activation) should end it; a brief, broad
   dampening should only pause it (D5, D6).
4. **LilBuddy:** to turn grooves into circling, give it a brake on the gist, not on the words. Subtract from a
   thread's frame a fatigue term that grows the longer the thread dominates. The prediction is that its grooves
   become circles between topics, and that the order of topics follows their similarity (D4). This is the next
   experiment.

## 6. Limits

- A toy model built to test deductions. The signs (the field favours its source), the shapes (cosine modes on a 1-D
  strip) and all parameters were chosen, not measured. The mode shapes create their own artefacts, such as the far
  group lighting up with 16 modes.
- Martinotti recruitment driven by bursts and the ~1 s facilitation are simplifications of what is known.
- Real fields come with oscillations, three-dimensional geometry, glia and conductive tissue, none of which is here.
- Pinotsis & Miller's memory claim is model-based. How strong field effects are in a living brain is debated.
- Nothing here shows consciousness or free will. It shows what a field and a veto do to a held thought.

## Run it

```
pip install numpy matplotlib
python experiments.py            # all experiments, about 5 minutes on a CPU; writes results/*.json and figs/*.png
python experiments.py e2 e5      # some
```

- `lock.py`: the model.
- `experiments.py`: E1 memory, E2 phase map, E3 what the field carries, E4/E4b breaking loops, E5 Martinotti and an
  applied field.
- `results/`: every number quoted above, per seed.

## References

- Larkum, Zhu & Sakmann (1999). A new cellular mechanism for coupling inputs arriving at different cortical layers.
  *Nature*.
- Larkum (2013). A cellular mechanism for cortical associations. *Trends in Neurosciences*.
- Silberberg & Markram (2007). Disynaptic inhibition between neocortical pyramidal cells mediated by Martinotti
  cells. *Neuron*.
- Murayama et al. (2009). Dendritic encoding of sensory stimuli controlled by deep cortical interneurons. *Nature*.
- Pi et al. (2013). Cortical interneurons that specialize in disinhibitory control. *Nature*.
- Suzuki & Larkum (2020). General anesthesia decouples cortical pyramidal neurons. *Cell*.
- Aru, Suzuki & Larkum (2020). Cellular mechanisms of conscious processing. *Trends in Cognitive Sciences*.
- Anastassiou, Perin, Markram & Koch (2011). Ephaptic coupling of cortical neurons. *Nature Neuroscience*.
- Fröhlich & McCormick (2010). Endogenous electric fields may guide neocortical network activity. *Neuron*.
- Chiang et al. (2019). Slow periodic activity in the longitudinal hippocampal slice can self-propagate
  non-synaptically by a mechanism consistent with ephaptic coupling. *Journal of Physiology*.
- Pinotsis & Miller (2023). In vivo ephaptic coupling allows memory network formation. bioRxiv
  10.1101/2023.02.28.530474.

Question and direction: Antti Luode (PerceptionLab). Model, experiments and casebook: Claude (Opus 5.5).
Do not hype. Do not lie. Just show.
