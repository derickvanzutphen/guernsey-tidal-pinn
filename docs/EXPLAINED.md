# How this project works, in plain English

This is the long version of the README, for anyone (including future me) who
wants to understand every step without reading the code first.

## 1. The question

Around Guernsey the tide rises and falls by up to 10 metres, and the water
races through the channels between the islands: the Little Russel (between
Guernsey and Herm), the Big Russel (between Herm and Sark), the Swinge and the
Alderney Race, one of the fastest tidal streams in Europe.

Knowing **how fast the water flows** matters for boats, for search and rescue,
for pollution spills and for tidal energy. But currents are hard to measure:
a current meter (an ADCP) is expensive and only tells you about one spot.
**Sea level** is easy to measure: tide gauges are cheap and sit in every harbour.

So the question is: **if I only know the sea level at a few places, can I work
out the currents everywhere?**

## 2. Why sea level tells you anything about currents

Two pieces of physics connect them. These are the *shallow-water equations*:

1. **Slopes push water (momentum).** If the sea surface is higher in one place
   than another, gravity pushes the water downhill. The Earth's rotation
   (Coriolis) bends the flow to the right, and friction with the sea bed slows it.
2. **Water can't appear or disappear (mass).** If more water flows into an area
   than out of it, the sea level there must rise.

So the *shape* of the sea surface, and how it changes, contains information
about the currents. The catch: a few tide gauges tell you the sea level at a
few points only, not the full shape of the surface. Something has to fill in
the gaps, and that something should obey the physics.

## 3. The data

* **The "truth":** the Copernicus Marine AMM15 model, an official operational
  ocean model of the North-West European shelf at 1.5 km resolution. I use its
  hourly sea level and depth-averaged currents for 2025 and January to November
  2026, on a 52 x 34 grid around the Channel Islands (1,713 sea cells).
* **Why a model and not real measurements?** Real current measurements
  everywhere don't exist. A model gives a complete, consistent "answer sheet",
  so every method can be marked fairly. To check the answer sheet is realistic,
  `08_check_real_gauges.py` compares it with two **real** tide gauges (St Helier
  in Jersey and Dielette in France): the match is very close (correlation 0.99+,
  main tide within 2% in height, about 10 minutes early in timing).
* **The "gauges":** I pretend there are tide gauges at a handful of grid cells
  and hide everything else. Each method only gets sea level at those cells,
  January to September 2025, plus the water depth everywhere. **It never sees a
  single current measurement.**
* **The tests:** predict the currents in every cell, every hour, in
  October to December 2025 (the future) and in all of 2026 (a whole year the
  methods never saw), and compare with the truth.

## 4. How tides are described: constituents

The tide is the sum of many regular waves caused by the Moon and the Sun. Each
one is called a *constituent* and has a fixed period. The biggest here is M2,
the main lunar tide (12 h 25 min). S2 is the solar one (12 h); when M2 and S2
line up you get spring tides, when they cancel you get neaps. There are also
daily ones (K1, O1) and shallow-water "overtides" (M4, M6) that make the tide
lopsided.

At any one place, each constituent is fully described by two numbers: its
**amplitude** (how big) and its **phase** (when it peaks). This project uses 21
constituents. Fitting them to a record of sea level is called *harmonic
analysis*, and it's how tide tables are made.

## 5. The classical methods (the opponents)

### The simple one, step by step

1. **Harmonic analysis at each gauge:** fit the 21 constituents.
2. **Interpolate across the map:** spread each constituent's amplitude and phase
   between the gauges with a smooth surface (a thin-plate spline, or a simple
   quadratic surface).
3. **Turn slopes into currents:** for each constituent, solve the simplified
   (linear) momentum equation, which says how a sea-surface slope that rises and
   falls at a known frequency drives a current, with Coriolis and friction.

The weakness: any error in the sea-level map of step 2 goes straight into the
currents of step 3.

### The strong one: the grid solver

Put a grid over the sea and treat the sea level and the currents in every grid
cell as unknowns. Then find the values that satisfy *everything at once* as well
as possible: match the gauges, obey the momentum equations, conserve water, and
be smooth. That is one very big "best fit" problem (about 5,000 unknowns per
constituent), and because the simplified equations are linear, a computer solves it
exactly in a second or two. Oceanographers have used this idea for decades.

## 6. The PINN

A **neural network** is a flexible function with many adjustable numbers
(weights) that are tuned during training. A **physics-informed** neural network
(PINN) is trained to match the data *and* to obey physical equations at the same
time.

### What the network does

* **Input:** a position (x, y) on the map.
* **Output:** the 21-constituent tidal description *at that position*: for sea
  level, east-west current and north-south current, a mean value plus an
  amplitude and phase for each constituent (3 x 43 = 129 numbers).
* To get the value at a time t, those numbers are combined with the known
  constituent waves, exactly like a tide table.

This design means the network only has to learn the *map* of the tide. Time is
handled exactly, so it can predict next week or next year.

Under the hood: the position goes through *random Fourier features* (sines and
cosines at many scales, which helps a network draw sharp detail), then a
4-layer network of 256 units each.

### How it's trained (the loss)

Each training step scores the network on these things and nudges the weights to
reduce the total (6,000 steps, about 25 minutes on a laptop):

| Part | What it checks | Where |
|---|---|---|
| Data | predicted sea level matches the gauges | at the gauge cells, Jan-Sep 2025 |
| Momentum | slopes, Coriolis, friction and the currents balance | 2,048 random points in space and time, new ones every step |
| Mass | water is conserved | same random points |
| Coast | no water flows into the land | 1,024 random points on coastlines; **switched off** in the final version (see section 7) |

The physics terms use **automatic differentiation**: the network is a formula,
so PyTorch can compute exact slopes (like dh/dx) of its output, which is what
the equations need. The sea-bed depth enters through a smooth version of the
depth map, so the slope of the sea bed counts too.

### Why the physics matters: the "data-only" test

I trained the exact same network with the physics switched off. It matches the
gauges perfectly (that's all it's asked to do) but produces nonsense between
them: a sea-level error of 1.6-1.9 m away from the gauges, against about 0.22 m
for the PINN. And without the physics it has no reason to output any current
at all. **The physics is what turns 25 numbers into a map.**

## 7. What went wrong on the way (and what fixed it)

* **Collapse to "no flow".** With the physics weighted strongly, the network
  found a lazy answer: a flat sea and no currents satisfies the equations
  perfectly. Fix: start the network at zero, train on the gauges first (300
  steps), then fade the physics in over 300 more steps.
* **The mass equation is touchy.** I checked how well the *truth itself* obeys
  the equations on this grid. Momentum: about 6% off in open water. Mass: about
  8% off compared with the size of the flows. But in the mass equation the water
  flowing in and the water flowing out almost cancel: each is about 8 times
  bigger than the rise and fall of the sea they produce. So an 8% error in the
  flows turns into about a 60% error in the predicted rise and fall. (Copernicus
  re-grids its model from its own rotated grid onto a regular latitude-longitude
  grid, which is a likely source of those few percent.) Forcing strict mass
  conservation then pulls the PINN *away* from the answer sheet, so the mass term
  is weighted very lightly. My first write-up called this "a 50% violation of
  mass conservation"; re-checking showed that was misleading, so it's corrected.
* **The coastline rule blocked the channels.** On a 1.5 km grid the coastline is
  a staircase of square cells, so "no flow into the land" pointed the wrong way
  along diagonal coasts and choked the narrow Little Russel. Switching that rule
  off was the single biggest improvement: the predicted Little Russel peak went
  from 0.73 to 1.33 m/s, and the overall error dropped too.
* **Tuning, honestly.** Round 1: eleven settings, all on *one* gauge layout and
  only scored on Oct-Dec 2025, then frozen before running the other layouts and
  2026. The ones that made things worse are written down too
  ([`outputs/tuning.md`](../outputs/tuning.md)): a much stronger momentum term
  stopped the network fitting the gauges; switching mass conservation off *or*
  making it stronger both hurt. Training twice as long barely changed the overall
  error but pushed the channel peaks up a lot.
* **Round 2, overnight, with the rules written down first.** Four techniques
  from PINN research papers, judged by a rule fixed in the code *before* the
  runs (beat the run-to-run noise, don't weaken the channel peaks). Winner:
  **multi-scale Fourier features**, which give the network a second, finer
  "ruler" for position alongside the first. Error on the tuning layout
  0.293 -> 0.257 m/s, and it then improved all five layouts it was never tuned
  on. Two of the techniques did nothing and one made it worse; that's written
  down too.
* **Round 3: the simplest idea won.** The grid solver suggested seven changes to try.
  Most did nothing or hurt. Telling the network to trust the gauges ten times more
  took layout A from 0.257 to 0.237 m/s, and helped four of the five other layouts too. It made the
  five-harbour case slightly worse (0.48 -> 0.51), and that is reported as well.
* **A bug in the first version.** The first (DeepSeek-written) version left the
  sea-bed slope out of the mass equation. A unit test now checks the physics code
  against an independent finite-difference calculation.

## 8. Results, in plain English

Measured as the typical size of the current error, over every sea cell and every
hour (RMS of the velocity error, in m/s). For scale, the currents here regularly
reach 2-3.5 m/s, and guessing "no current at all" scores about 0.81 m/s.

| Gauges | Simple classical | Grid solver | PINN | PINN + solver averaged |
|---|---|---|---|---|
| 5 island harbours (the realistic case) | 1.61 | 0.44 | 0.51 | **0.42** |
| 10 random | 0.56 | **0.32** | 0.36 | 0.33 |
| 25 random (three sets) | 0.56-0.68 | 0.24-0.31 | 0.24-0.26 | **0.22-0.26** |
| 50 random | 0.61 | 0.26 | **0.22** | **0.22** |

* **The PINN easily beats the simple method.** With five harbours the simple method
  falls apart (worse than guessing zero), because it has to guess the edges of the map
  from five points clustered in the middle.
* **The grid solver is as good as the PINN overall (better with few gauges, worse with
  many), and takes under a minute instead of over an hour.** That is an uncomfortable result for a PINN project,
  and the most important one. It means the win over the simple method came from
  using all the physics at once, not from the neural network as such.
* **Averaging the two is best overall.** They make different mistakes, which
  partly cancel: about 7-8% better on average than either one alone.
* On **2026**, a year no method saw, the results are almost identical. The
  model hasn't just memorised 2025.
* Training the network again from two other random starting points changes the
  answer by less than 0.01 m/s, so it isn't a lucky run.
* **Sea level** away from the gauges: with 10 or more gauges, every method with
  physics is at about 0.22 m, which is the floor: the leftover is weather (storm surges),
  which no tide method can predict.

### With real tide gauges

In a bigger box there are three real tide gauges: St Helier (Jersey), Dielette
and Cherbourg (France). Feeding the PINN their *real* recorded sea level, gaps
and all, instead of model values gives almost the same current error (0.60 vs
0.59 m/s). The grid solver does better still here: 0.46 m/s either way. With only
three gauges about 100 km apart, the simple classical method gives
nonsense (worse than guessing zero). Trained on two real gauges, the PINN
predicts the third one's real record to within 0.31 m at Dielette (classical:
1.40 m). And a public gauge at St Peter Port would make the currents better.

### Does it know when it's wrong?

Five networks, each trained without one of the five harbour gauges, each
predicting the harbour it never saw. That gives an error estimate without
looking at the answers: 0.33 m, against a true error of 0.31 m. Where the five
networks disagree is roughly where they're wrong (correlation 0.70). But the
disagreement is too small: the real errors are about 2.3 times bigger, so it's
over-confident. In banking this is called model risk, and it's the kind of
thing that has to be checked before anyone relies on a model.

I also used the disagreement to pick three new tide-gauge sites. They helped,
but no more than three random coastal sites did. Sea-level disagreement turned
out to be the wrong guide for improving *currents*. That's a negative result,
and it's reported as one.

### What it still gets wrong

* **Peak speeds in the narrow channels are still too low.** With 25 or more
  gauges, the PINN gets about 75-85% of the true peak speed in the Little Russel
  and the Alderney Race, and 65-77% in the Big Russel and the Swinge
  (much less with only the five harbour gauges). Before tuning it got almost
  nothing in the Little Russel; switching off the coastline rule fixed most of
  that. Channel speed-ups are exactly what the mass equation would teach it, and
  that's the equation the data won't let it use properly.
* **The truth is a model.** It matches real gauges well for sea level, but the
  currents haven't been checked against real current meters.

## 9. Questions people will ask

**Why not just train a normal neural network on current data?**
Because the whole point is that current data doesn't exist in most places. The
network never sees currents: it infers them from sea level plus physics.

**So is the neural network pointless?**
For this problem, on its own, a good classical solver does the job just as well and
much faster. The network still adds something: it uses the full nonlinear equations,
gives a smooth answer at any point rather than on a grid, and makes different
mistakes, so combining the two gives the best map. Finding that out, by building
the strongest opponent I could and then reporting the score, is the point of
testing a model properly. Many PINN papers have been criticised for only comparing
with weak methods.

**Isn't the classical method using physics too?**
Yes, both are. The simple one uses it step by step, the grid solver all at once.

**How do you know the PINN isn't just lucky?**
Six gauge layouts, including three different random sets of 25; three
different random starts for the network on the same layout; a test period in
the future (Oct-Dec 2025) and a whole unseen year (2026). The settings were
tuned on one layout only and kept fixed for the others.

**Why is the mass equation weighted so lightly? Isn't that cheating?**
It's the opposite: the "truth" data itself only satisfies that equation to
within a few percent of the flows, and because inflow and outflow nearly cancel,
those few percent become a big error in the rise and fall of the sea. Enforcing
it strictly would make the model disagree with the truth for reasons that have
nothing to do with the ocean.

**What would you do next?**
Use the model's native-grid data (so mass conservation holds more exactly),
validate the currents against real current-meter data, get the St Peter Port
harbour gauge record, and move the edge of the map away from the Alderney Race,
where the biggest errors are.

## 10. Glossary

* **Depth-averaged current:** the water speed averaged from the surface to the
  sea bed (what the shallow-water equations describe).
* **RMS / RMSE:** root-mean-square error, a "typical size" of the error that
  punishes big misses more than small ones.
* **Collocation points:** the random points where the physics is checked.
* **Harmonic oracle:** a harmonic fit to the *true* currents, the best any
  tide-only method could possibly do (about 0.07 m/s; what's left is weather).
* **Ablation:** removing one ingredient (here, the physics) to show it matters.
