# Measuring against a coarser instrument

*What frame-quantised ground truth can and cannot certify in smartphone
running-gait analysis*

**Matteo Fanfoni**

**Status:** preprint, December 2026. Not peer-reviewed. Written from the
Strideo project's own validation of its two estimators; every figure is the
project's measured value on its first cohort, and the limits that attach to
those figures are stated with them (Section 8).

---

## Abstract

Strideo estimates running cadence, ground contact time, stride length and
vertical oscillation from a single side-on smartphone video, using two
estimators: a deterministic kinematics engine built on pose landmarks and
explicit rules, and StrideoNet, a pace-conditioned convolutional network of
about 277,000 parameters that reads landmarks only. Both were evaluated on 45
clips from five middle-distance runners at three genuine race paces, against
frame-by-frame hand annotation of the same 60 fps video.

The paper's subject is that reference. Hand annotation at 60 fps resolves a
footfall to one frame, 16.67 ms, which is coarser than the 10 ms contact-time
target it was used to check. Such a reference can detect systematic bias across
many contacts but cannot certify a single clip, and four further mechanisms
found in this project's own validation each made the reported number look
better than the truth: survivorship, self-masking outlier filters, asymmetric
filter errors, and compensating errors. The engine scores 3.99 ms mean absolute
error on contact time, but every constant behind its lead was fitted on the
same cohort; StrideoNet's 7.57 ms is held out runner by runner, yet matches a
baseline that never sees the video (7.67 ms). The contribution is the set of
methodological findings and negative results, not the accuracy figures, which
rest on five runners, one venue and one camera geometry.

---

## 1. Why race-pace running biomechanics, and why consumer video

Middle-distance racing is where running mechanics matter most and where they are
measured least. An 800 m or 1500 m race is run two to three times faster than
the speeds at which most biomechanical reference data were collected: van
Oeveren et al. (2017), a standard source on stride frequency selection, works at
2.4 to 2.9 m/s, while middle-distance race pace sits well above that range. The
literature that does reach race pace reaches it through championship
competition. Hanley et al. (2022, 2023) measured 800 m and 1500 m finalists at
the World Championships and found that speed increases came predominantly from
cadence rather than from stride length. An athlete would want to see that
pace-dependent shift in their own running, and no accessible instrument reports
it.

The instruments that could report it do not travel. Optical motion capture,
force platforms and instrumented treadmills produce the reference-quality
kinematics this literature is built on, and none of them can be taken to lane 5
of a municipal track on a Tuesday evening. So the gap lies between where that
knowledge was produced and where a runner actually runs.

Consumer video is the obvious candidate to close it, and the architecture is no
longer speculative. Uhlrich et al. (2023) demonstrated with OpenCap that
smartphone video plus deep learning can produce kinematics in the field at
under one per cent of a laboratory's cost. Young et al. (2023) validated
MediaPipe's BlazePose for running gait from a single smartphone camera, at
temporal errors averaging 10 to 14 ms, and Hii et al. (2023) validated a
MediaPipe pose model for gait analysis in walking. A phone, a tripod and a pose
estimator are a plausible instrument.

The difficulty starts once such a system exists and has to be validated. In the
field, the available reference is frame-by-frame manual annotation of the same
video, typically in Kinovea. That
reference has been characterised: Puig-Divi et al. (2019) established a working
envelope for Kinovea's coordinate and distance validity, Spanos et al. (2023)
reported its reliability for clinical gait analysis along with a
pelvis-position exception, and Hensley et al. (2022) and Leporace et al. (2023)
reviewed 2D video validity for running more broadly. None of that literature
foregrounds the arithmetic that follows from the frame rate itself, which
Section 4 works through.

One source needs flagging here, because this paper relies on it. The claim that
a well-run markerless system measures vertical displacement about twice as
precisely as hand annotation of the kind used here rests on Rogler (2023), a
single-author undergraduate poster rather than a peer-reviewed article. Its
reported figures, ICC 0.909, SEM 0.293 cm and MDC 0.959 cm, were checked
against its abstract, but the precision comparison must be read as resting on a
non-peer-reviewed source.

## 2. The system

Two estimators run over the same input. This section describes them so that the
later sections make sense; neither is offered as a contribution in itself.

**Input and preparation.** A single sagittal-view clip is recorded on an iPhone
at 4K 60 fps with stabilisation off, converted from variable to constant frame
rate, checked for frame quality, and reduced to the window in which the runner
is actually present in shot.

**The deterministic kinematics engine** works on pose landmarks and explicit
rules. BlazePose supplies 33 landmarks per frame for canonicalisation and
metrics, and RTMPose-x supplies hip and ankle landmarks used to drive contact
detection. Contacts are found in two passes. The coarse pass detects approximate
stance windows from the velocity of hip-to-ankle distance, a signal chosen
because camera shake displaces both landmarks together and therefore cancels out
of their difference. The fine pass refines the timing from toe-landmark
velocity, with linear interpolation between frames, so that a contact's timing
is not confined to whole frames.

Four further engine behaviours matter for what follows, because each of them is
either a correction fitted on this cohort or a filter, and Section 6 turns on exactly
that distinction. A landmark-in-bounds gate runs last, after every
contact-producing pass, and drops contacts whose hips and ankles are all outside
the frame; these are phantom contacts manufactured by interpolation in the
frames before the runner enters or after they leave shot, and they survive
earlier passes because they still look like a plausible alternating stride. The
strike-pattern vote runs inside detection, within the presence window, and is
cast at the refined initial contact rather than the coarse one. A single
half-frame constant corrects a late bias in detected initial contact. Forefoot
thresholds are expressed as fractions of resolution height with a frame-rate
term and carry no velocity term, an earlier pace-calibrated form having been
retired rather than repaired once it was shown to track coverage rather than
pace.

Spatial scale is recovered without any reference object in the runner's own
clip: the engine calibrates from the runner's declared stature against measured
body-segment pixel lengths, because a deployed system has no surveyed pole line.

**StrideoNet**, the neural network, takes the same video's landmarks and
predicts cadence, ground contact time and vertical oscillation directly; its
stride length follows from its cadence and the measured speed. Its input is a
reduced set of 17 sagittal landmarks with visibility, centred on the mean hip
position over the clip and scaled by median torso length. This removes where the
runner is in the picture, but a runner who crosses the frame still moves across
the network's input. The trunk is four
FiLM-conditioned convolutional blocks (3 to 32 to 64 to 128 to 128 channels), a
global average pool, and a shared 64-dimensional feature vector from which a
biomechanics head predicts the metrics and a confidence head is retained purely
as a training-time regulariser. The whole network is 276,516 parameters and
never sees a pixel.

The conditioning input is the declared pace (threshold, 1500 m or 800 m) mapped
to a fixed nominal value, not the runner's measured speed. Absolute measured velocity
is confounded with the runner's capacity and leaks runner identity into the
conditioning path, which at five runners would be a leak the aggregate error
would never reveal. A ratio of measured to target speed was implemented as an
alternative and not adopted: every conditioning signal that avoided the leak
also starved contact time of the absolute speed it depends on.

Two claims about this architecture would be wrong. Its accuracy does not justify
it: on the same features it does not clearly beat ridge regression, a comparison
Section 6 reports among several negative results. And the network is not an
independent estimator that matches or beats the engine. It is better described
as a fast, deployable approximation, and Section 6 quantifies the sense in which
even that comparison is unfair to it.

The per-contact filters that decide which detected contacts enter a reported
aggregate are not part of either estimator. They live in the scoring layer, are computed without reference to
ground truth, and are specified separately. Keeping detection and scoring
distinct is what makes it possible in Section 6 to remove the scoring layer and see
what the detector alone is worth.

## 3. Cohort, reference and calibration

**The cohort.** Forty-five clips from five competitive middle-distance runners,
recorded in a single session on 2026-07-07 on a 400 m synthetic track, in a
balanced 5 x 3 x 3 design: five runners, three paces, three repetitions each.
The three paces are genuine race intensities, threshold, 1500 m and 800 m, set
per runner from personal bests rather than prescribed as absolute speeds, and
they are run on a track rather than on a treadmill. Every clip was usable, every
clip was processed, and every clip was annotated.

**The geometry is fixed and recorded.** The camera sat 12.5 m from the running
lane's centreline at a height of 100 cm, shooting 4K 60 fps with stabilisation
off on the 1x lens. Four calibration poles of 1.40 m height were placed in the
lane at 0, 4.00, 11.00 and 15.00 m and filmed individually, with the most
vertical frame selected post hoc. Residual camera yaw of approximately 2.3
degrees was confirmed three independent ways at annotation time, and its
consequence is not negligible: the pole's local pixel scale varies by 4.5 to
6.4 per cent across the frame. Most of the calibration design exists to keep
that variation out of the reference values.

**The reference.** Every clip was annotated frame by frame in Kinovea for
initial contact and toe-off of each foot; a 15-clip subset, one repetition per
runner per pace, was additionally annotated for vertical oscillation. Two
choices in how the reference was built determine what it can measure.

First, stride length is derived, not pixel-measured. It is computed as
twice the tape-measured gate distance divided by the frame-counted number of
steps, an expression in which no pixel scale appears at all, so the yaw term is
structurally absent rather than corrected for. On a triangulation clip the
derived value is 431.9 cm, a yaw-corrected pixel measurement gives 428.2 cm
(0.9 per cent low) and the uncorrected pooled-scale pixel measurement gives
419.8 cm (2.8 per cent low). Two independent methods converging while the
uncorrected one sits 3 per cent away is the evidence for the choice.

Second, cadence is measured, not back-computed. It is fit per foot from the
annotated initial-contact frames rather than derived from stride length, which
in an earlier version manufactured the most precise quantity in the set out of
the noisiest input. The fit is an endpoint average rather than a least-squares
regression: a deliberate choice, recorded as one.

**Scoring.** Reported per-contact aggregates are computed on ground-truth-matched
contacts, with the reference side averaged over those same contacts, rather than
on the raw detected set. Two further per-contact filters then apply, both
computed without any reference to ground truth: one drops contacts whose initial
contact or toe-off falls outside the runner's presence window, and one drops
contacts whose duration is an outlier against that clip's own contact-duration
distribution, using a median and median absolute deviation rather than a mean
and standard deviation. The filters, their constants, and the reason a filter
can flatter the number it filters are the subject of Section 5.

**How to read the design.** This is a feasibility demonstration on five
subjects, not a validation study. Five runners give five folds, which is enough
to test cross-subject generalisation and not enough to estimate it precisely.
The design supports statements of the form "roughly X" and does not support a
certified threshold claim, a limit the pre-registration fixed before any model
was trained.

Three cohort limitations shape what the reference itself can say. Stature spans 163 to 186 cm, which is enough range
for the anthropometric scale study to say something about between-runner
scatter, but only just, at four degrees of freedom. Runner heights are
self-declared rather than tape-measured, so declared-height error stays folded
inside the between-runner scale term and is not separable from genuine
anatomical scatter. And footwear has zero variation: every runner wore track
spikes, so the system's shoe-stack term is untested here rather than validated.

## 4. The central limit

At 60 frames per second, a hand annotation of a footfall resolves to one frame,
which is 16.67 ms. The quantity being measured, ground contact time, is being
claimed accurate to under 10 ms. The reference is coarser than the error it is
being used to certify.

The reference is still useful, but for only one of two kinds of claim, and the
two are routinely conflated. A per-clip claim of the form "this clip's ground
contact time is accurate to within 10 ms" is unsupportable in principle against
a 60 fps reference,
however good the aggregate looks, because the instrument cannot resolve the
distinction being asserted. The aggregate claim survives, and survives for the
same arithmetic reason: quantisation error is bounded by the frame interval and
is not systematically signed, so averaging over several hundred annotated
contacts leaves a systematic multi-frame offset clearly visible while the
quantisation itself averages down. **Ground truth of this kind is an instrument
for detecting bias, not a label that certifies a value.**

The same arithmetic applies to this project's own target. The pre-registered
≤10 ms is a target for the aggregate and cannot be a per-clip certification, so
this paper never presents it as one. On this cohort the target also turns out not to discriminate between good
and uninformative estimators, which Section 6 shows.

The reference's own repeatability was measured rather than assumed, and it lands
where the arithmetic predicts. On a blind re-annotation of a previously
annotated clip, 3 of 7 contacts moved, and every one of them moved by exactly
one frame. The annotator's disagreement with themselves is therefore at the
quantisation scale, not below it. This is a property of the reference system, not
of the estimator, and no accuracy claim measured against that reference can
honestly be tighter than it.

The same discipline was applied to the one metric where a tolerance had to be
chosen rather than inherited. Vertical oscillation is annotated by reading a
landmark's pixel height at two frames, where a 7 cm oscillation spans only a few
pixels and two hand-placed cursor reads on a soft-tissue landmark through
clothing carry real error. The repeatability of that annotation was measured
across all five runners with a gap of at least a week before any tolerance was
set, and the tolerance was then set deliberately above the measured
repeatability, on the reasoning that a threshold at the measured value would
fail roughly half the clips of even a perfect estimator on annotation noise
alone.

The argument generalises. Any study that reports sub-frame per-clip accuracy for
a gait event against frame-rate-limited hand annotation is reporting something
its reference cannot support. A better estimator does not fix that; a faster
reference or a weaker claim does.

![Left: the seven contacts from a blind re-annotation of the same clip, three
of which moved a full frame. Right: a modeled quantisation-noise SEM curve
against contact count, alongside an illustrative systematic offset that does
not shrink with N.](../assets/manuscript_fig_quantisation.png)

**Figure 1.** The reference's own noise floor exceeds the claim it is asked to
certify (left, measured); averaging over the cohort's contacts does not shrink
a genuine bias the way it shrinks quantisation noise (right, modeled from the
frame interval, not an additional measured claim).

## 5. Four ways a validation flatters itself

The four mechanisms below were each found in this project's own validation, each
measured rather than argued, and each corrected. They are reported together
because they share a shape: every one of them makes the reported number better
than the truth, and none of them is visible in the number itself.

**1. Survivorship inverts the naive intuition.** The natural assumption is that
clips where the detector performs badly drag the average down, so excluding them
is the flattering move and keeping them is the conservative one. The opposite is
true. Clips where the detector finds fewer contacts than the reference contains
score better: 2.45 ms on the worst-covered clips against 5.01 ms on fully
covered ones. A missing contact does not bias the mean, it removes a sample; and
the contacts that go missing are the difficult ones, so what is left behind is an
easier subset. Excluding poorly covered clips therefore makes the honest figure
worse, moving it to 4.18 ms, and the headline figure carries about 0.19 ms of
flattery from this
source that no exclusion rule can remove by exclusion. Eighteen of the
forty-five clips are scored on fewer contacts than they contain. The remedy
adopted was to flag and caveat rather than to exclude, which keeps the balanced
design intact and keeps the direction of the bias on the record.

**2. Outlier filters can mask the defects they exist to catch.** A per-contact
duration filter judges each contact against its own clip's dispersion. But a
clip containing defective contacts has an inflated dispersion precisely
because those contacts are in it, and the inflated dispersion raises the
threshold that was supposed to flag them. The filter's sensitivity is therefore
lowest exactly where it is most needed. The fix is to bound the scale on both
sides: a floor, because a clip with six to nine contacts and near-identical
durations drives its dispersion estimate towards zero and flags everything, and
a cap, because a clip whose dispersion is inflated by its own defects must not
be allowed to set its own bar. Both bounds are anchored to the balanced design
across all forty-five clips rather than fitted to the errors being detected.

**3. An asymmetry rule for designing such filters.** The two errors a filter can
make are not equivalent, and treating them as equivalent is what produces
flattered numbers. A **missed defect** leaves a bad contact in the reported
aggregate, so the reported figure is worse than reality: conservative, and
honest. A **false drop** removes a good contact, so the reported figure is
better than reality: flattering, and the direction in which validation error
compounds silently. The rule follows: prefer the design that makes no false
drop, even at a worse headline number. It was applied against interest here.
The adopted, position-aware design scores 3.991 ms with zero false drops. A
uniform-threshold design scored better on the headline number, 3.941 ms, and was
rejected anyway, because it bought that improvement with one false drop. Two
further uniform designs scored 3.973 ms and 4.091 ms while making three and two
false drops respectively. No uniform threshold in the tested range reaches the
catchable defects without first dropping a well-measured contact, because the two
populations interleave. Position in the clip, not threshold height, separates
them.

**4. Compensating errors can manufacture a good aggregate.** Two of the five
runners post near-perfect ground contact times, and the reason is not accuracy.
Their initial contact is over-corrected by 0.31 frames while toe-off runs 0.28
frames early, and the two errors cancel. Per-runner accuracy across the cohort
ranges from 1.8 to 6.7 ms, and the runners at the good end of that range are the
ones getting the cancellation. This sets a trap for anyone tuning against a
single summary number: correcting either error alone makes the reported figure
worse, so a maintainer who fixes a genuine
defect will see the headline metric degrade and may reasonably conclude the fix
was wrong. The only way to see it at all is to decompose the error into its
parts, which requires a reference that resolves the parts separately.

The same mechanism then turned up a second time, in a subsystem with nothing in
common with contact timing. The pipeline converts pixels to metres through an
anthropometric scale, and the reference that scale is checked against assumes
each runner travels along the calibrated line. They do not. Correcting the
reference for where each runner actually ran, from camera geometry alone,
redistributes the error rather than shrinking it: the between-runner term more
than doubles, from 0.45 to 1.02 per cent, because each runner's deviation from
the line had been masking that runner's genuine scale bias. The published
decomposition understated it by more than half. One runner is the clean case,
running consistently about 1.9 per cent inside the calibrated line with a
spread of 0.90 per cent, which is positioning rather than estimator noise.

The second instance carries more weight than the first. The ground contact
instance is unattributable in this cohort (Section 8), because strike pattern and runner identity are the same variable, so whether the
cancellation belongs to forefoot striking or to two particular individuals
cannot be decided here. The scale instance carries no such confound. Taken
together they establish the mechanism as a property of how validation is
designed rather than a possible quirk of two subjects.

It also produced this project's cleanest case of declining an improvement. The
correction moves the headline interval for that scale in the flattering
direction, and it was kept out of the project's register of publishable claims
anyway, because it moves variance out of a term estimated across all forty-five
clips into one estimated across five runners. The point estimate improves while
the bound around it widens, and a figure whose only good feature is its point
estimate is what a register built to prevent over-claiming should refuse. The
outlier guard that motivated the exercise was dropped for a related reason: once
the reference was corrected, the anomaly the guard existed to catch disappeared,
leaving it nothing to flag.

![Left: worst-covered clips score 2.45 ms against 5.01 ms for fully-covered
ones. Right: excluding the worst-covered clips from the current cohort raises
the reported figure from 3.99 ms to 4.18 ms.](../assets/manuscript_fig_survivorship.png)

**Figure 2.** Worst-covered clips score better than fully covered ones (left),
so excluding them raises the cohort figure from 3.99 ms to 4.18 ms (right).

## 6. Is the comparison fair?

Compared directly, the two estimators of Section 2 have a clear winner. The test
is also unfair, and the unfairness can be measured: the engine's margin comes
from constants fitted on the cohort it is scored on, and the network's figure,
though honestly held out, does not show what a reader would assume either.

**The headline comparison.** The deterministic kinematics engine agrees with
Kinovea annotation at 3.99 ± 3.60 ms mean absolute error across all 45 clips.
StrideoNet scores 7.57 ms under leave-one-runner-out cross-validation, which
matches a baseline that never sees the video:
predicting each clip as the training runners' mean contact time for its pace
scores 7.67 ms, and repeat runs of the same network configuration land between
about 7.6 and 7.8 ms. Compared at the project's own unit of independence, the
runner, the engine's lead is a paired t(4) = -4.83 at p = 0.0085, with the
engine ahead on 5 of 5 runners. Both estimators come in under the
pre-registered ≤10 ms target, but on this cohort the target does not
discriminate: a single constant that ignores both the video and the pace
scores 9.79 ms, also under 10, because the five runners' mean contact times
span only 157 to 167 ms. Only the engine's figure is materially below the
no-video baselines.

**Where the engine's margin comes from.** Two ablations show how much of it
depends on constants fitted on the cohort it is evaluated on. Remove the
deployable per-contact filter and the comparison is a tie at 6.53 ms, p = 0.55,
engine ahead on 3 of 5 runners. Remove the half-frame initial-contact correction
and the engine loses outright at 11.47 ms, which is worse than the network and outside the
pre-registered target. StrideoNet's figure is held out by runner, by
construction, in every fold. The engine's is not held out at all.

A provenance audit of the engine's ground contact path puts a number on the
exposure: of 9 constants, 3 have never been held out, and exactly 1 pair
carries both a holdout and a cross-cohort transfer test. That pair is the
standard the others should be held to, and it is not the branch where the
larger residual lives.

**The significance test has its own limit**, which comes from n = 5 rather than
from this result. The non-parametric test cannot clear 0.05 at five paired
observations: with five same-sign differences the Wilcoxon p is 0.0625, its
floor. The significance above therefore rests entirely on a
t-test's normality assumption over five points, and is reported that way.

![Bar chart: engine as shipped 3.99 ms, engine with the deployable filter
removed 6.53 ms, engine with the initial-contact correction removed 11.47 ms,
and StrideoNet's held-out 7.57 ms, against a dotted line for the 7.67 ms
no-video pace-only baseline and a dashed line for the 10 ms pre-registered
target.](../assets/manuscript_fig_ablation_ladder.png)

**Figure 3.** Removing one fitted component at a time moves the engine from
ahead of StrideoNet's held-out figure to behind it, and past the
pre-registered target. StrideoNet's own figure sits on the no-video, pace-only
baseline (dotted). A constant that ignores the video and the pace, not drawn,
scores 9.79 ms, just under the target.

Comparing an in-sample figure against a held-out one is the kind of flattery
this paper is about, so a robustness check was run. Re-deriving the filter's two
distributional constants leave-one-runner-out (fold values ranging 0.0216 to
0.0332 for the floor and 0.0459 to 0.0594 for the cap) and re-scoring each
held-out runner leaves the engine's figure unchanged, 3.991 to 3.991 ms, with 0
of 45 clips changing at all, which confirms that the filter's cap is not what is
carrying the result. The lead does not survive removing the fitted correction.
The duration threshold's own shape
constants remain fitted in-sample rather than held out; that residual exposure
is what the provenance audit above quantifies.

**Which figure to trust.** StrideoNet's evaluation is the most defensible
procedure in this work: it is the only figure
produced with no test-set influence at all, and a leakage audit found no path
from the held-out runner into it. But a pace-only lookup with no video scores
the same, so the figure shows that the evaluation is honest, not that the
network reads contact time from the video. The engine's 3.99 ms is the better
number and the weaker claim, because its machinery was fitted where it was
scored. In general, comparing a hand-tuned estimator against a cross-validated
model is not a like-for-like test, whatever the p-value says.

**What the network learned.** The obvious reading of a convolutional network
under-performing a rule-based method on a temporal quantity is that the network
never learned to represent time. It did: a leave-one-runner-out ridge probe
recovers held-out cadence from the content the network's global average pool
discards at R² = 0.572, against 0.091 from the temporal mean the pool actually forwards to the prediction heads. The
oscillatory description of gait is computed in the trunk and then averaged away.

Delivering that content to the heads then failed every way it was tried, under
pre-registration written before the arms were run: 3 pre-registered treatment
arms against 2 fresh controls, 25 fold-runs. The capacity-costly direction,
widening the head's input from 128 to 512 and then 896 numbers, made held-out
loss rise monotonically. The capacity-free direction, a readout that swaps the
mean for oscillatory magnitude at an identical 276,516 parameters, left cadence
worse on 5 of 5 folds, the very metric the probe had recovered. Capacity was
therefore not the explanation, and the negative result does not come from
paying for the information with extra parameters.

![Left: a ridge probe recovers R² 0.572 from the content the network's global
average pool discards, against R² 0.091 from the temporal mean it forwards.
Right: the follow-up arms that tried to deliver that content to the
prediction heads, reported qualitatively (no per-arm loss values are on the
record).](../assets/manuscript_fig_probe_result.png)

**Figure 4.** A ridge probe recovers held-out cadence from the content the
global average pool discards (left, quantified). Every follow-up arm that routed
that content to the prediction heads made held-out results worse (right,
qualitative).

**What transfers.** A probe measures what a representation *contains*, not what
a trainable head can *use*. At this data scale the two came apart completely, so
probe accuracy is not evidence that a model can be made to exploit a signal.

The attribution of that failure to sample size is inferred, not measured. The
data scale is the most likely
explanation, at roughly 6000:1 parameters to clips, and the overfitting
signature is already on record with 2 of 5 folds reaching their best epoch at
epoch 3 of 100. But no data-scaling curve was run, so "more data would fix it"
is untested, and three alternatives remain open: that all four readouts tried
are inadequate summaries, that the frozen training protocol is the limit, or
something else entirely.

The wider architecture investigation closed mostly negative: an auxiliary embedding
head was measured inert and deleted, input smoothing was not adopted, trunk
width came out a replicated three-way tie across a tenfold parameter range,
landmark ordering was a clean negative, and the convolutional network does not
clearly beat ridge regression on the same features. Separately, several changes
were implemented, measured and not adopted on the evidence, including scale
conditioning, a weak-vote demotion rule, an onset-artefact rule, and the
better-scoring filter design of Section 5.

**External review.** The evaluation design was put to an external reviewer with
software and technology expertise in August 2026, who assessed it as
defensible and confirmed that leave-one-runner-out cross-validation is the
right approach at this dataset size; the pack reviewed included the disclosure
that the convolutional network shipped over its pre-registered ridge challenger
on non-accuracy grounds, which was not raised as a defect. This is an
assessment of the evaluation design, not an endorsement of any accuracy figure.
Asked separately why the deterministic engine appears more accurate than the
network, the same reviewer attributed it to the small dataset combined with
deterministic methods being more stable when conditions match their
assumptions, which is materially the mechanism measured from the inside above.
That adds no evidence, but it makes it less likely that the in-house reading was
motivated.

## 7. Forward: should a validated estimator supply its own training labels?

Annotating a cohort by hand is the dominant cost of work like this. If a
deterministic estimator has been shown to agree with hand annotation closely
enough on a given metric, an obvious question follows: can that estimator label
the next cohort, and how small can the hand-annotated subset become? This
section reports the evidence that bears on it and the decision the project took
for its second cohort.

**The three options** were full hand annotation as at present; engine-derived
labels only, with no hand annotation; or a hybrid, in which the engine labels
the bulk and a small stratified hand-annotated subset is retained for evaluation
and bias calibration.

**What the certification evidence says.** A pre-registered test asks, per metric,
whether the deterministic engine's own value is unbiased enough at the cohort
level to stand in as a training label. All the figures in this section are the
engine's; none describes StrideoNet's outputs, whose only scored metric is
contact time (Section 6). Re-run at the current pipeline version, cadence and stride
both pass, and their verdicts must be read with different caveats.

Cadence is the metric with a clean certification. On the scored contact set its
residual is +0.104 per cent, runner-level t(4) = +0.81, p = 0.465, 3 of 5
runners on the positive side, and 45 of 45 clips within ±2 per cent. Two things
travel with that figure. It is the scored set, ground-truth-matched and gated as
described in Section 3. The raw engine aggregate, which uses no annotation, is a
different number: +0.151 per cent, runner-level t(4) = +0.62, p = 0.568, with
all 45 clips within ±5 per cent, and it also
certifies. It did not always: until exit-zone contacts whose timing had fallen
back to a coarse estimate were excluded from the cadence average, the raw figure
read +1.9 per cent and failed one of the pre-registered conditions. Which of the
two is being quoted must still be said, and this section quotes the scored one.
And cohort-level unbiasedness is not per-clip accuracy, although on cadence the
per-clip spread is now tight, with the worst scored clip at +1.33 per cent.

Stride length is the one where the verdict moved, and it needs its caveats in
the same breath. At the cohort level it is unbiased and certifies: runner-level
mean -0.507 per cent, t(4) = -1.05, p = 0.354, 2 of 5 runners on the positive
side, 44 of 45 clips within ±5 per cent. Four qualifications are mandatory.
Three are given here and the first two are the ones that get dropped; the
fourth, which stride shares with velocity, is the label-inheritance point below.
First, this does not mean stride length is accurate: cohort-level unbiasedness
and per-clip accuracy are different claims, the worst individual clip sits at
-6.2 per cent, and that residual is a heavy negative tail from
badly-measured clips, predictable from ground-truth-free signals, rather than a
calibration offset that could be corrected away. The two most extreme clips of
that tail, once at -15.8 and -12.2 per cent, were traced to a single smoothing
defect and fixed; the rest of the tail is not explained by it. Second,
"certifies" is a term of art meaning one specific thing, that pipeline stride
may stand in as a training label on a clip with no hand annotation; it is not a
fitness-for-purpose statement. Third, p = 0.354 is a failure to reject, not
evidence of no bias: this is a five-point test and it is underpowered, so the
honest reading is that an earlier cohort-bias objection is no longer supported,
not that bias has been shown absent.

Velocity certifies alongside stride, and belongs in the same breath because it
is the quantity stride's own derivation runs through. Runner-level mean
-0.359 per cent, t(4) = -0.67, p = 0.538, 2 of 5 runners on the positive side,
44 of 45 clips within ±5 per cent, worst clip -5.5 per cent. All
three pre-registered conditions pass. The same two qualifications that matter
most for stride apply here for the same reason: this is a cohort-level
unbiasedness result rather than a per-clip accuracy claim, and a five-point
test at p = 0.538 is a failure to reject, not evidence that no bias exists. It
also certifies the value as a training-label candidate, which is a narrower
claim than saying a displayed speed reading is accurate to any stated margin.

Ground contact time does not fully certify, and never did, for the reason
Section 4 gives: part of its residual is a property of the reference rather than of
the estimator.

**Timing labels and spatial labels inherit different errors.** Cadence and
ground contact time are read from frame timing alone. Stride length and velocity
run through the pixel-to-metre scale, and Section 5 gives that scale's error as
about 1.02 per cent coherent per runner, roughly twice what the earlier decomposition implied. The
two kinds of metric therefore inherit different things when they are used as
labels. A per-clip random error partly averages out across the clips of one
runner; a per-runner error is identical in sign on every clip that runner
appears in, and under leave-one-runner-out it lands whole on the held-out fold,
which is the fold the design has no way to absorb it in. So label amplification
is not one decision. It is safe in a different sense for the timing metrics than
for the spatial ones, and a hybrid sized and stratified correctly for cadence is
not automatically sound for stride.

**A precedent inside this project.** Vertical oscillation is already labelled by a fitted
correction rather than measured directly, because the raw pipeline measurement
runs low against hand annotation. That correction's leave-one-out error is
14.65 per cent against the ground truth's own per-cycle spread of 12.1 per cent,
which means most of the residual is label noise rather than estimator error, and
it also means the label is only valid for the extraction it was derived on. A
correction of this kind travels with its own assumptions, and they are easy to
forget.

**What the hybrid would have bought, and what it would have cost.** The
strongest argument for retaining a hand-annotated subset is the one Section 6 raises:
the engine's constants have almost never been held out, and only one pair has
ever been tested across cohorts. A stratified subset in a second cohort is the
instrument that would test them out-of-cohort, and the
engine-labels-only option would make that permanently unanswerable. Against it,
an undetected estimator defect passes straight through as a label, and
stratifying the subset is a harder design problem than it first appears,
because the error structure differs by strike pattern and a subset not balanced
across strike would measure the wrong thing.

**The decision.** The project chose full hand annotation for its second cohort,
as for the first. Every clip will be annotated for contacts, and StrideoNet will
continue to train on hand annotation rather than on engine output, so that it
remains an estimator independent of the engine it is compared against. The
evidence above is why: the timing and spatial metrics would need different
amplification designs, and the question that matters most, whether the engine's
accuracy survives a new cohort at all, can only be answered against an
independent reference. Every constant producing its margin was fitted here and
evaluated here, and a second cohort annotated in full is what tests them.

## 8. Limits

Four caveats attach to every figure in this paper.

1. **n = 5 runners.** Every statistical test reported is a five-point test, and
   Section 6 gives the concrete consequence: the non-parametric test cannot clear 0.05
   at that sample size regardless of how clean the effect is.
2. **One venue, one geometry, one frame rate**: a single track, a fixed 12.5 m
   camera distance, 4K 60 fps throughout.
3. **The engine's figure is in-sample** with respect to its own constants, while
   the network's is held out by runner. The two numbers are not the same kind of
   number.
4. **The ground truth resolves to one frame**, 16.67 ms, and its own annotator
   repeatability was measured at 3 of 7 contacts moving by exactly one frame on
   a blind re-annotation.

**One design flaw cannot be repaired after collection.** In this cohort each
runner exhibits exactly one strike pattern, so strike pattern and runner
identity are the same variable. Strike-dependent effects are therefore
unidentifiable no matter what analysis is applied, and Section 5's compensating-error
finding is the concrete casualty: whether the cancellation is a property of
forefoot striking or of two particular individuals cannot be determined from
these data. The casualty is that instance rather than the finding. Section 5's
second instance, in the spatial scale, carries no strike confound and is
attributable, so the mechanism itself rests on evidence this cohort can support
even though its ground contact case does not. This is recorded as a recruitment
constraint for any second cohort, which needs strike balance across runners,
and it is not something a cleverer analysis can recover.

**Two claims are out of scope by construction.** Nothing here supports a
fitness-for-purpose claim: this is not validated for deployment, clinical or
coaching decision-making, at n = 5 with one geometry. And no accuracy figure
reported here may be carried to a new runner, venue, camera geometry or frame
rate; the forefoot thresholds of Section 2 were already found to diverge between
geometries, which is the concrete instance of the general problem.

**Deferred work.** Which landmark and which pose estimator vertical oscillation should use
at all is unresolved, as is whether fitting a correction to a four-cycle
annotation is sound given the label's own spread. The coupled initial-contact
and toe-off bias of Section 5 is unfixed, because fixing either half alone degrades
the reported figure. Fitting the initial-contact correction
leave-one-runner-out, which would put the engine on the network's held-out
footing, has not been done. The heel-strike branch's constants carry no recorded
derivation, unlike the forefoot branch's. The per-runner scale bias of Section 5 has a
cause that cannot be isolated here: it is confounded with self-declared height
error for the reason Section 3 gives, and separating the two needs measured statures,
which this cohort cannot now supply. Whether the dissociation of Section 6 is really
about sample size is untested, since no data-scaling curve was run, and
reopening that question belongs to a cohort with more clips rather than to a
finer grid on this one. A second cohort, fully annotated (Section 7), is the only way
to answer whether any of it generalises.

**If vertical oscillation is mentioned at all**, two limits are mandatory. No
tolerance is claimed for it: the raw measurement runs 54.5 per cent low against
hand annotation on all 15 annotated clips, and what is reported carries the
fitted correction described in Section 7. And the oscillation ratio, oscillation
as a percentage of step length, has never been compared against any reference at
all. It is a descriptive display quantity, not a measurement with a known error,
and in particular it must not be compared to a running watch's vertical ratio,
which is a different measurement from a different sensor with nothing correcting
between the two.

---

## References

- Hanley, B., Bissas, A., Merlino, S., & Burns, G. T. (2023). Changes in
  running biomechanics during the 2017 IAAF World Championships men's 1500 m
  final. *Scandinavian Journal of Medicine & Science in Sports*, 33(6), 931-942.
- Hanley, B., Merlino, S., & Bissas, A. (2022). Biomechanics of world-class
  800 m women at the 2017 IAAF World Championships. *Frontiers in Sports and
  Active Living*, 4, 834813.
- Hensley, C. P., et al. (2022). Reliability and validity of 2-dimensional video
  analysis for a running task: a systematic review. *Physical Therapy in Sport*,
  58, 16-33.
- Hii, C. S. T., Gan, K. B., Zainal, N., Mohamed Ibrahim, N., Azmin, S., Mat
  Desa, S. H., van de Warrenburg, B., & You, H. W. (2023). Automated gait
  analysis based on a marker-free pose estimation model. *Sensors*, 23(14), 6489.
- Leporace, G., Metsavaht, L., Gonzalez, F. F., Jesus, F. A. D., Machado, M.,
  Guadagnin, E. C., & Gomes-Neto, M. (2023). Validity and reliability of
  two-dimensional video-based assessment to measure joint angles during running:
  a systematic review and meta-analysis. *Journal of Biomechanics*, 157, 111747.
- Puig-Diví, A., Escalona-Marfil, C., Padullés-Riu, J. M., Busquets, A.,
  Padullés-Chando, X., & Marcos-Ruiz, D. (2019). Validity and reliability of the
  Kinovea program in obtaining angles and distances using coordinates in 4
  perspectives. *PLoS ONE*, 14(6).
- Rogler, I. (2023). Exploration of vertical oscillation during running using
  marker-less motion capture. Sacred Heart University Academic Festival
  (student poster, not peer-reviewed).
- Spanos, S., Kanellopoulos, A., Petropoulakos, K., Dimitriadis, Z., Siasios,
  I., & Poulis, I. (2023). Reliability and applicability of a low-cost,
  camera-based gait evaluation method for clinical use. *Expert Review of
  Medical Devices*, 20(1), 63-70.
- Uhlrich, S. D., Falisse, A., Kidzinski, L., et al. (2023). OpenCap: human
  movement dynamics from smartphone videos. *PLOS Computational Biology*, 19(10),
  e1011462.
- van Oeveren, B. T., de Ruiter, C. J., Beek, P. J., & van Dieën, J. H. (2017).
  Optimal stride frequencies in running at different speeds. *PLOS ONE*, 12(10),
  e0184273.
- Young, F., Mason, R., Morris, R., Stuart, S., & Godfrey, A. (2023).
  Internet-of-Things-enabled markerless running gait assessment from a single
  smartphone camera. *Sensors*, 23(2), 696.
