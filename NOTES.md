# NOTES

**Signal used:** causal prosodic features (final pitch level and slope, energy decay, final-syllable
voicing, speaking rate, turn-context like pause index and prior-pause durations) plus two
neuro-motivated signal-processing additions that were rigorously validated to help: delta/theta
bandpass-filtered envelope features (Giraud & Poeppel 2012's cortical speech-tracking bands,
implemented as fixed Butterworth+Hilbert filters, no training) and, for English only,
stimulus-specific-adaptation-style leaky-integrator habituation features (Ulanovsky et al. 2003).
Final pitch level (falling pitch → end-of-turn) was consistently the single strongest cue in both
languages, matching the classic declarative-intonation-marks-completion finding.

**Where it still fails:** performance is asymmetric — English improved 25% over the silence
baseline, Hindi only 7%, and Hindi's shorter/tighter pause-duration distribution makes the
threshold/delay operating point unstable at n=248 pauses (several neuro-motivated features that
raised AUC actually *worsened* Hindi's graded delay metric, so they were excluded there). The
model also has no access to lexical/semantic content, missing cases where completion is signaled
by grammar rather than prosody.

**With one more day:** replace the local per-pause feature extraction with a self-supervised
predictor trained on a proper multi-horizon, discretized future-voice-activity objective
(Voice Activity Projection style, Ekstedt & Skantze 2022) instead of trivial next-frame
regression, which is what limited two rigorously-tested predictive-coding attempts this session;
and reframe the problem as a hazard-rate estimate over elapsed silence (motivated by
interval-timing neuroscience, Buhusi & Meck 2005) rather than a single static probability per
pause — better matching how a live agent actually experiences a growing silence, though this
would require a different scoring interface than the one specified here.
