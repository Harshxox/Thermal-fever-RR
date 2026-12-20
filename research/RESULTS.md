# Breathing rate and pulse feasibility in the FLIR recordings

The strongest full-coverage breathing baseline was the dominant frequency of brightness in a tracked nasal region. Its mean absolute difference from the filename references was **1.83 breaths/min across 74 training clips**. Performance varied substantially between paced and normal breathing. Of 40 timestamped test clips, **14 passed** a separate, more conservative check for a repeatable breathing signal. An eight-clip pulse pilot yielded **zero publishable heart-rate estimates**.

## Recordings and references

The 74 training MP4s comprise 29 normal-breathing filenames and 45 paced filenames. The paced targets are 8 (14 clips), 12 (18), 16 (4), 20 (5), and 24 (4) breaths/min. The 40 timestamped test MP4s split evenly between November 26 and December 14. The exports show colorized thermal faces, frequently filmed from below. The training files average 3.32–8.78 frames/s and the test files 8.47–8.78 frames/s. Pixel colors represent the displayed thermal palette.

The three photographs in the video folder contain a name/count sheet and records of normal and paced breathing. The numerical training comparison uses values in individual filenames. A pacer setting describes a target. Its difference from the estimate combines measurement error and the participant's deviation from that target. The duration used for handwritten counts and the row assignments for timestamped clips require confirmation. The test CSV therefore reports estimates and signal checks. I found no identified synchronized pulse or ECG reference in these sheets. [Reference sheets and clips](../video/)

## Breathing comparison

Mean absolute difference is expressed in breaths/min. Coverage differences matter when comparing rows.

| Method | All training | Normal breathing | Paced breathing | Training estimates |
|---|---:|---:|---:|---:|
| Median label from the other participants | 4.095 | 3.621 | 4.400 | 74/74 |
| Nasal brightness, time between peaks | 2.853 | 2.354 | 3.164 | 73/74 |
| Nasal brightness, strongest frequency | **1.828** | 2.859 | **1.164** | 74/74 |
| Ridge regression, participant held out | 2.025 | **2.072** | 1.995 | 74/74 |
| Ordinary linear regression, participant held out | 2.023 | 2.212 | 1.901 | 74/74 |
| Neural network with two hidden layers, participant held out | 2.317 | 2.226 | 2.375 | 74/74 |
| Waveform 1D CNN, participant held out | 3.300 | 3.312 | 3.292 | 74/74 |
| Nose minus cheeks, strongest frequency | 2.384 | 2.959 | 2.013 | 74/74 |
| Nose minus cheeks, after signal checks | 1.145 | 1.545 | 0.745 | 22/74 |

The plain nasal spectrum also achieved 1.15 on the same 22 accepted clips. Most of the improvement in the last row came from selecting easier recordings. **All 14 clips targeting 8 breaths/min were rejected**, even though some had a clear nasal frequency near 8. A failed check means the output needs review. It cannot distinguish slow breathing, motion, poor tracking, and a weak thermal signal on its own.

### Learning how much to trust the nasal spectrum

The constant blend combines the nasal spectrum and ridge predictions. The weight is learned by minimizing mean absolute error. Each outer fold holds out an entire participant group. Inside the remaining groups a second participant-held-out evaluation supplies ridge predictions for learning the weight. Ridge is then refitted on the outer training data. Neither model uses the participant name, pacing instruction or target rate as an input. The analysis uses the existing manually initialized nasal regions.

| Method | All 74 clips | 29 natural | 45 paced | Within 2 breaths/min |
|---|---:|---:|---:|---:|
| Learned constant blend | 1.814 | 2.640 | 1.282 | 56/74 |
| Nasal spectrum | 1.828 | 2.859 | 1.164 | 55/74 |
| Learned adaptive blend | 1.910 | 2.847 | 1.306 | 54/74 |
| Ridge | 2.025 | 2.072 | 1.995 | 48/74 |

The learned constant blend had the lowest overall mean absolute difference among the seven methods evaluated on all 74 clips. On the full training set it assigned 80.5% weight to the nasal spectrum and 19.5% to ridge. The adaptive variant learned two weights based on disagreement among frequency and peak estimates. It gave a larger overall difference. The smallest overall error on paced breathing came from the spectrum alone, and ridge gave the smallest on natural breathing.

The constant blend's advantage over the spectrum was 0.014 breaths/min. A descriptive 95% paired bootstrap interval for blend minus spectrum was −0.132 to +0.108, resampling participant groups 10,000 times with their held-out predictions fixed. Both directions of change are plausible. These are exploratory comparisons on development data already used to guide method choices. The 40 timestamped recordings have candidate predictions ready for independent timed-count validation. Run `python research/compare_breathing_blends.py` to reproduce the analysis and rescore any matched counts. [Comparison figure](breathing_blend_comparison.png) · [Scores and intervals](breathing_blend_comparison.csv) · [Per-clip results and learned weights](breathing_blend_predictions.csv)

### Why compare ordinary regression, ridge and a neural network?

Several inputs summarize the same breathing cycles. For example, the nasal spectral rate and the nose-minus-cheek spectral rate have a Pearson correlation of 0.84 across the 74 training clips. Ordinary least squares freely fits a weight for each input. Ridge penalizes large weights, which can reduce sensitivity to overlapping inputs. Here their overall errors were almost identical. Ridge gave a smaller mean difference on the 29 natural-breathing clips and ordinary regression gave a smaller one on the 45 paced clips.

All three models used the same nine clip-level features and the same 29 participant-held-out folds. Each fold fitted its own median imputation and scaling on training participants. Ridge retained its existing penalty of 10. The neural network used two hidden layers of eight and four units, tanh activations, a weight penalty of 1, L-BFGS and a target standardized inside each training fold. The primary seed was 42. Across seeds 42, 7 and 21 its overall mean absolute differences were 2.317, 2.579 and 2.327 breaths/min. This tests whether a nonlinear model improves predictions from the existing features. Learning from the full nasal waveform is a separate experiment. [Held-out predictions by clip](breathing_model_predictions.csv) · [Training script](compare_estimators.py)

For each clip, I manually marked the area immediately below the nose at about 1.9 seconds, in shuffled file order and without the rate labels on screen. An image-template tracker followed that region. FFmpeg resampled the original presentation timestamps to 4 Hz for breathing analysis. I compared timing between peaks with the dominant frequency in a 0.10–0.50 Hz band. A further method subtracts the adjacent cheeks and combines the three displayed color channels using their first principal component. These are assisted measurements with an approximate initial region.

The quality checks require at least 25 seconds of usable analysis window, sufficient tracking, a concentrated spectral peak, agreement with peak timing and both halves, and low correlation with tracked motion and cheek brightness. These thresholds are experimental. For the machine-learning comparison, one of 29 inferred participant groups was held out at a time. The model used image-derived features only. The other rows quantify fixed signal methods. All method comparisons are exploratory because the training results also informed the recommendation.

## Test outputs

### CNN trained on the nasal waveform

The CNN reads the filtered nasal brightness samples in their original order at 4 Hz. It uses the same reviewed nose coordinates and analyzed interval as the spectrum baseline. Each clip is centered and scaled using its own waveform. Two learned convolutions (8 and 4 channels, kernels of 15 and 9 samples, second dilation 2), ReLU activations, masked temporal mean pooling and a linear output give 425 trainable parameters. Padding contributes nothing to the temporal mean. Each clip contributes one loss term. The target is standardized within each training fold. The fixed run used seed 42, 100 full-batch Adam steps at 0.005 and the same inferred participant groups as ridge.

The CNN had a larger mean absolute difference than ridge in both natural and paced breathing. It predicted an average of 12.37 breaths/min for the 14 clips paced at 8, and 15.31 for the four clips paced at 24. This result concerns one small CNN and one training configuration. The saved experimental model uses all 74 labeled videos. Its outputs on the 40 timestamped test files are candidates for comparison with independent counts. At the time of the experiment the worksheet had zero matched counts. [Per-clip predictions and references](waveform_cnn_predictions.csv)

### Nose-minus-cheek and dashboard estimates

The dashboard's nasal-brightness estimator accepted 6/40 test clips and 22/74 training clips with saved nose positions. The 14 test clips discussed below passed the separate nose-minus-cheek experiment. The dashboard reports coverage from the deployed estimator's [batch results](breathing_results.csv). Independent count comparisons use the [timed count worksheet](timed_breath_counts.csv).

In a second run, all 40 test files went through the new-upload breathing path without saved positions. Face Mesh checked the color anchor frame and retried with inverted grayscale when needed. It returned a nose region for 30 clips. Seven rates passed the signal checks, 23 needed review, and ten had no region. These are coverage figures. Accuracy in breaths/min requires matched counts.

Seven clips from each test date passed. The 14 estimates span **12.9–24.4 breaths/min**. Reasons for review include disagreement between the two halves (19 clips), weak tracking (15), disagreement between peak timing and frequency (13), a diffuse spectrum (12), and similarity to motion or cheek brightness (5). More than one reason can apply to a clip.

For example, `FLIR_20261214_024424.mp4` produced **12.9 breaths/min** from the nose-minus-cheek spectrum, **12.7** from nasal brightness alone, and **13.3** from peak timing. The detector found **13 peaks in a 58.0-second analysis window**. This shows agreement between methods on an individual recording. Accuracy on that person requires a matching reference count.

In the per-clip CSV, use `rr_estimate_br_min` and `rr_status` together. Candidate columns preserve the numerical outputs on clips flagged for review. `detected_peaks_in_window` counts algorithm-detected peaks after excluding 1.5 seconds at each end. The chart shows the earliest timestamped clip that passed. [All 114 recordings](video_estimates.csv) · [Method comparisons](training_comparison.csv) · [Breathing waveform and training scatter](breathing_results.png)

## Heart rate and its relationship to breathing

I inspected eight test recordings, four spread across each recording date. I used native frame timestamps and tracked two separate forehead patches. I looked for a 48–120 cycles/min image signal that appeared on both sides, persisted across the two halves, and was distinct from motion and background changes. All eight failed at least one check. Seven had a gap longer than one second between source frames. Even a plausible-looking frequency can be misleading. In one clip the forehead patches gave 74 and 74 cycles/min, yet the two halves gave 102 and 57. The CSV preserves these image frequencies for inspection and leaves heart rate empty. [Pulse pilot](pulse_feasibility.csv)

Respiratory sinus arrhythmia means that the timing between heartbeats can vary with breathing phase. A breathing-rate estimate alone cannot identify a person's mean heart rate. A meaningful combined output is the number of independently measured heartbeats per breathing cycle, or the change in heart rate between inspiration and expiration when synchronized beat and breath timings are available. [Physiology of respiratory sinus arrhythmia](https://pubmed.ncbi.nlm.nih.gov/20420940/)

## Recommended experiment

1. **Keep the nasal spectrum as the breathing baseline.** Display breaths/min, window duration, detected peaks, waveform, and a reason when the measurement needs review. Evaluate against independent timed breath counts or a respiratory belt. Report error and coverage by participant, pacing target, and natural breathing. Analyze the 8-breaths/min failures separately before using the quality checks in the dashboard.
2. **Apply deep learning first to locating the nostrils.** Annotate additional frames at different poses, reserve entire participants for evaluation, and compare a small thermal-specific detector plus tracking with the manually initialized baseline. The immediate question is how much accuracy and coverage survive automatic localization. Nasal tracking and the choice of thermal signal both affect performance. [Thermal nostril detection with adaptive respiratory phase tracking](https://www.mdpi.com/1424-8220/26/1/278) · [Mobile thermal breathing-signal study](https://discovery.ucl.ac.uk/id/eprint/1571043/1/boe-8-10-4480.pdf)
3. **Collect an independent cardiac signal.** For the next session, record thermal video, synchronized RGB facial video, and fingertip PPG or ECG. Estimate pulse from the RGB forehead or cheeks and compare it with the contact reference. A thermal-only follow-up could use higher-frame-rate radiometric facial video and track a superficial forehead vessel. A published thermal-only study used 30 fps and compared against ECG. Only after identifying a cardiac signal should the software calculate beats per breath or phase-dependent changes. [Combined RGB and thermal experiment](https://pmc.ncbi.nlm.nih.gov/articles/PMC8777727/) · [Thermal forehead-vessel study](https://openaccess.thecvf.com/content_cvpr_workshops_2013/W13/papers/Gault_A_Fully_Automatic_2013_CVPR_paper.pdf)

## Reproduce the analysis

From the repository root, with the project virtual environment, FFmpeg and ffprobe installed, run these commands in order.

```powershell
.\venv\Scripts\python.exe research/estimate_video_rates.py
.\venv\Scripts\python.exe research/compare_estimators.py
.\venv\Scripts\python.exe research/pulse_feasibility.py
.\venv\Scripts\python.exe research/plot_breathing_results.py
```
