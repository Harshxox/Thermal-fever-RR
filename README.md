# Thermal Vital Sign Analyzer

The local Flask dashboard measures forehead surface temperature from camera temperature maps and estimates breathing rate from thermal video. Open [Thermal Lab](http://127.0.0.1:5051/), select a recording or upload a file, then analyze it. **Run sample** analyzes a supplied FLIR clip.

Each upload selects one file. A still image produces a forehead result only. Breathing rate and its waveform appear when you analyze a video.

To populate the recording library after cloning, place the local training MP4s in `video/traning/` and the test MP4s in `video/test/`. Git excludes the raw recording folder.

## Start the dashboard

From the repository root on Windows, with Python 3.10 and FFmpeg (`ffmpeg` and `ffprobe`) on PATH, run the following in PowerShell.

```powershell
py -3.10 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe app.py
```

Open [the local dashboard](http://127.0.0.1:5051/). You can upload your own file or inspect the saved research tables after cloning. **Run sample** and the library analysis require the local MP4s. The spelling `traning` is the folder name used by the code.

## What the project produces

| Output | Method and reason for using it | What a teammate can report |
|---|---|---|
| Forehead surface temperature | Facial landmarks or a reviewed position locate exposed skin. The estimator takes the median of valid camera-temperature pixels in that patch. | Surface °C when the export preserves documented temperature units. The supplied color MP4s support brightness and a labeled simulation only. |
| Breathing rate | Track brightness below the nostrils over time and find the strongest repeating cycle. A trained ridge regressor provides a second estimate from nine signal features. | The dashboard shows a video waveform, breaths/min and signal quality. A still image supplies no time series. |
| Heart rate | Three research pilots looked for pulse in forehead brightness, small head movements and the output of a pretrained thermal neural network. | Zero of eight pilot clips passed the respective checks for each method. Heart rate remains unavailable. |

## Comparative analysis for the research paper

**Study design.** The 74 development clips cover 29 participant groups inferred from filenames. The 29 natural-breathing clips have filename-based references. The 45 paced clips have instructed rates of 8, 12, 16, 20 or 24 breaths/min. A pacing instruction documents the target and may differ from how the participant actually breathed. All methods below use the same clips and reviewed nasal starting positions. Each learned method is scored on participants excluded from its fit. For the blends, an inner participant-held-out loop learns the mixing weight using only the outer training participants. The 40 timestamped test clips have no independently matched timed counts in the saved worksheet.

**Table 1. Methods implemented for breathing-rate estimation.**

| Method | What it uses | Why include it | Where it runs |
|---|---|---|---|
| Nasal spectrum | Finds the strongest frequency of the filtered nasal brightness waveform and multiplies it by 60. | Gives a directly inspectable signal-processing baseline that needs no training. | Dashboard primary estimate |
| Ordinary linear regression (OLS) | Learns a weighted sum of nine features describing cycle timing, frequency, tracking and signal quality. | Tests how far a simple linear model can go. | Offline comparison |
| Ridge regression | Uses the same inputs as OLS and penalizes large coefficients (`alpha = 10`). | Several features measure similar cycles. The nasal and cheek-corrected spectral estimates have a correlation of 0.84 on these clips. The penalty limits the influence of overlapping inputs. | Dashboard comparison and offline evaluation |
| Multilayer perceptron (MLP) | Two hidden layers of 8 and 4 units learn nonlinear combinations of the nine features. | Tests whether nonlinear relationships improve on linear regression with the same information. | Offline comparison |
| Temporal convolutional neural network (1D CNN) | Two convolution layers learn short patterns from the ordered nasal waveform at 4 Hz. The model has 425 trainable parameters. | Tests whether learning from the waveform improves on hand-designed features. | Offline training and prediction |
| Learned constant blend | Combines the nasal spectrum and ridge estimates with one fitted weight. | Tests whether their errors partly offset each other. | Offline comparison |
| Learned adaptive blend | Varies the mixing weight according to disagreement between the signal's frequency and timing estimates. | Tests whether changing the weight for each recording improves the blend. | Offline comparison |

**Table 2. Agreement with provisional breathing references on the same 74 development clips.** The three error columns give the mean absolute difference in breaths/min. Lower is better. The last column counts clips within ±2 breaths/min of their reference. This comparison includes review-flagged candidates.

| Method | All 74 | Natural (29) | Paced (45) | Within ±2 |
|---|---:|---:|---:|---:|
| Learned constant blend | **1.814** | 2.640 | 1.282 | **56/74** |
| Nasal spectrum | 1.828 | 2.859 | **1.164** | 55/74 |
| Learned adaptive blend | 1.910 | 2.847 | 1.306 | 54/74 |
| Ordinary linear regression | 2.023 | 2.212 | 1.901 | 48/74 |
| Ridge regression | 2.025 | **2.072** | 1.995 | 48/74 |
| MLP (seed 42) | 2.317 | 2.226 | 2.375 | 41/74 |
| Waveform 1D CNN | 3.300 | 3.312 | 3.292 | 34/74 |

**Interpretation.** The constant blend had the lowest overall error among these seven methods. Its fit on all development clips gave 80.5% weight to the nasal spectrum and 19.5% to ridge. Table 2 uses weights learned separately in each held-out fold. The blend improved on the spectrum by just 0.014 breaths/min. A paired 95% bootstrap interval for the difference (blend minus spectrum) was −0.132 to +0.108 breaths/min over 10,000 participant-group resamples of the held-out predictions. The interval includes zero. Ridge performed best on natural breathing, the spectrum performed best on paced breathing, and both neural networks had larger overall differences than ridge. Independent timed counts are needed to establish performance on new recordings. [Numerical results](research/breathing_blend_comparison.csv) · [Per-clip predictions and weights](research/breathing_blend_predictions.csv) · [Paper figure](research/breathing_blend_comparison.png)

### Breathing-rate loss comparison

**Table 3. Prediction loss on the same 74 development clips.** Every clip contributes equally. The training objective describes how each model was fitted. The three numerical columns score its predictions against the provisional references, with each participant group held out during fitting. Lower values indicate closer agreement. [Per-clip predictions used for all three metrics](research/breathing_blend_predictions.csv)

| Method | Training objective | MAE (breaths/min) | MSE (breaths/min)² | RMSE (breaths/min) |
|---|---|---:|---:|---:|
| Learned constant blend | Minimize absolute error when fitting one mixing weight | **1.814** | 9.663 | 3.108 |
| Nasal spectrum | Direct frequency estimate, no model fitting | 1.828 | 10.667 | 3.266 |
| Learned adaptive blend | Minimize absolute error when fitting disagreement-dependent weights | 1.910 | 10.305 | 3.210 |
| Ordinary linear regression | Minimize squared error | 2.023 | 9.165 | 3.027 |
| Ridge regression | Minimize squared error with an L2 penalty on coefficients | 2.025 | **8.772** | **2.962** |
| MLP (seed 42) | Minimize squared error on standardized targets with an L2 weight penalty | 2.317 | 9.696 | 3.114 |
| Waveform 1D CNN | Minimize mean squared error on standardized targets | 3.300 | 18.653 | 4.319 |

Mean absolute error (MAE) answers “By how many breaths/min did a prediction miss its reference on average?” The **constant blend** scored lowest on this measure. Mean squared error (MSE) gives larger misses more weight. Root mean squared error (RMSE) takes its square root to return to breaths/min. **Ridge** scored lowest on both squared-error measures. The 40 timestamped clips remain outside this comparison because they lack matched reference counts.

**Dashboard coverage.** With the saved nasal positions, the deployed quality checks accepted 22/74 development clips and 6/40 test clips. Those fractions describe how often the dashboard had enough signal to report a usable rate. To evaluate accuracy on the test clips, enter an independently counted number of breaths for the exact interval in the worksheet and report both paired error and coverage. [Dashboard results](research/breathing_results.csv) · [Timed-count worksheet](research/timed_breath_counts.csv)

### Heart-rate feasibility

| Method tested on the same eight test clips | What the experiment checked | Result |
|---|---|---|
| Forehead brightness | Looked for a pulse-band frequency that appeared on both sides of the forehead and persisted across the two halves of a clip. | 0/8 passed. [Brightness pilot](research/pulse_feasibility.csv) |
| Head motion | Used optical flow to track small vertical movements of the upper face and subtracted background motion. | 0/8 passed the signal-strength and agreement checks. [Motion pilot](research/head_motion_pilot.csv) |
| Pretrained AMPNet thermal model | Compared its predicted waveform on the face with outputs from the background and a repeated still frame. | 0/8 passed. One clip produced the same 78.8 cycles/min peak in all three inputs. [Model and control results](research/thermal_checkpoint_pilot.csv) |

These recordings provide no verified pulse labels with which to fit or validate a breathing-to-heart-rate formula. For the paper, report the eight-clip feasibility result and leave beats/min unreported. [Heart-rate methods and breathing-harmonic example](research/VIDEO_ONLY_RECOMMENDATION.md)

## Forehead measurement

For the supplied videos, `research/forehead_regions.csv` records the reviewed center of a small patch of exposed forehead at 1.9 seconds. Two clips have blank positions because the reference frame was washed out. The tracker compares the surrounding facial texture across five sample frames. Weak or ambiguous matches are discarded. A video needs a majority of its samples to report a median. New files use facial landmarks with an agreement check. Click the reference image or enter the forehead coordinates to correct a position.

For 8-bit display images and color videos, **Simulated forehead temperature** reproduces the reference repository’s brightness calculation on this project's forehead patch. Given its mean grayscale intensity `g`, the simulated forehead value is `31 + 7 × g / 255`. A separate linear regression, fitted to 1,018 usable records from the UCI Infrared Thermography Temperature Dataset, gives `simulated oral = 0.25078 × simulated forehead + 28.30811`. Videos average the per-frame simulations when forehead tracking passes. The API returns both in `temperature_simulation`. The assumed display scale has no calibration for the supplied recordings, so the person's actual temperature is unknown. [Regression parameters](calibration_params.json) · [Reference implementation](https://github.com/Sharbin33/-contactless-vital-sign-measurement/blob/0cecba0e65c693388bd427598b6b16a52aeb9ca4/thermal_analysis.py)

To measure **surface °C**, use a camera export that documents its pixel units. Under **Upload files**, choose the matching units. Supported inputs are single-channel floating-point TIFFs containing Celsius and single-channel 16-bit PNGs, TIFFs or native 16-bit videos containing centikelvin (for example lossless FFV1 MKV). The estimator uses native values inside the forehead patch and rejects invalid pixels. For Celsius maps it excludes non-finite values. For centikelvin it also excludes zero. The temperature API field is `forehead_skin_temp_c`. The optional multipart fields are `temperature_encoding` (`display`, `celsius` for stills, or `centikelvin`), `forehead_x` and `forehead_y` (normalized image coordinates). Legacy oral and fever fields remain empty.

Across the supplied 114 clips, 88 passed the tracking check on at least three of five sampled frames, 24 provided a reference-frame brightness only, and two had no reliable forehead patch. In a visual check of 12 midpoint frames, the tracker accepted eight. Their median distance from a manually marked forehead center was 2.47 pixels on 144 × 192 previews. These figures describe placement and coverage. Temperature error in °C remains unmeasured on these clips. [Midpoint coordinates and results](research/forehead_tracking_validation.csv)

## API Usage

The local Flask server exposes endpoints at `http://127.0.0.1:5051`.

**1. Health Check**
```bash
curl http://127.0.0.1:5051/health
```

**2. Standard Analysis**
```bash
curl -X POST -F "image=@path_to_image.png" http://127.0.0.1:5051/api/analyze
```

**3. Debug Analysis (Returns full pipeline images)**
```bash
curl -X POST -F "image=@path_to_image.png" http://127.0.0.1:5051/api/analyze/debug
```


## Breathing rate from thermal recordings

Open the dashboard at http://127.0.0.1:5051/. Select a training or test recording, or upload a video. The app measures the dominant frequency of brightness just below the nostrils. It shows breaths/min, the filtered waveform, individual peaks, the analyzed duration, tracking coverage, and the reasons for a review flag.

The saved nose regions in `research/nasal_regions.csv` initialize the 114 supplied recordings. A same-name upload uses that annotation only after matching its contents. On new uploads, MediaPipe checks the color frame and retries with inverted grayscale if face detection fails. To correct a marker or supply one when detection fails, open **Inspect or adjust the nose position**, click just below the nostrils and choose **Analyze marked region**.

FFmpeg samples presentation timestamps at 4 Hz. The estimator tracks the nose, filters its brightness from 0.10 to 0.50 Hz, trims 1.5 seconds at each end and finds the dominant frequency of a Hann-windowed spectrum. Detected peaks identify cycles in the plotted trace. The quality flag considers window length, tracking coverage, spectral concentration, consistency across halves and similarity to motion or cheek brightness. A candidate marked for review stays visible. Only a usable signal supplies a respiratory rate to the status panel.

For a recognized training recording, the app's ridge comparison uses a model fitted on the other participant groups. New recordings use the fit on all 74 development clips. The nine features are the peak-timing and spectral rates for each of the nasal and cheek-corrected signals, spectral rates from the first and second halves, tracking coverage, peak power fraction and correlation with a control signal. Missing-feature replacement and scaling are fitted within each training fold.

### Setup and reproducibility

The dashboard's **Breathing validation** table reads the last saved library run from `research/breathing_results.csv`. Coverage is the fraction of clips that passed the deployed quality checks. To compare against an independent timed count, use the recording and half-open interval prefilled in [the count worksheet](research/timed_breath_counts.csv). Count full breaths in that interval independently of the displayed waveform, or enter a documented count covering exactly that interval. Leave uncertain counts blank. The app converts counts to breaths/min using elapsed time. Only accepted estimates paired with a matching interval contribute to mean absolute error. Duplicate count entries are excluded pending reconciliation. The training comparison above the table uses provisional labels and includes candidate estimates.

The three reference photographs contain names, counts and pacer settings. Several suffixes on the last sheet correspond to November filenames, including 122, 318, 105 and 252. The sheets do not identify the start and end of a timed observation for these files or a confirmed December row mapping. A suffix alone cannot establish the comparison interval.

The checked-in ridge parameters support dashboard inference immediately. With the server running, use `.\venv\Scripts\python.exe extract_roi_debug.py "path/to/image.png" --prefix forehead_debug` to save the annotation and forehead mask.

To regenerate source features, retrain ridge, and export breathing estimates from all local recordings, run the following from the project root. The feature step processes every clip and can take several minutes.

```powershell
.\venv\Scripts\python.exe research/estimate_video_rates.py
.\venv\Scripts\python.exe research/compare_estimators.py
.\venv\Scripts\python.exe breathing.py --output research/breathing_results.csv
```

To retrain the waveform CNN from local videos after the feature step, run the following. The script compares held-out predictions and fits one final model to produce candidates for the 40 timestamped test clips. It writes [per-recording predictions](research/waveform_cnn_predictions.csv) and [CNN weights](models/breathing_waveform_cnn.npz).

```powershell
.\venv\Scripts\python.exe -m pip install "jax[cpu]==0.6.2"
.\venv\Scripts\python.exe research/train_waveform_cnn.py
```

**To reproduce Table 2 and its figure from a fresh clone**, run the commands below after installing the base requirements. This step reads the checked-in feature and prediction CSVs, so a teammate can verify the comparison without the raw recordings or CNN retraining. When independent timed counts are available, rerun the blend script and use `research/train_waveform_cnn.py --score-only` in the CNN environment to score matched CNN and ridge test predictions.

```powershell
.\venv\Scripts\python.exe -m pip install matplotlib
.\venv\Scripts\python.exe research/compare_breathing_blends.py
```

Both `POST /api/analyze/video` (multipart field `video`) and `POST /api/dataset/analyze/<id>` run the same estimator. Use recording IDs returned by `GET /api/dataset/videos` (for example `test/FLIR_20261214_024424.mp4`). Optional multipart fields `nose_x`, `nose_y` and `nose_radius` override the position and horizontal half-width on the displayed reference frame. Coordinates are fractions from 0 to 1 and half-width ranges from 0.015 to 0.15. The JSON contains the accepted `respiratory_rate_bpm`, the spectral `respiratory_rate.candidate_bpm`, `respiratory_rate.quality_reasons`, `rr_signal`, and the ridge comparison. Current training metrics are under `breathing` in `GET /api/model/metrics`. Earlier notebook experiments retain their own trainer in `rr_model.py`.

## Where to work in the code

| If you want to… | Start here |
|---|---|
| Follow an upload from the browser to the analysis endpoint | [Dashboard](index.html) and [Flask routes](app.py) |
| Inspect the forehead patch, native temperature reading or brightness simulation | [Forehead analysis](thermal_analysis.py) and [oral regression training](calibration_fit.py) |
| Change nose tracking, filtering, peak detection or quality checks | [Video estimator](breathing.py) and [signal processing](breathing_signal.py) |
| Inspect trained ridge weights or repeat the OLS, ridge and MLP comparison | [Ridge parameters](models/breathing_ridge.json) and [regression experiments](research/compare_estimators.py) |
| Change the waveform CNN or the way spectrum and ridge are combined | [CNN training](research/train_waveform_cnn.py) and [blend evaluation](research/compare_breathing_blends.py) |
| Verify which references contribute to test scores | [Count matching](breathing_validation.py) and [timed-count worksheet](research/timed_breath_counts.csv) |
| Trace earlier experiments and their limitations | [Research results](research/RESULTS.md) and [heart-rate feasibility](research/VIDEO_ONLY_RECOMMENDATION.md) |

Run the project tests with `.\venv\Scripts\python.exe -m pytest -q`.
