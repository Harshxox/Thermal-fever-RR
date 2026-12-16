# Thermal Vital Sign Analyzer

The local Flask dashboard measures forehead surface temperature from camera temperature maps and estimates breathing rate from thermal video. Open [Thermal Lab](http://127.0.0.1:5051/), select a recording or upload a file, then analyze it. **Run sample** analyzes a supplied FLIR clip.

Each upload selects one file. A still image produces a forehead result only. Breathing rate and its waveform appear when you analyze a video.

To populate the recording library after cloning, place the local training MP4s in `video/traning/` and the test MP4s in `video/test/`. Git excludes the raw recording folder.

## Forehead measurement

For the supplied videos, `research/forehead_regions.csv` records the reviewed center of a small patch of exposed forehead at 1.9 seconds. Two clips have blank positions because the reference frame was washed out. The tracker compares the surrounding facial texture across five sample frames. Weak or ambiguous matches are discarded. A video needs a majority of its samples to report a median. New files use facial landmarks with an agreement check. Click the reference image or enter the forehead coordinates to correct a position.

For 8-bit display images and color videos, **Simulated forehead temperature** reproduces the reference repository’s brightness calculation on this project's forehead patch. Given its mean grayscale intensity `g`, the simulated forehead value is `31 + 7 × g / 255`. The simulated oral value uses the slope and intercept in `calibration_params.json`. Videos average the per-frame simulations when forehead tracking passes. The API returns both in `temperature_simulation`. The assumed display scale has no calibration for the supplied recordings, so the person's actual temperature is unknown. [Reference implementation](https://github.com/Sharbin33/-contactless-vital-sign-measurement/blob/0cecba0e65c693388bd427598b6b16a52aeb9ca4/thermal_analysis.py)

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

The ridge regression comparison uses nine signal features and alpha 10. Training labels come from `video/traning/`; the 40 timestamped test clips have no assigned target. For a recognized training recording, the app predicts with a model fitted on the other participants. New recordings use the fit on all 74 training clips. The 29 participant groups are inferred from names. Across the training set, mean absolute difference from the filename count or pacing target was 1.83 breaths/min for the nasal spectrum and 2.03 for participant-held-out ridge. These are exploratory reference comparisons.

### Setup and reproducibility

The dashboard's **Breathing validation** table reads the last saved library run from `research/breathing_results.csv`. Coverage is the fraction of clips that passed the deployed quality checks. To compare against an independent timed count, use the recording and half-open interval prefilled in [the count worksheet](research/timed_breath_counts.csv). Count full breaths in that interval independently of the displayed waveform, or enter a documented count covering exactly that interval. Leave uncertain counts blank. The app converts counts to breaths/min using elapsed time. Only accepted estimates paired with a matching interval contribute to mean absolute error. Duplicate count entries are excluded pending reconciliation. The training comparison above the table uses provisional labels and includes candidate estimates.

The three reference photographs contain names, counts and pacer settings. Several suffixes on the last sheet correspond to November filenames, including 122, 318, 105 and 252. The sheets do not identify the start and end of a timed observation for these files or a confirmed December row mapping. A suffix alone cannot establish the comparison interval.

Install the Python requirements and make the FFmpeg command available on PATH. Offline feature extraction also uses ffprobe. The checked-in model parameters support inference immediately.

`requests` supports the debug image exporter and `ucimlrepo` supports refitting the oral regression. With the server running, use `python extract_roi_debug.py "path/to/image.png" --prefix forehead_debug` to save the annotation and the forehead mask.

```powershell
.\venv\Scripts\python.exe app.py
```

To regenerate source features, retrain ridge, and export breathing estimates from all local recordings, run the following from the project root. The feature step processes every clip and can take several minutes.

```powershell
.\venv\Scripts\python.exe research/estimate_video_rates.py
.\venv\Scripts\python.exe research/compare_estimators.py
.\venv\Scripts\python.exe breathing.py --output research/breathing_results.csv
```

Both `POST /api/analyze/video` (multipart field `video`) and `POST /api/dataset/analyze/<id>` run the same estimator. Use recording IDs returned by `GET /api/dataset/videos` (for example `test/FLIR_20261214_024424.mp4`). Optional multipart fields `nose_x`, `nose_y` and `nose_radius` override the position and horizontal half-width on the displayed reference frame. Coordinates are fractions from 0 to 1 and half-width ranges from 0.015 to 0.15. The JSON contains the accepted `respiratory_rate_bpm`, the spectral `respiratory_rate.candidate_bpm`, `respiratory_rate.quality_reasons`, `rr_signal`, and the ridge comparison. Current training metrics are under `breathing` in `GET /api/model/metrics`. Earlier notebook experiments retain their own trainer in `rr_model.py`.

## Setup & Running

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Start the API:**
```bash
python app.py
```

3. **Open the Dashboard:**
Open http://127.0.0.1:5051/ in your browser.
