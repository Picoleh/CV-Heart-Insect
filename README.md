# CV-Heart-Insect: Heartbeat Analyzer

A desktop tool that estimates the **heart rate, beat count and contraction/relaxation timing of insects** from video, using only classical computer vision and signal processing. No machine learning and no labeled training data are required.

Developed as an undergraduate research project (PIBIC scholarship) at Unesp, Bauru. The full report is included in this repository: [`RelatorioIC_LucasPicoli.pdf`](RelatorioIC_LucasPicoli.pdf).

## Motivation

Insect hearts (the *dorsal vessel*) are useful models for studying cardiac physiology and development, but extracting data from recordings is usually slow and repetitive when done by hand. Machine learning approaches would need large labeled datasets, which do not exist for the species used here (*Gromphadorhina portentosa*, the Madagascar hissing cockroach). This project takes a simpler, interpretable route: track a region of the heart in the video, turn its brightness into a time series, and detect the heartbeats as peaks in that signal.

## How it works

1. **Input.** You pick a video and set the analysis options in a Tkinter GUI.
2. **Region of interest (ROI).** The frame at the chosen start time is displayed and you draw a rectangle over the heart. The ROI should sit so that its borders are close to the bright areas outside the heart: each contraction changes how much of that bright tissue enters the box.
3. **Tracking.** The ROI is followed through the video with OpenCV's MIL tracker, so it stays on the heart if the animal or camera moves slightly.
4. **Signal extraction.** Each frame is converted to grayscale and the mean intensity inside the ROI is stored, producing one value per frame.
5. **Beat detection.** Peaks and valleys of the intensity curve are found with `scipy.signal.find_peaks` (prominence of `0.7`). Each peak is one heartbeat.
6. **Metrics.** From the peaks and valleys the app computes overall BPM, BPM and beat count per time window, and the contraction and relaxation time of every beat (time between a peak and its neighboring valleys).
7. **Report.** Results are saved as a PDF with charts, plus CSV files for further analysis.

## Features

- Interactive ROI selection and automatic ROI tracking
- Live preview of the video and the ROI while processing (can be hidden)
- Progress bar during analysis
- Configurable analysis window: start time, optional end time, and time step for the per-window statistics
- Time values in seconds or minutes
- PDF report and CSV exports

## Requirements

- Python 3
- Tkinter (included with most Python installers; on Debian/Ubuntu install it with `sudo apt install python3-tk`)
- Python packages:

```bash
pip install opencv-python numpy matplotlib scipy pandas
```

`cv2.TrackerMIL_create` is used for tracking, so you need an OpenCV version where the MIL tracker is part of the main module (4.5.1 or newer).

## Usage

```bash
python Application.py
```

| Option | Description |
| --- | --- |
| **Select video file** | Video to analyze. The test videos used in the research are not included in this repository. |
| **Time dimension** | Toggles between *Seconds* and *Minutes*. Applies to the start, end and time step fields. |
| **Video display** | *Show Video* / *Hide Video*: shows or hides the live preview windows during processing. |
| **Video orientation** | *Horizontal* / *Vertical*: chooses which pair of ROI edges the red bars in the live preview are drawn on (top/bottom or left/right). It only affects the preview, not the measurements. |
| **Analysis time step** | Window size used for the per-window BPM and beat count charts. Required. |
| **Start Analysis** | Time at which the ROI frame is taken and the analysis begins. Required. |
| **End Analysis** | Time at which the analysis stops. Optional; defaults to the end of the video. |

Values in the three text fields must be whole numbers.

### Output

Files are written to the directory the app is launched from.

| File | Contents |
| --- | --- |
| `<video name>.pdf` | Report with five pages: mean ROI intensity with detected peaks and valleys, BPM per time window, heartbeats per time window, contraction vs. relaxation time per beat, and a summary (file name, FPS, frame count, BPM, mean and maximum ROI intensity, date). |
| `frames.csv` | Mean ROI intensity for every analyzed frame. |
| `intervalos.csv` | BPM and number of heartbeats for each time window. |
| `subidaDescida.csv` | Rising (contraction) and falling (relaxation) time for each detected beat. |

In the contraction/relaxation chart, relaxation times are stored as negative values (peak minus the following valley), so contraction appears above the axis and relaxation below it.

For reference, a 30-second clip recorded at 20 FPS produced a summary of 74 BPM in the report.

## Project structure

```
.
├── Application.py                # Tkinter GUI, ROI selection, tracker setup and main flow
├── mainNew.py                    # Frame loop, intensity extraction, peak detection, PDF/CSV generation
└── RelatorioIC_LucasPicoli.pdf   # Research report
```

## Building a standalone executable

The project can be packaged with PyInstaller:

```bash
pip install pyinstaller
pyinstaller --noconsole --onefile Application.py
```

## Limitations

- The ROI is selected manually, which can introduce variation between analyses of the same video.
- Detection quality depends on video sharpness, contrast of the heart region and how well the ROI is placed. Low contrast, camera instability or noise can create oscillations that are not heartbeats.
- Peak prominence is fixed in the code (`0.7`) and may need tuning for videos with a different brightness range.
- Developed and tested on videos of the heart region of *Gromphadorhina portentosa*; other species or setups have not been validated.

Possible next steps explored in the report include automatic or semi-automatic ROI selection to improve reproducibility.

## Acknowledgments

- Research advisor: Prof. José Remo Ferreira Brega
- Test videos provided by researchers at the Universidade Estadual de Campinas (Unicamp)

## Author

**Lucas Trevizan Pícoli**: [GitHub](https://github.com/Picoleh)
