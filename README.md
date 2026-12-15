# Lane Detection on the Waymo Open Dataset using YOLOP

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![ONNX Runtime](https://img.shields.io/badge/inference-ONNX%20Runtime-green)
![OpenCV](https://img.shields.io/badge/vision-OpenCV-orange)
![Runs on CPU](https://img.shields.io/badge/runs%20on-CPU%20only-lightgrey)

A lane detection demo that takes front-camera frames from the **Waymo Open Dataset**, finds the lane with the pre-trained **YOLOP** network, and draws the lane in green together with two numbers: the **curve radius** of the road and the **center offset** of the car. No model training is needed, and everything runs on a normal laptop CPU.

![Results on Waymo frames](docs/images/results_grid.png)

## Highlights

- **Pre-trained YOLOP** (ONNX) finds lane lines, drivable area and vehicles in one pass. No training, no GPU.
- **Lane geometry from scratch**: bird's-eye view, sliding windows, polynomial fit, curve radius and center offset.
- **Classical baseline** (colour + edge filters) on the same geometry code, for a fair comparison.
- **Reads Waymo v2.0 parquet files** with PyArrow. No TensorFlow or Waymo toolkit needed.
- **One notebook** with simple explanations for every step. Saves result images, CSV tables and a demo video.

## How it works

![Pipeline stages](docs/images/pipeline_stages.png)

1. **Read frame**: take a front-camera JPEG from the Waymo `camera_image` parquet file.
2. **Resize**: shrink to 640 x 640 and pad with grey so the shape is not stretched.
3. **YOLOP**: gives a lane-line mask, a drivable-area mask and vehicle boxes.
4. **Bird's-eye view**: a perspective transform turns a trapezoid of road into a top view, so lanes look parallel.
5. **Sliding windows + curve fit**: find the left and right lines and fit `x = A*y^2 + B*y + C` to each.
6. **Numbers**: compute the curve radius `R = (1 + (2Ay + B)^2)^1.5 / |2A|` and the center offset (lane center vs car center).
7. **Draw**: paint the lane green, add vehicle boxes and the two text values.

**Curve radius** tells how sharp the bend is (a straight road gives a very large radius). **Center offset** tells how far the car is from the middle of its lane, in cm (positive means the car is to the right of the lane center).

### YOLOP output on a Waymo frame

![YOLOP raw output](docs/images/yolop_raw_output.png)

Red = lane lines, green = drivable area, orange boxes = vehicles.

## Results

Tested on one Waymo segment (30 front-camera frames, every 2nd frame, about 6 seconds of driving) on a Microsoft Surface Pro 7+ (CPU only, 15.8 GB RAM, Windows 11, Python 3.13).

| Metric | Value |
|---|---|
| Frames processed | 30 |
| Lane detected in | 100 % of frames |
| Mean center offset | 11.69 cm |
| Mean absolute center offset | 14.25 cm |
| Median curve radius | 2095.4 m |
| Average vehicles per frame | 7.67 |
| Average time per frame | 350.9 ms (about 2.85 FPS) |

### YOLOP vs classical method (same frames, same geometry code)

| Metric | YOLOP | Classical |
|---|---|---|
| Lane detected in (% of frames) | 100.0 | 93.3 |
| Mean absolute center offset (cm) | 14.25 | 124.17 |
| Average time per frame (ms) | 350.9 | 127.4 |

![YOLOP vs classical](docs/images/yolop_vs_classical.png)

![Per-frame metrics](docs/images/metrics_plots.png)

**How to read this:** the public Waymo perception images have no simple lane-line labels, so we cannot compute lane IoU or accuracy on Waymo. We compare the two methods by how often they find a lane, how plausible the center offset is (a car driving in its lane should stay near the lane center, so a very large average offset points to wrong lines being picked), and speed. The classical method is faster but less reliable on this road. YOLOP's published accuracy on its own training benchmark (BDD100K) is in the table below.

| YOLOP on BDD100K (Wu et al., 2022) | Value |
|---|---|
| Vehicle recall / mAP50 | 89.2 % / 76.5 % |
| Drivable area mIoU | 91.5 % |
| Lane line accuracy / IoU | 70.5 % / 26.2 % |
| Speed | 41 FPS on NVIDIA TITAN XP, 23 FPS on Jetson TX2 |

These are numbers from the YOLOP paper, not measured on Waymo.

## Getting started

### 1. Install

```bash
git clone https://github.com/<your-username>/lane-detection-waymo-yolop.git
cd lane-detection-waymo-yolop
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

### 2. Get one Waymo file

Register at [waymo.com/open](https://waymo.com/open), accept the licence, and download **one** file from the Perception dataset v2.0.x `training/camera_image` folder. Put it in `data/waymo/camera_image/`. See [data/README.md](data/README.md).

### 3. Run the notebook

Open `notebooks/Lane_Detection_Waymo_YOLOP.ipynb` in VS Code or Jupyter, choose your Python kernel, and edit Section 2:

```python
INPUT_MODE    = "waymo_parquet"      # or "folder" / "video"
WAYMO_PARQUET = "data/waymo/camera_image/your_file.parquet"
MAX_FRAMES    = 30
```

Run all cells. The YOLOP model (about 36 MB) downloads automatically the first time. Results are saved in `outputs/`: result images, `results_grid.png`, CSV tables and `lane_demo.mp4`.

No Waymo file? Set `INPUT_MODE = "folder"` and put any road images in a `sample_images/` folder.

## Repository structure

```
lane-detection-waymo-yolop/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── Lane_Detection_Waymo_YOLOP.ipynb   # the full project, with outputs
├── docs/images/                           # figures used in this README
├── results/                               # result tables from our run (CSV)
└── data/
    └── README.md                          # how to get the Waymo data (data not included)
```

## Tech stack

Python, Jupyter (VS Code), ONNX Runtime, OpenCV, NumPy, Pandas, PyArrow, Matplotlib.

## Limitations

- YOLOP was trained on BDD100K, not on Waymo, so there is a domain gap.
- No lane ground truth for Waymo images, so we report detection rate, offset plausibility and speed instead of lane IoU.
- Curve radius and center offset are estimates: they assume a 3.7 m lane, about 30 m of visible road, a flat road, a fixed road trapezoid and a centered camera. The Waymo camera calibration is not used.
- On straight roads the radius is huge and noisy.
- CPU speed is about 3 frames per second, not real time.

## Future work

- Use the Waymo camera calibration for real-world distances.
- Fine-tune the lane head on lane-labelled data, or try lane-specific models such as CLRNet, LaneATT and Ultra Fast Lane Detection.
- Label a few dozen Waymo frames by hand to measure lane IoU and F1.
- Track lanes over time (Kalman filter) and handle multiple lanes and lane changes.
- Run in real time on a GPU or embedded device.

## Team

Team No. 8, Dept. of Information Technology, Kakatiya Institute of Technology & Science, Warangal. Supervisor: Sri A. Bhaskar.

Salman, Sofiyan, Sandeep, Sathvika, Shiva, Sai Krishna.

## References

1. D. Wu et al., "YOLOP: You only look once for panoptic driving perception," *Mach. Intell. Res.*, vol. 19, no. 6, pp. 550-562, 2022.
2. P. Sun et al., "Scalability in perception for autonomous driving: Waymo Open Dataset," in *Proc. IEEE/CVF CVPR*, 2020, pp. 2446-2454.
3. F. Yu et al., "BDD100K: A diverse driving dataset for heterogeneous multitask learning," in *Proc. IEEE/CVF CVPR*, 2020, pp. 2636-2645.
4. YOLOP code and weights: https://github.com/hustvl/YOLOP

## License and data notice

The code in this repository is released under the MIT License (see `LICENSE`). The **Waymo Open Dataset is not included** and is governed by the [Waymo Dataset License Agreement](https://waymo.com/open/terms); you must register and accept it yourself. The YOLOP model and its weights belong to their authors and have their own license.
