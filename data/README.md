# Data

The Waymo data is **not** stored in this repository (it is large and its licence does not allow sharing it).

## Get one file

1. Go to https://waymo.com/open and sign in with a Google account.
2. Accept the Waymo Open Dataset licence (non-commercial use).
3. Open the Perception dataset **v2.0.x** (modular) bucket and go to `training/camera_image`. Each `.parquet` file is one 20-second driving segment.
4. Download **one** file (the full dataset is about 2.3 TB, do not download all of it). Use the download button in the Cloud console, or the Google Cloud CLI:

   ```
   gcloud auth login
   gsutil cp gs://<BUCKET>/training/camera_image/<FILE>.parquet data/waymo/camera_image/
   ```

   Copy the exact `<BUCKET>` and `<FILE>` names from the console page.
5. Set `WAYMO_PARQUET` in the notebook (Section 2) to the file path.

Our run used one segment file:
`training_camera_image_1005081002024129653_5313_150_5333_150.parquet`
