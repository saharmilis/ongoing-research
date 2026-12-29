# Private Hugging Face Dataset Video Viewer

This project aims to build a webpage where authorized viewers can browse and play videos from a private Hugging Face dataset. Viewers will be able to review individual clips in the browser without downloading the full dataset.

## How it will work

1. The web app will check that the viewer is allowed to access the video library.
2. A server will use a read-only Hugging Face token scoped to the dataset to load the video list. The page will show available details, such as filenames and dataset splits.
3. When a viewer selects a clip, the server will check access to that clip and stream it to the browser. The Hugging Face token will stay on the server.

The first version will focus on a browsable video list and playback with standard browser controls. The dataset and hosting setup will determine how the app locates video files and how viewers sign in.
