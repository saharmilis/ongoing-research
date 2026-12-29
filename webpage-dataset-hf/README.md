# Private Hugging Face Dataset Video Viewer

This project aims to build a webpage where authorized viewers can browse and play videos from a private Hugging Face dataset. Viewers will be able to review individual clips in the browser without downloading the full dataset.

## Milestone 1 — Public dataset viewer (complete)

The browser-only prototype displays a live transcript sample from each of three games and can export all 80 records as JSON. It requires no API key or application server. [Public dataset](https://huggingface.co/datasets/sahar-millis-runi/old-games-transcript)

1. Open the HTML file in Chrome or serve it from a static host. [index.html](index.html)
2. Choose a **Game** to display its first record and metadata.
3. Select **Download dataset (JSON)** to save `old-games-transcript.json` with all three configurations. [Source CSVs](https://huggingface.co/datasets/sahar-millis-runi/old-games-transcript/tree/main/data)

The page calls the Hugging Face Dataset Viewer API with JavaScript `fetch()` and `credentials: "omit"`. It loads the game list from `/splits` and uses `/rows` for the preview and paginated export. [Splits API](https://huggingface.co/docs/dataset-viewer/splits) · [Rows API](https://huggingface.co/docs/dataset-viewer/rows)

## Milestone 2 — Private video playback (planned)

The private dataset inspector accepts a dataset ID at runtime and lists available repository metadata and files after sign-in. File links open on Hugging Face. [private.html](private.html)

1. Serve the page over HTTPS or on localhost and copy the redirect URL shown on the page.
2. Register a public Hugging Face OAuth app with that exact redirect URL. The app uses Authorization Code with PKCE and requests the `read-repos` scope. [OAuth settings](https://huggingface.co/settings/applications/new) · [Hugging Face OAuth documentation](https://huggingface.co/docs/hub/oauth#public-oauth-apps-no-secret)
3. Enter the dataset ID in `owner/dataset` format and the app's public client ID. Sign in with an account that has access to the dataset. The page keeps the OAuth transaction in session storage until the callback and uses the access token only in memory for signed-in requests.

For the private dataset tested, both the Hub metadata endpoint and Dataset Viewer returned HTTP 401 anonymously. With authorized access, Hub metadata and the file list were available, while Dataset Viewer returned HTTP 501. The page checks for configurations declared in the dataset card when the Viewer is unavailable. Viewer support for private datasets depends on the repository owner's plan. [Dataset Viewer authentication and eligibility](https://huggingface.co/docs/dataset-viewer/quick_start#private-and-gated-datasets)

In-page video playback still needs an authorized media delivery path. A public page can’t keep a shared Hugging Face token secret.

A backend would handle three steps.

1. The web app will check that the viewer is allowed to access the video library.
2. A server will use a read-only Hugging Face token scoped to the dataset to load the video list. The page will show available details, such as filenames and dataset splits.
3. When a viewer selects a clip, the server will check access to that clip and stream it to the browser. The Hugging Face token will stay on the server.

The first video version will focus on a browsable list and playback with standard browser controls. The dataset and hosting setup will determine how the app locates video files and how viewers sign in.
