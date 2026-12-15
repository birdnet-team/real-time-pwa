<div align="center"><img width="300" alt="BirdNET+ logo" src="public/img/birdnet-logo-circle.png"></div>

# BirdBox-Live

> **Looking for BirdNET Live?** It is a separate project, the BirdNET app for Android, iOS and Windows: [birdnet-team/birdnet-live-app](https://github.com/birdnet-team/birdnet-live-app). This repository is **BirdBox Live**, a prototype that runs BirdBox with BirdNET in the web browser.

**BirdBox Live** is a Progressive Web App (PWA) that prototypes [BirdBox](https://github.com/birdnet-team/BirdBox) together with the two other models: **BirdNET+ V3.0** and the **BirdNET+ Geomodel V4.0**. While it listens to your device's microphone (requires microphone permission), BirdBox draws boxes around bird sounds on the live spectrogram, BirdNET+ V3.0 identifies the species and names the boxes, and the geomodel filters them by your location.

Key features:
*   **BirdBox**: Draws boxes around bird sounds on the live spectrogram and names them after what BirdNET detects (see [BirdBox](#birdbox)). It is on by default and can be switched off in the settings.
*   **Real-Time Identification**: Visualizes sound via a spectrogram and provides instant species predictions with BirdNET+ V3.0 (see [Detection](#detection)).
*   **Location-Aware**: Uses your device's geolocation (optional) and the geomodel to filter predictions for species likely to be found in your area.
*   **Runs on your device**: All processing happens locally, with all three models running in [ONNX Runtime Web](https://onnxruntime.ai/). No audio data is ever uploaded to a server (models and assets are downloaded once and stored locally).
*   **Offline Capable**: Once loaded, the app works without an internet connection.
*   **Cross-Platform**: Runs on desktop and mobile browsers (Chrome, Safari, Firefox, Edge).

⚠️ **Note**: This project is still in active development. Features and performance may vary across devices and browsers.

## Usage

You can access the live version of this project at: [https://birdnet-team.github.io/BirdBox-Live/](https://birdnet-team.github.io/BirdBox-Live/)

To install the PWA on your device, open the site in a compatible browser (e.g., Chrome, Edge, Firefox) and follow the prompts to add it to your home screen or desktop (choose "Install App" when prompted).

## Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/birdnet-team/BirdBox-Live.git
   cd BirdBox-Live
   ```

2. Build and run the site locally:
   ```bash
   npm install
   npm run serve
   ```
   The first `npm run serve` or `npm run build` downloads the models (about 92 MB, see [Models](#models)).
3. Open your browser and navigate to `http://localhost:8080/BirdBox-Live/` to view the site.

## Detection

The app detects species as [BirdNET Live](https://github.com/birdnet-team/birdnet-live-app) does in its live mode, with the same models and the same steps (`public/js/birdnet/`, ported from its `lib/features/inference/`):

- **BirdNET+ V3.0** (BirdNET Live's build, BirdNET+ V3.0 Global 10K FP16 BNL: 10,048 species of birds, amphibians, insects and mammals, plus 16 non-animal sound classes) analyses the last 3 s of audio, converted to 32 kHz, once per second. The **Inference Rate** setting (0.1-1 Hz) changes that; when the device cannot keep up, the rate is lowered automatically, by 0.3 Hz at a time, and the setting follows.
- Each window's scores go through **Sensitivity**, then are pooled with the windows of the last 10 s (log-mean-exp over up to 5 windows), lowered for labels known for false positives, and checked against the **Threshold** (35 % by default, BirdNET Live's). A species new to the list needs two windows that support it (or one at 98 %). The list shows the top 10, each with its best recent score.
- **BirdNET+ Geomodel V4.0** scores how often each species is encountered at your location in the current week (0.1 is a species on about 0.3 % of eBird checklists). With geolocation on, the list goes through BirdNET Live's adaptive location filter: an unlikely species needs a higher score, a common one a lower one, and from 99 % the audio alone decides. Explore lists the species the geomodel expects (from 3 % by default).
- Species names come in 30 languages (**Label Language**), from BirdNET Live's taxonomy.

BirdNET V3.0 runs single-threaded in a web worker: GitHub Pages cannot send the headers that multithreading needs. A window takes about 0.2 s in Chrome on a desktop and about 2 s in Firefox, where the rate settles at 0.4 Hz. The model takes about 500 MB of memory.

## BirdBox

With **Use BirdBox** switched on in the settings (it is on by default), the app draws boxes around bird sounds on the live spectrogram and names each box with a species. The main page always shows whether BirdBox is active, below the geolocation filter's state. It works like the BirdBox tab of the [BirdNET website demo](https://github.com/birdnet-team/birdnet-website) while it records, and most of the code in `public/js/birdbox/` is ported from there:

- [BirdBox](https://github.com/birdnet-team/BirdBox)'s Just-Bird model finds the boxes. It runs as a stream on the microphone's audio, converted to 32 kHz: each 3 s window is detected once, as soon as the audio reaches its end, so boxes appear about 1.5 s behind the sound. Boxes drawn dashed may still change with the next windows.
- BirdNET V3.0 (the same model, in the same worker as the detection) scores every box from the box's own audio: its time span (at least 1 s), with everything outside its frequency band, and the parts that smaller boxes inside it cover, replaced by background noise. A box is named after its best label, among its five best scores, that has been on the detection list since listening started; other boxes stay unnamed. Any label names boxes, not only birds: a box around a frog, a voice or music says so. So the **Threshold** and the location filter decide which labels can name boxes, and a box stays unnamed only when BirdNET hears none of them in it. The website instead takes the species from the boxes themselves.
- The settings have a **BirdBox** section, below **Spectrogram**, with two of the website's sliders: **Box Confidence Threshold** (from which confidence BirdBox draws a box, 15 % by default) and **Phrase Gap** (calls in one frequency band closer than this become one box, 0.05 s by default). The defaults are BirdBox's and the website's. Changes apply at once, also to the boxes already drawn; while BirdBox is off, the section is greyed out.

BirdBox runs with ONNX Runtime Web in a web worker of its own, started when BirdBox is switched on; its model (about 19 MB) is downloaded with the others. Audio and boxes are kept for the last two minutes only, so memory does not grow while the app listens.

## Models

The models are too large for this repository. `npm run build` and `npm run serve` first run `npm run fetch-models` (`scripts/fetch-models.mjs`), which downloads them from pinned commits of [BirdNET Live](https://github.com/birdnet-team/birdnet-live-app) and BirdBox and from the [geomodel's](https://github.com/birdnet-team/geomodel) release, checks their SHA-256, extracts BirdBox's two streaming graphs, and writes everything to `_models/` (gitignored). Eleventy publishes it as `/models/`. From BirdNET Live comes BirdNET+ V3.0 (65 MB), with its labels, the common names and photo credits of its taxonomy and its score multipliers for labels known for false positives; from the geomodel's release v4.0 comes BirdNET+ Geomodel V4.0 (INT8, 9.4 MB), whose 17,612 species include all of BirdNET's, joined by BirdNET ID; from BirdBox comes Just-Bird (20 MB), from its release v2.2.0, whose graph computes the spectrogram in two stages of matrix products. The settings list each model with its version, source (commit or release) and SHA-256. The script also fetches the BirdNET website's sample soundscape (BirdNET-Analyzer's example recording at 32 kHz, 2.1 MB) for the settings' developer option, which plays it, or any audio file, instead of the microphone. The audio model is the same file as in `BirdNET+_V3.0_Global_10K_BNL.zip` in the BirdNET+ V3.0 release on Zenodo (version 3.0.1, [record 24362980](https://zenodo.org/records/24362980)), the newest V3.0 release. To update a model, change the commit (or release) and the hashes in the script.

The app downloads the models once, checks them, and keeps them in the browser (`js/birdbox/model-store.js`), so it also works offline. The Live page loads BirdNET V3.0, the geomodel and BirdBox's model one after the other, showing the megabytes of each (about 94 MB in all), and can record once all three are there. The geomodel and BirdBox come along even while their switches are off, so switching them on later is instant and also works offline; BirdBox's worker, and its memory, only start when it is switched on.

## Checks

Pull requests to `main` need the CI workflow (`.github/workflows/ci.yaml`) to pass. Besides the build, it runs:

- `node scripts/check-site.mjs` (after `npm run build`): every language file has the same keys, and every key the pages use exists; every script, stylesheet and language file of the build is on the service worker's precache list, so the app works offline; and a change to the app's files raises `APP_VERSION` in `public/sw.js`.
- `npm run test:e2e` (after `npm run build`; once `npx playwright install chromium`): a smoke test in headless Chromium. A recorded chaffinch plays as the microphone; the test checks that the Live page detects it, that Explore lists the species of the location, and that both work offline after one visit. Any page or console error fails it. The recording, [Fringilla coelebs.ogg](https://commons.wikimedia.org/wiki/File:Fringilla_coelebs.ogg) by Oona Räisänen, is in the public domain; it is downloaded once and checked by SHA-256.

## License

BirdBox Live's own source code is licensed under the [MIT License](LICENSE).

The models are not part of this repository: `scripts/fetch-models.mjs` downloads them at build time, and the deployed app serves them. Each keeps its own license:

- **BirdNET+ V3.0** (BirdNET Live's build): the model weights and labels are licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) and come with an acceptable use policy ([`MODEL_LICENSE`](https://github.com/birdnet-team/birdnet-live-app/blob/main/MODEL_LICENSE) and [`ACCEPTABLE_USE.md`](https://github.com/birdnet-team/birdnet-live-app/blob/main/ACCEPTABLE_USE.md) in the BirdNET Live repository).
- **BirdNET+ Geomodel V4.0** (its release v4.0): the model weights and labels are licensed under the Apache License 2.0 and come with an acceptable use policy (`LICENSE-MODELS.md` and `ACCEPTABLE_USE.md` in [the release](https://github.com/birdnet-team/geomodel/releases/tag/v4.0)).
- **BirdBox**: the model weights are licensed under the [GNU Affero General Public License v3.0](LICENSE-AGPL-3.0), in every format; see BirdBox's [licensing notice](https://github.com/birdnet-team/BirdBox/blob/main/NOTICE.md).

Because the app offers the BirdBox weights to its users and runs them, the deployed app as a whole is subject to the AGPL-3.0:

- **Running or deploying the app with the BirdBox weights** has to comply with the AGPL-3.0. If you modify it and let users interact with it over a network, you must offer them its source code.
- **Reusing the app's own code** on its own, in a project that does not use the BirdBox weights, is possible under the MIT terms.

See [NOTICE.md](NOTICE.md) for the full breakdown, including the sample soundscape and the libraries in `vendor/`.

## Citation

Feel free to use BirdNET for your acoustic analyses and research. If you do, please cite as:

```bibtex
@article{kahl2021birdnet,
  title={BirdNET: A deep learning solution for avian diversity monitoring},
  author={Kahl, Stefan and Wood, Connor M and Eibl, Maximilian and Klinck, Holger},
  journal={Ecological Informatics},
  volume={61},
  pages={101236},
  year={2021},
  publisher={Elsevier}
}
```

## Funding

Our work in the K. Lisa Yang Center for Conservation Bioacoustics is made possible by the generosity of K. Lisa Yang to advance innovative conservation technologies to inspire and inform the conservation of wildlife and habitats.

The development of BirdNET is supported by the German Federal Ministry of Research, Technology and Space (FKZ 01|S22072), the German Federal Ministry for the Environment, Climate Action, Nature Conservation and Nuclear Safety (FKZ 67KI31040E), the German Federal Ministry of Economic Affairs and Energy (FKZ 16KN095550), the Deutsche Bundesstiftung Umwelt (project 39263/01) and the European Social Fund.

## Partners

BirdNET is a joint effort of partners from academia and industry.
Without these partnerships, this project would not have been possible.
Thank you!

![Our partners](https://tuc.cloud/index.php/s/KSdWfX5CnSRpRgQ/download/box_logos.png)
