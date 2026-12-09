# Real Time PWA licensing notice

Copyright (c) 2025-2026 BirdNET-Team

This file explains which license applies to which part of Real Time PWA, in this
repository and in the app as it is deployed. The license texts themselves
([LICENSE](LICENSE), [LICENSE-AGPL-3.0](LICENSE-AGPL-3.0), and the license files of
the models named below) are authoritative.

## Summary

- **Real Time PWA's own code is MIT.** Source code, scripts, styles, pages,
  translations and documentation written by BirdNET-Team and contributors are
  licensed under the [MIT License](LICENSE), unless the table below says otherwise.
- **The models are not part of this repository.** `scripts/fetch-models.mjs`
  downloads them at build time, from pinned sources, checked by SHA-256, and the
  build serves them with the app (`models/` on the deployed site). Each keeps its
  own license:
  - **BirdNET+ V3.0** (audio model, labels, common names): Apache License 2.0,
    with an acceptable use policy.
  - **BirdNET+ Geomodel V4.0**: Apache License 2.0, with an acceptable use policy.
  - **BirdBox 2.2 (Just-Bird)**: GNU Affero General Public License v3.0, in every format
    (see BirdBox's [licensing notice](https://github.com/birdnet-team/BirdBox/blob/main/NOTICE.md)).
- **The deployed app as a whole is subject to AGPL-3.0.** The app offers the
  BirdBox weights to every visitor and runs them in the browser (in ONNX Runtime
  Web) when BirdBox is switched on. The app together with the BirdBox weights must
  therefore comply with AGPL-3.0. In particular, if you modify that combined work
  and let users interact with it over a network, you must offer them its
  corresponding source code (AGPL-3.0, section 13). For this app, that is this
  repository, which the About page links to.
- **The MIT code can be reused on its own.** Files authored by BirdNET-Team and
  contributors can be copied and reused under MIT terms in projects that do not use
  the BirdBox weights.

Revisions of this repository before the switch to BirdNET+ V3.0 contained the
BirdNET V2.4 models. They are no longer part of the app, and this notice does not
cover them.

## License by path

| Path | License | Notes |
|---|---|---|
| Everything authored by BirdNET-Team and contributors not listed below (`public/`, `src/`, `scripts/`, `tests/`, `.github/`, configuration) | MIT | |
| Files in `public/js/birdbox/` and `public/js/birdnet/`, and `scripts/fetch-models.mjs`, ported from other BirdNET-Team projects | MIT | Each file says where it comes from: the [BirdNET website](https://github.com/birdnet-team/birdnet-website) (MIT), [BirdNET Live](https://github.com/birdnet-team/birdnet-live-app) (MIT) and BirdBox's demo (MIT). All Copyright (c) BirdNET-Team. Code only: none of them contains model weights. |
| `models/v3/` on the deployed site | Apache-2.0, with an acceptable use policy | BirdNET+ V3.0, BirdNET Live's build, from [birdnet-live-app](https://github.com/birdnet-team/birdnet-live-app) at the commit pinned in `scripts/fetch-models.mjs`. See its [`MODEL_LICENSE`](https://github.com/birdnet-team/birdnet-live-app/blob/main/MODEL_LICENSE) and [`ACCEPTABLE_USE.md`](https://github.com/birdnet-team/birdnet-live-app/blob/main/ACCEPTABLE_USE.md). The model is unchanged; `labels.json` and `names/` are its labels and common names, rearranged. |
| `models/geo/` on the deployed site | Apache-2.0, with an acceptable use policy | BirdNET+ Geomodel V4.0, from its [release v4.0](https://github.com/birdnet-team/geomodel/releases/tag/v4.0); see `LICENSE-MODELS.md` and `ACCEPTABLE_USE.md` there. The model is unchanged; `index.json` maps its outputs to the audio model's labels. |
| `models/birdbox/` on the deployed site | AGPL-3.0 | BirdBox 2.2 (Just-Bird, FP16, ONNX), from [BirdBox](https://github.com/birdnet-team/BirdBox) release v2.2.0, at the commit pinned in `scripts/fetch-models.mjs`, YOLO11 weights trained with Ultralytics. Changes: `scripts/fetch-models.mjs` takes the two graphs stored in the model out as two files (`*.spectrogram.onnx`, `*.detect.onnx`), with the weights unchanged. The license text is served next to them as `LICENSE-AGPL-3.0`. |
| `models/sample/BirdNET_soundscape_32kHz.flac` on the deployed site | MIT | Example soundscape `birdnet_analyzer/example/soundscape.wav` of [BirdNET-Analyzer](https://github.com/birdnet-team/BirdNET-Analyzer) (Copyright (c) 2024 birdnet-team, MIT License), resampled from 48 kHz to 32 kHz, as the BirdNET website ships it. |
| `public/js/colormaps.js` | ISC | The spectrogram's colormaps, as tables of colors taken from [d3-scale-chromatic](https://github.com/d3/d3-scale-chromatic) (Copyright 2010-2024 Mike Bostock, ISC License, stated in the file). |
| `vendor/` on the deployed site | Their own licenses | Copied from `node_modules` at build time: [Bootstrap](https://github.com/twbs/bootstrap) (MIT), [Bootstrap Icons](https://github.com/twbs/icons) (MIT), [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) (MIT). |
| Species photos | Each photo's own license | Not part of the app: loaded while the app runs from the BirdNET Species Metadata API (`birdnet.cornell.edu`), which crops and resizes them. Most are Creative Commons licensed (from iNaturalist and Wikimedia Commons), others © Macaulay Library. The app shows each photo's author, license and source under it, from the taxonomy of BirdNET Live (`models/v3/credits.json`). |
| The recording used by `tests/e2e/smoke.test.mjs` | Public domain | Not part of the repository: [Fringilla coelebs.ogg](https://commons.wikimedia.org/wiki/File:Fringilla_coelebs.ogg) by Oona Räisänen, downloaded by the test. |

## Third-party dependencies

The build and the tests use npm packages that are not part of this repository and
keep their own licenses (`package.json`): besides the ones in `vendor/` above,
notably Eleventy, Playwright and D3 (whose colormaps `tests/colormaps.test.mjs` checks
`public/js/colormaps.js` against).
