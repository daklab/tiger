# TIGER web app

A static, serverless version of the [TIGER Hugging Face app](https://huggingface.co/spaces/davidaknowles/tiger).
Model inference and the off-target search run in the browser, so sequences never leave the user's machine.

- `tiger.js`: port of `hugging_face/tiger.py` (input parsing and validation, one-hot encoding, calibration and scoring, run modes, output tables).
- `offtarget-worker.js`: Web Worker that scans one chunk of the reference transcriptome for sites with up to 3 substitutions.
- `app.js`, `index.html`: user interface. Inference uses [onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/) with the WebGPU backend, falling back to WebAssembly.
- `model/tiger.onnx`: the v2.0 Keras model converted to ONNX.
- `build_reference.py`: packs GENCODE v47 basic protein-coding and lncRNA transcripts into gzipped chunks under `reference/` (not committed; built during deployment).

## Rebuilding the model

```
pip install "tensorflow==2.15.*" tf2onnx "onnx==1.16.2"
python -m tf2onnx.convert --saved-model hugging_face/model --output web/model/tiger.onnx --opset 17
```

## Running locally

```
python web/build_reference.py --input_dir hugging_face/transcripts --output_dir web/reference
python -m http.server --directory web 8000
```

then open http://localhost:8000. The GitHub Actions workflow `.github/workflows/pages.yml` builds the reference chunks and deploys `web/` to GitHub Pages on each push to `main` that changes `web/`.
