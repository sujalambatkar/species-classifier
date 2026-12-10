# Species Classifier

A two-tab web app that lets school students train an image classifier and test it.

1. **Training:** pick pictures (at least 10 each for at least 2 animals) and start teaching.
2. **Testing:** use the webcam, upload a picture or click a sample.

## Run

Needs [uv](https://docs.astral.sh/uv/). From the project folder:

```
uv run app.py
```

Then open http://127.0.0.1:7860. The first training run downloads the MobileNetV2 base weights (about 9 MB).

## Notes

- Set up for Apple Silicon Macs and Windows. Only tested on a Mac.
- All users of one running app share a single trained model.
- `train.py` and `test.py` are the original command-line scripts; `SpeciesClassifier.keras` is used by `test.py`.
