# Can You Fool My AI?

A small in-browser image-recognition experiment. Train a tiny model to recognize three everyday objects (a **pen**, **bottle**, and **notebook**), then test it to see when it gets things right and when it gets fooled.

**Live demo:** https://dheerajspatil.github.io/can-you-fool-my-ai/

## What it shows

- **Training examples matter.** The model only learns from the examples you give it. More varied angles and distances make it more reliable.
- **New conditions can confuse it.** Different lighting or backgrounds can change the model's prediction, even for the same object.
- **Testing reveals the truth.** Checking the model on fresh, tricky cases shows what it actually learned.

## How it works

- Runs entirely in the browser (no images leave your device).
- Uses [TensorFlow.js](https://www.tensorflow.org/js) with [MobileNet](https://github.com/tensorflow/tfjs-models/tree/master/mobilenet) as a feature extractor and a KNN classifier you train from your own examples.
- The model is loaded from a CDN on first run, so an internet connection is needed the first time.

## Run it locally

Camera access requires a local server (browsers block camera on `file://` pages).

```bash
# from the project folder
python -m http.server 8765 --bind 127.0.0.1
```

Then open <http://127.0.0.1:8765/index.html>.

You can also open `index.html` directly, but in that case use the image upload option instead of the camera.

## How to use

1. **Train** — Start the camera (or upload an image), hold up an object, and click "Add example" for that class. Add at least 5 examples per object (15 total), then click "Train my model".
2. **Test** — Show an object and click "Predict once" or turn on "Live prediction" to see the guess and confidence.
3. **Check** — Mark each prediction as right or wrong in the test log to track where the model succeeds and where it gets fooled.

## Try to fool it

- Train on a plain background, then test on a busy one.
- Change the lighting or shadows.
- Move the object closer/farther or tilt it to a new angle.
- Try a different pen, bottle, or notebook than the one you trained with.

## Project files

- `index.html` — page structure
- `style.css` — styles
- `app.js` — training and prediction logic
