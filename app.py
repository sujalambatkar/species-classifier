"""Species Classifier: a two-tab app for students.

Step 1 (Training tab): pick example pictures and teach the computer to recognise them.
Step 2 (Testing tab):  show the computer a photo and see what it thinks it is.

Run with:  uv run app.py
"""

import html
import json
import math
import queue
import random
import threading
from pathlib import Path
from urllib.parse import quote

import gradio as gr
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset"
TRAINED_MODEL = ROOT / "TrainedModel.keras"        # written by the Training tab
TRAINED_CLASSES = ROOT / "TrainedModel.json"       # which animals that model was taught

# Folder name in ./dataset -> name shown to students.
ANIMALS = {
    "cats": "Cat",
    "dogs": "Dog",
    "elephants": "Elephant",
    "human": "Person",
    "Peacock": "Peacock",
    "pigs": "Pig",
}
CLASSES = list(ANIMALS)

# Sample photos for the Testing tab, one per animal.
SAMPLES = [
    "cats/cat.1.jpg",
    "dogs/dog.102.jpg",
    "elephants/images (10).jpg",
    "human/1 (1).jpg",
    "Peacock/download (10).jpg",
    "pigs/Pigs (1).jpg",
]

# Training settings, fixed so students don't need to choose them.
MIN_PICTURES = 10        # fewest pictures a student can pick for one animal
MIN_EPOCHS = 5
MIN_STEPS = 60           # small picture sets are repeated more often, so they still get enough practice
MAX_EPOCHS = 30
TEST_PICTURES = 30       # pictures per animal used to score the model
LEARNING_RATE = 0.001
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


# Keep card text black: the cards have light backgrounds, even when the browser is in dark mode.
CSS = """
.card, .card * { color: #000 !important; }
.animal { border: 1px solid var(--border-color-primary); border-radius: 12px; margin-bottom: 10px; padding: 12px; }
.animal summary { cursor: pointer; font-size: 1.2em; font-weight: bold; }
.animal button { margin: 10px 8px 10px 0; padding: 6px 14px; border-radius: 8px; cursor: pointer;
                 border: 1px solid var(--border-color-primary); background: var(--button-secondary-background-fill); }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(110px, 1fr)); gap: 8px;
        max-height: 340px; overflow-y: auto; }
.grid label { position: relative; cursor: pointer; display: block; }
.grid input { position: absolute; opacity: 0; }
.grid img { width: 100%; height: 100px; object-fit: cover; border-radius: 8px; border: 4px solid transparent;
            box-sizing: border-box; }
.grid input:checked + img { border-color: #10b981; }
.grid input:checked ~ span { display: block; }
.grid input:focus-visible + img { outline: 3px solid #6366f1; }
.grid span { display: none; position: absolute; top: 6px; right: 6px; background: #10b981; color: white;
             border-radius: 50%; width: 24px; height: 24px; line-height: 24px; text-align: center; }
"""


# ---------------------------------------------------------------- Training


def list_pictures(name):
    folder = DATA_DIR / name
    if not folder.is_dir():
        return []
    return sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTS)


# Run in the browser: remember which pictures are ticked and show the count for each animal.
UPDATE_COUNT = (
    "const box=this.closest('.animal');"
    "box.querySelector('.count').textContent=box.querySelectorAll('input:checked').length;"
)


def tick_button(label, test):
    js = f"const box=this.closest('.animal');box.querySelectorAll('input').forEach((c,i)=>c.checked={test});"
    code = "{" + js + "}{" + UPDATE_COUNT + "}"  # separate blocks, as both declare `box`
    return f'<button type="button" onclick="{html.escape(code)}">{label}</button>'


def picture_picker():
    sections = []
    for name, label in ANIMALS.items():
        thumbs = "".join(
            f'<label><input type="checkbox" class="pick" value="{html.escape(name + "/" + f.name)}" '
            f'onchange="{html.escape(UPDATE_COUNT)}">'
            f'<img loading="lazy" alt="{html.escape(name)}" src="/gradio_api/file={quote(str(f))}">'
            "<span>✓</span></label>"
            for f in list_pictures(name)
        )
        sections.append(
            f'<details class="animal"><summary>{label} — <span class="count">0</span> picked</summary>'
            + tick_button("Pick 20", "i<20")
            + tick_button("Pick all", "true")
            + tick_button("Clear", "false")
            + f'<div class="grid">{thumbs}</div></details>'
        )
    return "".join(sections)


# Run in the browser when the button is pressed: send the ticked pictures to Python.
READ_PICKS = "(x) => JSON.stringify([...document.querySelectorAll('input.pick:checked')].map(e => e.value))"


def split_pictures(picked):
    """Turns the ticked pictures into a training table and a testing table."""
    picked = set(picked)
    train_rows, test_rows, classes = [], [], []
    rng = random.Random(0)
    for name in CLASSES:
        files = list_pictures(name)
        # Only accept pictures that really exist in the dataset.
        chosen = [f for f in files if f"{name}/{f.name}" in picked]
        if not chosen:
            continue
        if len(chosen) < MIN_PICTURES:
            raise gr.Error(f"Pick at least {MIN_PICTURES} pictures for {ANIMALS[name]} (you picked {len(chosen)}).")
        # Score the model on pictures the student did not pick, so it has never seen them.
        unseen = [f for f in files if f not in chosen]
        rng.shuffle(chosen)
        if len(unseen) >= 5:
            test = rng.sample(unseen, min(TEST_PICTURES, len(unseen)))
        else:  # (almost) everything was picked, so keep 20% back for the test
            cut = max(1, len(chosen) // 5)
            test, chosen = chosen[:cut], chosen[cut:]
        classes.append(name)
        train_rows += [(str(f), name) for f in chosen]
        test_rows += [(str(f), name) for f in test]
    if len(classes) < 2:
        raise gr.Error("Pick pictures for at least 2 animals, so the computer has something to tell apart!")
    columns = ["path", "animal"]
    return classes, pd.DataFrame(train_rows, columns=columns), pd.DataFrame(test_rows, columns=columns)


def make_generators(classes, train_table, test_table):
    common = dict(
        x_col="path",
        y_col="animal",
        target_size=IMAGE_SIZE,
        class_mode="categorical",
        classes=classes,
        batch_size=BATCH_SIZE,
    )
    # Training images are randomly altered (rotated, zoomed, flipped...) so the model generalises better.
    augmented = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        zoom_range=0.15,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    plain = ImageDataGenerator(rescale=1.0 / 255)
    train_gen = augmented.flow_from_dataframe(train_table, shuffle=True, **common)
    test_gen = plain.flow_from_dataframe(test_table, shuffle=False, **common)
    return train_gen, test_gen


def build_model(num_classes):
    # Transfer learning: reuse MobileNetV2 (already trained on ImageNet) and train only a new final layer.
    base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(*IMAGE_SIZE, 3))
    base.trainable = False
    x = GlobalAveragePooling2D()(base.output)
    outputs = Dense(num_classes, activation="softmax")(x)
    model = Model(inputs=base.input, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


class ProgressCallback(tf.keras.callbacks.Callback):
    """Sends training progress from the training thread to the web page."""

    def __init__(self, events):
        super().__init__()
        self.events = events

    def on_train_batch_end(self, batch, logs=None):
        self.events.put(("batch", None))

    def on_epoch_end(self, epoch, logs=None):
        self.events.put(("epoch", dict(logs or {})))


def progress_card(percent, message, color="#a5b4fc"):
    return f"""
<div class="card" style="padding:18px;border-radius:14px;background:#f8fafc;border:1px solid #e2e8f0">
  <div style="font-size:1.2em;margin-bottom:10px">{message}</div>
  <div style="height:26px;border-radius:13px;background:#e2e8f0;overflow:hidden">
    <div style="height:100%;width:{percent}%;background:{color};transition:width .3s;
                font-weight:bold;text-align:right;padding-right:10px;line-height:26px">
      {percent}%
    </div>
  </div>
</div>"""


def result_card(accuracy, classes, count):
    names = ", ".join(ANIMALS[c] for c in classes)
    out_of_10 = round(accuracy * 10)
    return f"""
<div class="card" style="padding:22px;border-radius:14px;background:#ecfdf5;border:2px solid #10b981;text-align:center">
  <div style="font-size:1.5em;font-weight:bold;margin:6px 0">Your model is ready!</div>
  <div style="font-size:1.1em">It learned from {count} pictures to recognise: {html.escape(names)}</div>
  <div style="font-size:1.1em;margin-top:10px">
    We tested it on pictures it had <b>never seen before</b>,
    and it got about <b>{out_of_10} out of 10</b> right ({accuracy:.0%}).
  </div>
  <div style="font-size:1.1em;margin-top:14px">Now go to the <b>2. Testing</b> tab to try it out!</div>
</div>"""


_training_lock = threading.Lock()


def train(picks):
    classes, train_table, test_table = split_pictures(json.loads(picks or "[]"))
    if not _training_lock.acquire(blocking=False):
        raise gr.Error("Someone is already training a model. Please wait a moment and try again.")
    try:
        yield progress_card(0, "Getting the pictures ready…")
        train_gen, val_gen = make_generators(classes, train_table, test_table)
        epochs = min(MAX_EPOCHS, max(MIN_EPOCHS, math.ceil(MIN_STEPS / len(train_gen))))
        model = build_model(len(classes))

        events = queue.Queue()

        def run():
            try:
                model.fit(
                    train_gen,
                    epochs=epochs,
                    validation_data=val_gen,
                    callbacks=[ProgressCallback(events)],
                    verbose=0,
                )
                model.save(TRAINED_MODEL)
                TRAINED_CLASSES.write_text(json.dumps({"classes": classes}))
                events.put(("done", None))
            except Exception as exc:  # report the failure on the page instead of hanging
                events.put(("error", exc))

        threading.Thread(target=run, daemon=True).start()

        total = epochs * len(train_gen)
        done = 0
        accuracy = 0.0
        while True:
            kind, payload = events.get()
            if kind == "batch":
                done += 1
                percent = min(99, round(done / total * 100))
                yield progress_card(percent, "The computer is looking at the pictures and learning…")
            elif kind == "epoch":
                accuracy = payload.get("val_accuracy", 0.0)
            elif kind == "error":
                raise gr.Error(f"Something went wrong while training: {payload}")
            elif kind == "done":
                break

        yield result_card(accuracy, classes, len(train_table))
    finally:
        _training_lock.release()


# ---------------------------------------------------------------- Testing


_model_cache = {}


def get_model():
    """Returns (model, list of animal folder names it predicts)."""
    if not TRAINED_MODEL.exists():
        raise gr.Error("You haven't trained a model yet. Go to the 1. Training tab first!")
    mtime = TRAINED_MODEL.stat().st_mtime
    if _model_cache.get("mtime") != mtime:  # reload after a new training run
        _model_cache.update(
            mtime=mtime,
            model=load_model(TRAINED_MODEL, compile=False),  # the optimizer is not needed to predict
            classes=json.loads(TRAINED_CLASSES.read_text())["classes"],
        )
    return _model_cache["model"], _model_cache["classes"]


def predict(image):
    if image is None:
        return None
    model, classes = get_model()
    # Same preparation as training: RGB, 224x224, pixel values scaled to 0-1.
    image = image.convert("RGB").resize(IMAGE_SIZE, Image.NEAREST)
    x = np.asarray(image, dtype=np.float32)[np.newaxis] / 255.0
    probs = model.predict(x, verbose=0)[0]
    return {ANIMALS[name]: float(p) for name, p in zip(classes, probs)}


# ---------------------------------------------------------------- Page


# Lets the browser load the dataset pictures for the picker.
gr.set_static_paths(paths=[DATA_DIR])

with gr.Blocks(title="Species Classifier", css=CSS) as demo:
    gr.Markdown(
        "# Teach a Computer to Recognise Animals!\n"
        "First **teach** the computer in the Training tab, then **test** it in the Testing tab."
    )

    with gr.Tab("1. Training"):
        gr.Markdown(
            "### Step 1: Teach the computer\n"
            f"Open an animal and click the pictures you want the computer to learn from. "
            f"Pick at least **{MIN_PICTURES} pictures** for at least **2 animals**, then press the button.\n\n"
            "*Does the computer do better when you give it more pictures?*"
        )
        gr.HTML(picture_picker())
        picks = gr.Textbox(visible=False)
        train_btn = gr.Button("Start teaching!", variant="primary", size="lg")
        status = gr.HTML()
        train_btn.click(train, inputs=picks, outputs=status, js=READ_PICKS)

    with gr.Tab("2. Testing"):
        gr.Markdown(
            "### Step 2: Test your model\n"
            "Take a photo with the webcam, upload a picture, or click a sample below. "
            "What does the computer think it is?\n\n"
            "*Try showing it an animal you didn't teach it. What happens?*"
        )
        with gr.Row():
            image_in = gr.Image(sources=["webcam", "upload"], type="pil", label="Your picture")
            result = gr.Label(num_top_classes=3, label="The computer thinks it's a…")
        gr.Examples([str(DATA_DIR / s) for s in SAMPLES], inputs=image_in, label="Sample pictures")
        image_in.change(predict, inputs=image_in, outputs=result)


if __name__ == "__main__":
    demo.launch()
