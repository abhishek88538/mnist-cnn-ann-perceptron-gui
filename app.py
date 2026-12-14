from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageFilter, ImageOps

# ==============================================================================
# STEP 1: Page configuration & cached model loading
# ==============================================================================
st.set_page_config(
    page_title="MNIST digit classifier",
    page_icon=":material/draw:",
    layout="wide",
)

try:
    import tensorflow as tf
except ModuleNotFoundError:
    st.error(
        f"`tensorflow` is not installed in the Python environment running Streamlit (`{sys.executable}`).\n\n"
        "Run the app with the Python interpreter that has your dependencies installed:\n"
        "```bash\n"
        "python -m pip install -r requirements.txt\n"
        "python -m streamlit run app.py\n"
        "```",
        icon=":material/error:",
    )
    st.stop()

BASE_DIR = Path(__file__).parent
MODEL_FILES = {
    "Perceptron": BASE_DIR / "perceptron.keras",
    "ANN": BASE_DIR / "ann.keras",
    "CNN": BASE_DIR / "cnn.keras",
}


@st.cache_resource(show_spinner="Loading Keras models...")
def load_models() -> dict[str, tf.keras.Model]:
    """Load Perceptron, ANN, and CNN models once and cache them across reruns."""
    loaded = {}
    for name, path in MODEL_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing model file: {path}")
        loaded[name] = tf.keras.models.load_model(path)
    return loaded


# ==============================================================================
# STEP 2: Custom HTML5 drawing canvas (Streamlit Custom Component v2)
# ==============================================================================
_CANVAS_HTML = """
<div class="canvas-wrapper">
  <canvas id="pad" width="280" height="280"></canvas>
  <div class="controls">
    <button id="clear-btn" type="button">Clear canvas</button>
    <span id="hint">Draw a digit (0–9)</span>
  </div>
</div>
"""

_CANVAS_CSS = """
.canvas-wrapper {
  display: inline-flex;
  flex-direction: column;
  gap: 0.6rem;
  font-family: var(--st-font, sans-serif);
}

#pad {
  width: 280px;
  height: 280px;
  border: 2px solid var(--st-border-color, #444);
  border-radius: var(--st-base-radius, 8px);
  background: #000000;
  cursor: crosshair;
  touch-action: none;
  display: block;
}

.controls {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
}

#clear-btn {
  padding: 0.4rem 0.85rem;
  border: 1px solid var(--st-border-color, #555);
  border-radius: var(--st-button-radius, 6px);
  background: var(--st-secondary-background-color, #f0f2f6);
  color: var(--st-text-color, #262730);
  font-size: 0.875rem;
  font-weight: 500;
  cursor: pointer;
}

#clear-btn:hover {
  border-color: var(--st-primary-color, #ff4b4b);
}

#hint {
  font-size: 0.8rem;
  color: var(--st-text-color, #666);
  opacity: 0.75;
}
"""

_CANVAS_JS = """
export default function (component) {
  const { data, parentElement, setStateValue } = component;
  const canvas = parentElement.querySelector("#pad");
  const clearBtn = parentElement.querySelector("#clear-btn");
  if (!canvas || !clearBtn) return;

  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const resetCanvas = () => {
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  };

  if (!canvas.dataset.initialized) {
    resetCanvas();
    canvas.dataset.initialized = "1";
  }

  let drawing = false;
  let lastX = 0;
  let lastY = 0;

  const getPos = (e) => {
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) * canvas.width) / rect.width,
      y: ((e.clientY - rect.top) * canvas.height) / rect.height,
    };
  };

  const strokeWidth = Number(data?.stroke_width ?? 18);

  canvas.onpointerdown = (e) => {
    e.preventDefault();
    canvas.setPointerCapture(e.pointerId);
    const pos = getPos(e);
    drawing = true;
    lastX = pos.x;
    lastY = pos.y;

    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, strokeWidth / 2, 0, Math.PI * 2);
    ctx.fill();
  };

  canvas.onpointermove = (e) => {
    if (!drawing) return;
    const pos = getPos(e);
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = strokeWidth;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(lastX, lastY);
    ctx.lineTo(pos.x, pos.y);
    ctx.stroke();
    lastX = pos.x;
    lastY = pos.y;
  };

  const finishStroke = () => {
    if (!drawing) return;
    drawing = false;
    setStateValue("image_data", canvas.toDataURL("image/png"));
  };

  canvas.onpointerup = finishStroke;
  canvas.onpointercancel = finishStroke;

  clearBtn.onclick = () => {
    resetCanvas();
    setStateValue("image_data", "");
  };
}
"""

_DIGIT_CANVAS = st.components.v2.component(
    "digit_canvas",
    html=_CANVAS_HTML,
    css=_CANVAS_CSS,
    js=_CANVAS_JS,
)


def digit_canvas(stroke_width: int = 18, key: str = "digit_pad") -> str:
    """Render the interactive 280x280 drawing pad and return a PNG data URL."""
    result = _DIGIT_CANVAS(
        key=key,
        data={"stroke_width": stroke_width},
        default={"image_data": ""},
        on_image_data_change=lambda: None,
    )
    return getattr(result, "image_data", "") or ""


# ==============================================================================
# STEP 3: Image decoding & MNIST preprocessing (28x28 normalized to [0, 1])
# ==============================================================================
def decode_data_url(data_url: str) -> Image.Image | None:
    """Convert a base64 'data:image/png;base64,...' string into a PIL Image."""
    if not data_url or "," not in data_url:
        return None
    _, encoded = data_url.split(",", 1)
    raw_bytes = base64.b64decode(encoded)
    return Image.open(io.BytesIO(raw_bytes))


def _otsu_threshold(arr: np.ndarray) -> float:
    """Compute Otsu's threshold for a uint8 grayscale image using NumPy."""
    hist, _ = np.histogram(arr.ravel(), bins=256, range=(0, 256))
    total = arr.size
    if total == 0:
        return 0.0
    sum_total = float(np.dot(np.arange(256), hist))
    sum_bg = 0.0
    weight_bg = 0
    max_var = -1.0
    best_thresh = 0.0

    for t in range(256):
        weight_bg += int(hist[t])
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += float(t * hist[t])
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        between_var = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if between_var > max_var:
            max_var = between_var
            best_thresh = float(t)
    return best_thresh


def preprocess_for_mnist(
    image: Image.Image,
    *,
    color_mode: str = "Auto",
    center_digit: bool = True,
) -> tuple[np.ndarray, bool]:
    """Convert any PIL image into a (28, 28) float32 array scaled to [0, 1]."""
    image = ImageOps.exif_transpose(image)

    # Composite transparent images without erasing either dark or light digits
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        rgba_arr = np.asarray(rgba, dtype=np.uint8)
        alpha = rgba_arr[:, :, 3]
        opaque_mask = alpha > 128
        if opaque_mask.any():
            rgb_mean = float(rgba_arr[opaque_mask, :3].mean())
            if color_mode == "Light on dark":
                bg_color = (0, 0, 0, 255)
            elif color_mode == "Dark on light":
                bg_color = (255, 255, 255, 255)
            else:
                bg_color = (0, 0, 0, 255) if rgb_mean > 127.0 else (255, 255, 255, 255)
        else:
            bg_color = (0, 0, 0, 255)
        background = Image.new("RGBA", rgba.size, bg_color)
        image = Image.alpha_composite(background, rgba)

    gray = image.convert("L")
    raw_arr = np.asarray(gray, dtype=np.uint8)

    # Decide whether to invert so the digit is bright on a dark background
    border = np.concatenate(
        [raw_arr[0, :], raw_arr[-1, :], raw_arr[:, 0], raw_arr[:, -1]]
    )
    border_median = float(np.median(border)) if border.size else 0.0
    if color_mode == "Dark on light":
        should_invert = True
    elif color_mode == "Light on dark":
        should_invert = False
    else:
        should_invert = border_median > 127.0

    if should_invert:
        gray = ImageOps.invert(gray)
        raw_arr = np.asarray(gray, dtype=np.uint8)

    # Remove uneven background without wiping out digits that touch the image border
    border = np.concatenate(
        [raw_arr[0, :], raw_arr[-1, :], raw_arr[:, 0], raw_arr[:, -1]]
    )
    bg_level = float(np.percentile(border, 30)) if border.size else 0.0
    cleaned = np.clip(raw_arr.astype(np.float32) - bg_level, 0.0, 255.0)
    peak = float(cleaned.max())
    if peak < 15.0:
        return np.zeros((28, 28), dtype=np.float32), True

    cleaned_u8 = np.clip((cleaned / peak) * 255.0, 0.0, 255.0).astype(np.uint8)
    if min(cleaned_u8.shape) >= 60:
        cleaned_u8 = np.asarray(
            Image.fromarray(cleaned_u8, mode="L").filter(ImageFilter.MedianFilter(size=3)),
            dtype=np.uint8,
        )
    otsu_t = _otsu_threshold(cleaned_u8)
    noise_floor = max(35.0, otsu_t * 0.65)
    cleaned_u8 = np.where(cleaned_u8 >= noise_floor, cleaned_u8, 0).astype(np.uint8)

    if cleaned_u8.max() < 20:
        return np.zeros((28, 28), dtype=np.float32), True

    if center_digit:
        coords = np.argwhere(cleaned_u8 > 20)
        if coords.size == 0:
            return np.zeros((28, 28), dtype=np.float32), True

        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1
        cropped = Image.fromarray(cleaned_u8[y0:y1, x0:x1], mode="L")

        # Thicken thin strokes on large uploaded images so they don't vanish at 20x20
        w, h = cropped.size
        max_dim = max(w, h)
        if max_dim >= 80:
            filter_size = 5 if max_dim >= 220 else 3
            cropped = cropped.filter(ImageFilter.MaxFilter(size=filter_size))

        scale = 20.0 / max_dim
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

        canvas = Image.new("L", (28, 28), 0)
        paste_x = (28 - new_w) // 2
        paste_y = (28 - new_h) // 2
        canvas.paste(resized, (paste_x, paste_y))

        # Shift by center of mass inside the 28x28 frame (standard MNIST centering)
        arr_28 = np.asarray(canvas, dtype=np.float32)
        mass = float(arr_28.sum())
        if mass > 0:
            ys, xs = np.indices((28, 28))
            cy = float((ys * arr_28).sum() / mass)
            cx = float((xs * arr_28).sum() / mass)
            shift_y = int(round(13.5 - cy))
            shift_x = int(round(13.5 - cx))
            shifted = Image.new("L", (28, 28), 0)
            shifted.paste(canvas, (shift_x, shift_y))
            arr_28 = np.asarray(shifted, dtype=np.float32)

        final_max = float(arr_28.max())
        final_arr = (arr_28 / final_max) if final_max > 0 else arr_28
    else:
        resized = Image.fromarray(cleaned_u8, mode="L").resize(
            (28, 28), Image.Resampling.LANCZOS
        )
        arr_28 = np.asarray(resized, dtype=np.float32)
        final_max = float(arr_28.max())
        final_arr = (arr_28 / final_max) if final_max > 0 else arr_28

    is_blank = bool(final_arr.max() < 0.05)
    return final_arr.astype(np.float32), is_blank


# ==============================================================================
# STEP 4: Prediction helper (handles Perceptron, ANN, and CNN input shapes)
# ==============================================================================
def run_predictions(
    models: dict[str, tf.keras.Model],
    img_28x28: np.ndarray,
    selected_models: list[str],
) -> dict[str, np.ndarray]:
    """Run inference for the selected models and return 10-class probabilities."""
    results: dict[str, np.ndarray] = {}
    for name in selected_models:
        model = models[name]
        if name == "CNN":
            model_input = img_28x28.reshape(1, 28, 28, 1)
        else:
            model_input = img_28x28.reshape(1, 28, 28)

        probs = model.predict(model_input, verbose=0)[0]
        results[name] = probs
    return results


# ==============================================================================
# STEP 5: Main Streamlit UI
# ==============================================================================
st.title("MNIST handwritten digit classifier", anchor=False)
st.caption(
    "Draw a digit or upload an image to compare your trained Perceptron, ANN, and CNN models."
)

try:
    models = load_models()
except FileNotFoundError as exc:
    st.error(str(exc), icon=":material/error:")
    st.stop()

with st.sidebar:
    st.subheader("Model settings", anchor=False)
    selected_models = st.pills(
        "Models to run",
        options=list(models.keys()),
        default=list(models.keys()),
        selection_mode="multi",
    )
    center_digit = st.checkbox(
        "Auto-center digit (MNIST style)",
        value=True,
        help="Crops and centers the digit in a 20×20 box inside the 28×28 frame for better accuracy.",
    )

left_col, right_col = st.columns([1, 1.4], gap="large")

raw_image: Image.Image | None = None
color_mode = "Light on dark"

with left_col:
    with st.container(border=True):
        st.subheader("1. Input digit", anchor=False)
        input_mode = (
            st.segmented_control(
                "Input source",
                options=["Draw digit", "Upload image"],
                default="Draw digit",
                label_visibility="collapsed",
            )
            or "Draw digit"
        )

        if input_mode == "Draw digit":
            stroke_width = st.slider(
                "Brush thickness",
                min_value=10,
                max_value=32,
                value=18,
                step=2,
            )
            data_url = digit_canvas(stroke_width=stroke_width, key="mnist_pad")
            raw_image = decode_data_url(data_url)
        else:
            uploaded = st.file_uploader(
                "Upload a handwritten digit image",
                type=["png", "jpg", "jpeg", "webp"],
            )
            color_mode = (
                st.segmented_control(
                    "Image background",
                    options=["Auto", "Dark on light", "Light on dark"],
                    default="Auto",
                )
                or "Auto"
            )
            if uploaded is not None:
                raw_image = ImageOps.exif_transpose(Image.open(uploaded))
                st.image(raw_image, caption="Uploaded image", width=220)

    if raw_image is not None:
        img_28x28, is_blank = preprocess_for_mnist(
            raw_image,
            color_mode=color_mode,
            center_digit=center_digit,
        )
    else:
        img_28x28 = np.zeros((28, 28), dtype=np.float32)
        is_blank = True

    with st.container(border=True):
        st.subheader("2. Model input preview (28×28)", anchor=False)
        preview = Image.fromarray((img_28x28 * 255).astype(np.uint8), mode="L").resize(
            (140, 140), Image.Resampling.NEAREST
        )
        st.image(
            preview,
            caption="Preprocessed grayscale image fed into the models",
            width=140,
        )

with right_col:
    with st.container(border=True):
        st.subheader("3. Predictions & confidence", anchor=False)

        if not selected_models:
            st.warning(
                "Select at least one model in the sidebar to see predictions.",
                icon=":material/info:",
            )
        elif is_blank:
            st.info(
                "Draw a digit on the canvas or upload an image on the left to classify it.",
                icon=":material/draw:",
            )
        else:
            preds = run_predictions(models, img_28x28, selected_models)

            metric_cols = st.columns(len(preds))
            for col, (name, probs) in zip(metric_cols, preds.items()):
                pred_digit = int(np.argmax(probs))
                confidence = float(probs[pred_digit] * 100.0)
                col.metric(
                    label=name,
                    value=f"Digit {pred_digit}",
                    delta=f"{confidence:.1f}% confidence",
                    border=True,
                )

            st.divider()
            st.markdown("**Class probabilities (0–9)**")
            prob_df = pd.DataFrame(
                {name: probs * 100.0 for name, probs in preds.items()},
                index=[str(d) for d in range(10)],
            )
            prob_df.index.name = "Digit"
            st.bar_chart(prob_df, y_label="Confidence (%)")

