import base64
import hashlib
import html
import io
import json
import tempfile
import threading
from pathlib import Path
from streamlit_option_menu import option_menu
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, ImageOps

HERE = Path(__file__).parent
st.set_page_config(page_title="PalmDx AI", page_icon="🌴", layout="centered")


class TFLiteModel:
    def __init__(self, filename):
        path = HERE / filename
        if not path.exists():
            raise FileNotFoundError(f"Put {filename} in the same folder as app.py")
        self.it = Interpreter(model_path=str(path), num_threads=2)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.shape = tuple(int(d) for d in self.inp["shape"])
        self.lock = threading.Lock()  # one interpreter is shared by all sessions

    def run(self, x):
        with self.lock:
            self.it.set_tensor(self.inp["index"], np.ascontiguousarray(x, dtype=np.float32))
            self.it.invoke()
            return self.it.get_tensor(self.out["index"]).reshape(-1).copy()


class GanodermaModel(TFLiteModel):
    """Needs five normalised views; returns logits."""

    tflite = "ganoderma_dynamic.tflite"
    card_file = "ganoderma_card.json"
    fallback_card = None  # used only if the card file is missing

    def __init__(self):
        super().__init__(self.tflite)
        card_path = HERE / self.card_file
        if card_path.exists():
            card = json.loads(card_path.read_text(encoding="utf-8"))
        elif self.fallback_card:
            card = self.fallback_card
        else:
            raise FileNotFoundError(f"Put {self.card_file} in the same folder as app.py")
        self.pre = card["preprocess"]
        self.threshold = card["threshold"]

    def score(self, image):
        base, size = self.pre["base_size"], self.pre["img_size"]
        crop = int(round(base * self.pre["crop_frac"]))
        image = image.resize((base, base), Image.BICUBIC)
        boxes = [(0, 0, base, base), (0, 0, crop, crop), (base - crop, 0, base, crop),
                 (0, base - crop, crop, base), (base - crop, base - crop, base, base)]
        views = np.stack([np.asarray(image.crop(b).resize((size, size), Image.BICUBIC),
                                     dtype=np.float32) / 255.0 for b in boxes])
        mean = np.array(self.pre["mean"], dtype=np.float32)
        std = np.array(self.pre["std"], dtype=np.float32)
        x = ((views - mean) / std).transpose(0, 3, 1, 2)  # (5, 3, H, W)
        if x.shape != self.shape:
            x = x.transpose(0, 2, 3, 1)
        logits = self.run(x)
        e = np.exp(logits - logits.max())
        return float(e[1] / e.sum())


class GanodermaCloseUpModel(GanodermaModel):
    """Roboflow-trained Ganoderma model: same five-view input, different weights and cut-off."""

    tflite = "ganoderma_roboflow_dynamic.tflite"
    card_file = "ganoderma_roboflow_card.json"  # a copy of the model_card.json saved with the model
    # values saved with this model; only used if the card file is not next to app.py
    fallback_card = {"threshold": 0.24,
                     "preprocess": {"base_size": 320, "img_size": 224, "crop_frac": 0.6,
                                    "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}}


class LeafModel(TFLiteModel):
    """Preprocessing is inside the model; returns probabilities."""

    threshold = 0.5

    def __init__(self):
        super().__init__("leaf_disease.tflite")

    def score(self, image):
        channels_last = self.shape[-1] == 3
        height, width = self.shape[1:3] if channels_last else self.shape[2:4]
        x = np.asarray(image.resize((width, height), Image.BICUBIC), dtype=np.float32)[None]
        if not channels_last:
            x = x.transpose(0, 3, 1, 2)
        return float(self.run(x)[1])


# model name -> (model class, upload hint, condition it checks for)
CHECKS = {
    "Leaf disease": (LeafModel, "Upload leaf images: one cropped leaf per picture", "Leaf disease"),
    "Ganoderma · drone crown": (GanodermaModel, "Upload square drone images: one palm crown per picture", "Ganoderma"),
    "Ganoderma · close-up": (GanodermaCloseUpModel, "Upload close-up photos: one suspected area per picture", "Ganoderma"),
}
# the Diagnosis menu lists the groups; a group with several models also gets a model switch
GROUPS = {"Leaf disease": ["Leaf disease"], "Ganoderma": ["Ganoderma · drone crown", "Ganoderma · close-up"]}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@500&family=Poppins:wght@700&display=swap');
:root {
    --glass: rgba(255,255,255,.08);
    --edge: rgba(255,255,255,.18);
    --shadow: 0 8px 32px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.14);
    --blur: blur(18px) saturate(150%);
}
.stApp, .stApp p, .stApp label, .stApp li, .stApp button { font-family: 'Inter', sans-serif; }
/* coloured light behind the glass, so the blur has something to show */
.stApp {
    background:
        radial-gradient(circle at 12% 18%, rgba(34,197,94,.45), transparent 38%),
        radial-gradient(circle at 88% 30%, rgba(20,184,166,.38), transparent 40%),
        radial-gradient(circle at 25% 85%, rgba(245,158,11,.22), transparent 36%),
        radial-gradient(circle at 80% 90%, rgba(132,204,22,.25), transparent 35%),
        #07130F;
    background-attachment: fixed;
    color: #ECFDF5;
}
[data-testid="stHeader"] { background: rgba(7,19,15,.35); backdrop-filter: var(--blur); -webkit-backdrop-filter: var(--blur); }
.stApp h1, .stApp h2, .stApp h3 { font-family: 'Inter', sans-serif; color: #A7F3D0; }
.stApp p, .stApp li, .stApp label, .stApp table, .stApp th, .stApp td { color: #ECFDF5; }

/* shared glass surface */
[data-testid="stMainBlockContainer"], .brand, .card, [data-testid="stTable"],
[data-testid="stAlert"], [data-testid="stImage"] img, iframe[title*="option_menu"] {
    background: var(--glass);
    border: 1px solid var(--edge);
    border-radius: 16px;
    box-shadow: var(--shadow);
    backdrop-filter: var(--blur);
    -webkit-backdrop-filter: var(--blur);
}
[data-testid="stMainBlockContainer"] { background: rgba(255,255,255,.04); border-radius: 24px; margin-top: 3.5rem; padding: 2rem 1.5rem; }
.brand { text-align: center; padding: 16px; margin-bottom: 14px; }
[data-testid="stTable"] { padding: 8px 12px; overflow-x: auto; }
[data-testid="stImage"] img { padding: 4px; }

.logo { font: 700 2rem 'Poppins', sans-serif; line-height: 1.2; }
.tag { font: 500 .75rem 'JetBrains Mono', monospace; color: #5EEAD4; }
.stButton button, [data-testid="stFileUploaderDropzone"] button, [data-testid="stButtonGroup"] button {
    background: var(--glass); color: #ECFDF5; border: 1px solid var(--edge); border-radius: 12px; font-weight: 600;
    backdrop-filter: var(--blur); -webkit-backdrop-filter: var(--blur);
}
.stButton button { background: rgba(34,197,94,.35); }
.stButton button:hover, [data-testid="stFileUploaderDropzone"] button:hover, [data-testid="stButtonGroup"] button:hover {
    background: rgba(15,118,110,.65); color: #FFFFFF; border-color: #5EEAD4;
}
[data-testid="stButtonGroup"] button { min-width: 64px; min-height: 44px; font-size: 1.4rem; }
[data-testid="stButtonGroup"] button[kind$="Active"] { background: rgba(34,197,94,.55); border-color: #86EFAC; }
.stButton button p, [data-testid="stButtonGroup"] button p { color: inherit; }
[data-testid="stFileUploaderDropzone"] { background: var(--glass); border: 2px dashed rgba(94,234,212,.55); border-radius: 16px; backdrop-filter: var(--blur); }
[data-testid="stFileUploaderDropzone"] * , [data-testid="stFileUploaderFile"] * { color: #ECFDF5; }
[data-testid="stButtonGroup"] div:has(> button) { gap: 16px; }
.card { padding: 16px 18px; margin-bottom: 10px; border-left: 6px solid #22C55E; }
.card.sick { border-left-color: #F59E0B; }
.verdict { font-size: 1.35rem; font-weight: 700; margin: 2px 0 10px; overflow-wrap: anywhere; color: #FFFFFF; }
.row { display: flex; justify-content: space-between; font: 500 .8rem 'JetBrains Mono', monospace; color: #ECFDF5; }
.track { height: 10px; background: rgba(255,255,255,.14); border-radius: 99px; overflow: hidden; margin: 3px 0 10px; }
.fill { height: 100%; border-radius: 99px; }
:root { --radius: clamp(12px, 2.5vw, 18px); --pad: clamp(.75rem, 3vw, 2rem); --blur: blur(clamp(10px, 2vw, 18px)) saturate(150%); }
[data-testid="stMainBlockContainer"] { width: min(96%, 960px); max-width: 960px; padding: var(--pad); border-radius: calc(var(--radius) + 6px); }
.brand, .card, [data-testid="stTable"], [data-testid="stAlert"], iframe[title*="option_menu"] { border-radius: var(--radius); }
.brand { padding: var(--pad); }
.card { padding: clamp(12px, 3vw, 20px); }
.logo { font-size: clamp(1.5rem, 6vw, 2.4rem); }
.tag { font-size: clamp(.6rem, 2.4vw, .8rem); }
.verdict { font-size: clamp(1.05rem, 4vw, 1.4rem); }
.stApp h2 { font-size: clamp(1.4rem, 5vw, 2.1rem); }
[data-testid="stImage"] img { max-width: 100%; height: auto; }
@media (max-width: 640px) {
    [data-testid="stMainBlockContainer"] { width: 100%; margin-top: 3rem; }
    .stButton button { width: 100%; }
}
</style>
"""


@st.cache_resource
def load_model(name):
    return CHECKS[name][0]()


def bar(label, value, colour):
    percent = min(max(value, 0.0), 1.0) * 100
    return (f'<div class="row"><span>{label}</span><span>{percent:.1f}%</span></div>'
            f'<div class="track"><div class="fill" style="width:{percent:.1f}%;background:{colour}"></div></div>')


def show_results(name, run):
    condition = CHECKS[name][2]
    found = sum(score >= run["threshold"] for _, _, score in run["items"])
    st.subheader(f"{name} results")
    st.caption(f"{found} of {len(run['items'])} picture(s) flagged. Cut-off: {run['threshold']:.0%} {condition.lower()} score.")
    for filename, image, score in sorted(run["items"], key=lambda r: r[2], reverse=True):
        sick = score >= run["threshold"]
        left, right = st.columns([1, 2])
        left.image(image, caption=filename)
        right.markdown(
            f'<div class="card {"sick" if sick else ""}"><div class="tag">PREDICTED CONDITION</div>'
            f'<div class="verdict">{condition + " detected" if sick else "Healthy (no " + condition.lower() + " detected)"}</div>'
            + bar(condition, score, "#F59E0B") + bar("Healthy", 1 - score, "#22C55E") + "</div>",
            unsafe_allow_html=True)


SOURCES = {"upload": ":material/upload_file:", "camera": ":material/photo_camera:"}


# Back camera with a round shutter button. The page is written to a temp folder at start-up,
# so the app stays a single file.
CAMERA_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body { margin: 0; text-align: center; font-family: sans-serif; }
  video { width: 100%; max-width: 500px; border-radius: 16px; display: block; margin: 0 auto; }
  button {
      width: 72px; height: 72px; border-radius: 50%; padding: 0; cursor: pointer;
      margin: 14px auto 6px; display: block;
      background: #FFFFFF; border: 4px solid #22C55E; box-shadow: inset 0 0 0 4px #07130F;
      -webkit-tap-highlight-color: transparent;
  }
  button:active { transform: scale(.92); background: #A7F3D0; }
  button:focus-visible { outline: 3px solid #5EEAD4; outline-offset: 3px; }
  button:disabled { opacity: .4; cursor: default; }
  p { color: #FCD34D; font-size: 14px; }
</style>
</head>
<body>
<video id="video" autoplay playsinline muted></video>
<button id="shutter" type="button" aria-label="Take picture" title="Take picture" disabled></button>
<p id="message" hidden></p>
<canvas id="canvas" hidden></canvas>
<script>
  const video = document.getElementById("video");
  const shutter = document.getElementById("shutter");
  const message = document.getElementById("message");
  const canvas = document.getElementById("canvas");
  let started = false;

  function send(type, data) {
      window.parent.postMessage(Object.assign({isStreamlitMessage: true, type: type}, data), "*");
  }
  function resize() {
      send("streamlit:setFrameHeight", {height: document.body.scrollHeight});
  }
  function fail() {
      video.hidden = true;
      message.hidden = false;
      message.textContent = "Camera unavailable. Allow camera access in your browser, then reload the page.";
      resize();
  }
  function takePicture() {
      if (!video.videoWidth) return;
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.getContext("2d").drawImage(video, 0, 0);
      send("streamlit:setComponentValue", {value: canvas.toDataURL("image/png"), dataType: "json"});
  }

  shutter.addEventListener("click", takePicture);
  video.addEventListener("click", takePicture);  // tapping the video still works
  video.addEventListener("loadedmetadata", () => { shutter.disabled = false; resize(); });
  new ResizeObserver(resize).observe(document.body);

  window.addEventListener("message", event => {
      if (event.data.type !== "streamlit:render" || started) return;
      started = true;
      if (!navigator.mediaDevices) return fail();
      navigator.mediaDevices.getUserMedia({video: {facingMode: "environment", advanced: [{focusMode: "continuous"}]}})
          .then(stream => { video.srcObject = stream; })
          .catch(fail);
  });
  send("streamlit:componentReady", {apiVersion: 1});
</script>
</body>
</html>
"""

CAMERA_DIR = Path(tempfile.gettempdir()) / "palmdx_shutter_camera"
CAMERA_DIR.mkdir(exist_ok=True)
(CAMERA_DIR / "index.html").write_text(CAMERA_HTML, encoding="utf-8")
_camera_component = components.declare_component("shutter_camera", path=str(CAMERA_DIR))


def shutter_camera(key):
    """Returns the captured picture as BytesIO, or None before the first shot."""
    data = _camera_component(key=key, default=None)
    if data is None:
        return None
    return io.BytesIO(base64.b64decode(data.split(",")[1]))


def pick_pictures(name):
    """Icon toggle between the file uploader and the back camera."""
    source = st.segmented_control(
        "Picture source", list(SOURCES), format_func=SOURCES.get, default="upload",
        key=f"source_{name}", label_visibility="collapsed")
    if source != "camera":
        return st.file_uploader(CHECKS[name][1], type=["jpg", "jpeg", "png"],
                                accept_multiple_files=True, key=name) or []
    st.caption("Press the round button to take a picture. " + CHECKS[name][1].split(": ")[1].capitalize() + ".")
    shot = shutter_camera(key=f"camera_{name}")
    if shot is None:
        return []
    data = shot.getvalue()
    photo = io.BytesIO(data)
    photo.name = f"camera_{hashlib.md5(data).hexdigest()[:6]}.jpg"
    photo.size = len(data)
    st.image(data, caption="Captured picture")
    return [photo]


def diagnose():
    st.header("Diagnosis")
    group = option_menu(
        menu_title="Select Diagnosis Type",
        options=list(GROUPS),
        icons=["flower1", "tree-fill"],
        default_index=0,
        orientation="horizontal",
        styles={
            "container": {
                "padding": "8px",
                "background-color": "rgba(6,78,59,0.35)",
                "border-radius": "12px",
                "border": "1px solid rgba(255,255,255,0.18)",
                "width": "100%",
                "font-family": "Inter, sans-serif",
            },
            "icon": {
                "color": "#D1FAE5",
                "font-size": "18px"
            },
            "nav-link": {
                "font-size": "14px",
                "font-weight": "600",
                "text-align": "center",
                "color": "#FFFFFF",
                "margin": "3px",
                "padding": "12px",
                "--hover-color": "#047857",
                "border-radius": "10px",
                "font-family": "Inter, sans-serif",
            },
            "nav-link-selected": {
                "background-color": "rgba(34,197,94,0.85)",
                "color": "#022C22",
                "font-weight": "700"
            }
        }
    )
    models = GROUPS[group]
    name = models[0]
    if len(models) > 1:
        name = st.segmented_control(
            "SELECT YOUR TYPE OF MODEL", models, default=models[0], key=f"model_{group}",
            format_func=lambda m: m.split(" · ")[-1].capitalize()) or models[0]
    files = pick_pictures(name)
    signature = [(f.name, f.size) for f in files]
    if st.button("Run diagnosis", disabled=not files):
        try:
            model = load_model(name)
        except FileNotFoundError as error:
            st.error(str(error))
            return
        items = []
        with st.spinner(f"Checking {len(files)} picture(s)"):
            for file in files:
                try:
                    file.seek(0)
                    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
                except OSError:
                    st.warning(f"Could not read {file.name}")
                    continue
                score = model.score(image)
                image.thumbnail((600, 600))
                items.append((html.escape(file.name), image, score))
        st.session_state.setdefault("runs", {})[name] = {
            "items": items, "threshold": model.threshold, "signature": signature}
    run = st.session_state.get("runs", {}).get(name)
    if run and run["signature"] == signature:
        show_results(name, run)


def home():
    st.header("Welcome")
    st.write("PalmDx AI screens oil palm pictures for two problems. Ganoderma has two models to choose from.")
    st.markdown('<div class="card"><div class="verdict">Leaf Disease</div>Checks a close-up of one leaf.</div>'
                '<div class="card"><div class="verdict">Ganoderma (Drone Crown, Close-Up)</div>Checks a drone view of one palm crown, and a close-up photo of one suspected area.</div>',
                unsafe_allow_html=True)
    st.write("Choose **Diagnosis** in the menu above to start.")


def results():
    st.header("Results")
    runs = st.session_state.get("runs", {})
    if not runs:
        st.info("No results yet. Run a diagnosis first.")
    for name, run in runs.items():
        show_results(name, run)


def about():
    st.header("About the model")
    st.write("Each picture is viewed five ways: the whole image and four corner crops. "
             "**MobileNetV3-Large**, a compact CNN, extracts features from each view. "
             "A **Bi-LSTM** with attention combines them into one decision. "
             "The models run with **TensorFlow Lite** (LiteRT) using dynamic-range or full-precision weights "
             "as selected during conversion.")
    st.subheader("Test set performance")
    st.table({"Model": ["Leaf disease", "Ganoderma · drone crown", "Ganoderma · close-up"],
              "Diseased caught": ["200 of 202", "57 of 61", "71 of 72"],
              "Healthy wrongly flagged": ["2 of 206", "10 of 579", "9 of 72"]})
    st.write("Field accuracy may be lower. Healthy and diseased leaves were photographed on different days, "
             "and the Ganoderma test sets have few diseased samples. For the close-up model, the \"healthy\" test pictures "
             "are other regions of the same photos, not confirmed healthy palms, so its figures are not comparable with the others.")


def guide():
    st.header("User guide")
    st.markdown("""
**Leaf pictures**
- Photograph one leaf per picture and crop close to it.
- Use even light and keep the leaf in focus.

**Ganoderma pictures**
- Drone crown model: use drone images, cropped square around a single palm crown.
- Close-up model: crop tightly around the area you suspect, with a small margin, one area per picture.
  Do not upload a whole palm or a wide scene; the model has not learned to tell large healthy areas apart.

**Reading results**
- Amber means flagged; green bars show the healthy score.
- Scores are model outputs, not the true probability of disease.
- Have flagged palms inspected by a qualified person.
""")


PAGES = {"Home": home, "Diagnosis": diagnose, "Results": results,
         "About Model": about, "User Guide": guide}


st.markdown(CSS, unsafe_allow_html=True)

# Application branding
st.markdown(
    '''
    <div class="brand">
    <div class="logo" style="text-align: center;">
        🌴 PalmDx AI
    </div>
    <div class="tag" style="text-align: center;">
        OIL PALM DISEASE DIAGNOSTIC SYSTEM
    </div>
    </div>
    ''',
    unsafe_allow_html=True
)

# Horizontal navigation menu (top of application)
page = option_menu(
    menu_title=None,

    options=list(PAGES.keys()),

    icons=[
        "house-door-fill",
        "clipboard2-pulse-fill",
        "bar-chart-fill",
        "cpu-fill",
        "book-half"
    ],

    default_index=0,
    orientation="horizontal",

    styles={
        "container": {
            "padding": "6px",
            "background-color": "rgba(6,78,59,0.35)",
            "border-radius": "14px",
            "border": "1px solid rgba(255,255,255,0.18)",
            "width": "100%",
            "display": "flex",
            "align-items": "center",
        },

        "icon": {
            "color": "#D1FAE5",
            "font-size": "18px",
            "margin-right": "6px",
        },

        "nav-link": {
            "font-size": "13px",
            "font-weight": "600",
            "color": "#FFFFFF",
            "margin": "0 4px",
            "padding": "10px 12px",
            "height": "44px",
            "--hover-color": "#047857",
            "border-radius": "10px",
            "justify-content": "center",
            "align-items": "center",
            "white-space": "nowrap",
        },

        "nav-link-selected": {
            "background-color": "rgba(34,197,94,0.85)",
            "color": "#022C22",
            "font-weight": "700"
        }
    }
)
PAGES[page]()

st.divider()

st.caption(
    "Powered by MobileNetV3-Large + Bi-LSTM • "
    "TensorFlow Lite • Screening aid only"
)
