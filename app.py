import streamlit as st
import tensorflow as tf
import numpy as np
import textwrap

from PIL import Image, ImageOps, UnidentifiedImageError
from pathlib import Path


# =========================================================
# 1. KONFIGURASI APLIKASI
# =========================================================

st.set_page_config(
    page_title="YOMANS - Your Medical AI Neuro Scan",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

IMG_SIZE = 180

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

MODEL_CNN_PATH = BASE_DIR / "model_brain_tumor.keras"
MODEL_EFFICIENTNET_PATH = BASE_DIR / "model_efficientnetb0.keras"

# Nilai berdasarkan hasil pengujian penelitian.
# Pastikan kembali dengan hasil evaluasi akhir notebook.
CNN_ACCURACY = 90.63
EFFICIENTNET_ACCURACY = 78.75

# Ambang penyaringan awal.
# Nilai ini perlu dikalibrasi menggunakan data validasi.
MIN_CONFIDENCE = 0.65
MIN_PROBABILITY_MARGIN = 0.15

MAX_UPLOAD_MB = 10
MAX_IMAGE_PIXELS = 25_000_000
MIN_IMAGE_SIDE = 64


# =========================================================
# 2. DESAIN DAN TAMPILAN NEUROSCAN AI
# =========================================================

ICON_PATHS = {
    "settings": (
        '<circle cx="12" cy="12" r="3"/>'
        '<path d="m19.4 15 .1.1 1.4 1.1-1.4 2.4-1.7-.6'
        'a8 8 0 0 1-1.6.9l-.3 1.8h-2.8l-.3-1.8'
        'a8 8 0 0 1-1.6-.9l-1.7.6-1.4-2.4'
        ' 1.4-1.1a7 7 0 0 1 0-1.8L6.1 11l1.4-2.4'
        ' 1.7.6a8 8 0 0 1 1.6-.9l.3-1.8h2.8'
        'l.3 1.8a8 8 0 0 1 1.6.9l1.7-.6'
        ' 1.4 2.4-1.4 1.1a7 7 0 0 1-.1 1.9Z"/>'
    ),
    "layers": (
        '<path d="m12 3 9 5-9 5-9-5 9-5Z"/>'
        '<path d="m3 12 9 5 9-5M3 16l9 5 9-5"/>'
    ),
    "chart": (
        '<path d="M4 19V5M4 19h17"/>'
        '<path d="m7 15 4-4 3 2 6-7"/>'
    ),
    "upload": (
        '<path d="M12 16V4m-4 4 4-4 4 4"/>'
        '<path d="M4 16v3h16v-3"/>'
    ),
    "activity": '<path d="M3 12h4l3-8 4 16 3-8h4"/>',
    "brain": (
        '<path d="M12 18V5a3 3 0 0 0-5.8-1'
        'A3.5 3.5 0 0 0 4 10a3.5 3.5 0 0 0 2 6.3'
        'A3 3 0 0 0 12 18Z"/>'
        '<path d="M12 18V5a3 3 0 0 1 5.8-1'
        'A3.5 3.5 0 0 1 20 10a3.5 3.5 0 0 1-2 6.3'
        'A3 3 0 0 1 12 18Z"/>'
    ),
    "check": '<path d="m5 12 4 4L19 6"/>'
}


def render_html(html):
    st.markdown(
        textwrap.dedent(html).strip(),
        unsafe_allow_html=True
    )


def svg_icon(name, size=18, color="currentColor"):
    path = ICON_PATHS.get(name, ICON_PATHS["activity"])

    return (
        f'<svg width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round">'
        f'{path}</svg>'
    )


def section_heading(icon_name, title):
    render_html(
        f'<div class="section-heading">'
        f'{svg_icon(icon_name, 20, "#1686A2")}'
        f'<span>{title}</span></div>'
    )


render_html("""

<style>
@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap'
);

:root {
    --navy: #0E2034;
    --blue: #167D9B;
    --cyan: #24B8C6;
    --bg: #F3F6FA;
    --text: #1F3347;
    --muted: #5E7287;
    --border: #DCE5EE;
}

/* GLOBAL */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--bg);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: rgba(243,246,250,.92);
    border-bottom: 1px solid var(--border);
}

.block-container {
    max-width: 1260px;
    padding-top: 1.7rem;
    padding-bottom: 2.6rem;
}

/* TYPOGRAPHY */
h1, h2, h3, h4 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--navy) !important;
    font-weight: 700 !important;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#0D1F33,#153854);
}

[data-testid="stSidebar"] * {
    color: #E2EBF3;
}

/* =========================================================
   HERO BANNER
   ========================================================= */

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(
        120deg,
        #0D1F33,
        #153854 65%,
        #156278
    );
    padding: 35px;
    border-radius: 18px;
    margin-bottom: 25px;
    box-shadow: 0 12px 26px rgba(13,31,51,.11);
    min-height: 230px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}

/* HERO CONTENT */
.hero-badge,
.hero h1,
.hero p {
    position: relative;
    z-index: 2;
}

.hero h1 {
    color: white !important;
    font-family: 'Manrope', sans-serif !important;
    font-size: 34px;
    font-weight: 800 !important;
    margin-bottom: 8px;
    max-width: 850px;
}

.hero p {
    color: #D2E2EC;
    font-size: 14px;
    line-height: 1.8;
    max-width: 780px;
    margin-bottom: 0;
}

/* BADGE */
.hero-badge {
    display: inline-flex;
    align-items: center;
    align-self: flex-start;
    gap: 8px;
    background: rgba(36,184,198,.15);
    border: 1px solid rgba(36,184,198,.35);
    border-radius: 30px;
    padding: 6px 13px;
    color: #B2F0F5;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-bottom: 20px;
}

/* SHAKA */
.hero-shaka {
    position: absolute;
    z-index: 1;
    right: 6%;
    top: 50%;
    transform: translateY(-50%);
    font-size: 108px;
    line-height: 1;
    opacity: 0.9;
    filter: drop-shadow(
        0 8px 15px rgba(0,0,0,.18)
    );
    pointer-events: none;
    user-select: none;
}

/* =========================================================
   SECTION HEADING
   ========================================================= */

.section-heading {
    display: flex;
    align-items: center;
    gap: 11px;
    color: #102A43;
    font-family: 'Manrope', sans-serif;
    font-size: 21px;
    font-weight: 750;
    margin: 1.35rem 0 1rem;
}

/* =========================================================
   CARDS
   ========================================================= */

.arch-card,
.result-panel,
.prob-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 3px 12px rgba(13,31,51,.03);
}

.arch-card {
    border-top: 3px solid var(--blue);
}

.arch-title {
    font-family: 'Manrope', sans-serif;
    font-weight: 700;
    font-size: 15px;
    color: var(--navy);
    margin-bottom: 10px;
}

.arch-row {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    font-size: 13px;
    padding: 6px 0;
    border-bottom: 1px solid #EDF2F7;
}

.arch-row:last-child {
    border-bottom: none;
}

.arch-key {
    color: var(--muted);
}

.arch-val {
    color: var(--navy);
    font-weight: 600;
    font-family: monospace;
}

/* MODEL HEADING */
.model-heading {
    display: flex;
    align-items: center;
    gap: 8px;
    font-family: 'Manrope', sans-serif;
    font-size: 18px;
    font-weight: 700;
    color: var(--navy);
    margin-bottom: 10px;
}

/* METRICS */
[data-testid="stMetric"] {
    background: white;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 19px;
}

[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
}

[data-testid="stMetricValue"] {
    color: var(--navy) !important;
    font-family: 'Manrope', sans-serif !important;
    font-weight: 800 !important;
}

/* =========================================================
   MRI UPLOAD - WHITE THEME
   ========================================================= */

[data-testid="stFileUploader"] {
    background: #FFFFFF !important;
    border: 1.5px dashed #8EC2D0 !important;
    border-radius: 14px !important;
    padding: 16px !important;
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] label p {
    color: #1F3347 !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: #FFFFFF !important;
    border: 1px solid #C8D6E2 !important;
    border-radius: 12px !important;
    opacity: 1 !important;
}

[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] p,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] div {
    color: #334155 !important;
    opacity: 1 !important;
}

[data-testid="stFileUploaderDropzoneInstructions"],
[data-testid="stFileUploaderDropzoneInstructions"] * {
    color: #334155 !important;
    opacity: 1 !important;
    font-weight: 500 !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background: #FFFFFF !important;
    color: #167D9B !important;
    border: 1.5px solid #167D9B !important;
    border-radius: 9px !important;
    font-weight: 700 !important;
    opacity: 1 !important;
    box-shadow: none !important;
}

[data-testid="stFileUploaderDropzone"] button *,
[data-testid="stFileUploaderDropzone"] button span {
    color: #167D9B !important;
    fill: #167D9B !important;
    opacity: 1 !important;
}

[data-testid="stFileUploaderDropzone"] button:hover {
    background: #EAF6F9 !important;
    color: #0E2034 !important;
    border-color: #0E2034 !important;
}

[data-testid="stFileUploaderDropzone"] button svg {
    fill: #167D9B !important;
    color: #167D9B !important;
}

[data-testid="stFileUploader"] button {
    color: #167D9B !important;
}

[data-testid="stFileUploader"] [data-testid="stFileUploaderFileName"] {
    color: #1F3347 !important;
}

/* =========================================================
   BUTTONS
   ========================================================= */

.stButton > button {
    background: var(--blue);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    transition: all .2s ease;
}

.stButton > button:hover {
    background: var(--navy);
    color: white;
}

/* =========================================================
   RESULT PANEL
   ========================================================= */

.result-panel {
    border-left: 4px solid var(--cyan);
    margin-bottom: 14px;
}

.result-kicker {
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1px;
}

.result-value {
    color: var(--blue) !important;
    font-family: 'Manrope', sans-serif !important;
    font-size: 29px !important;
    font-weight: 800 !important;
}

/* PROBABILITY */
.prob-card {
    padding: 13px 16px;
    margin-bottom: 8px;
}

.prob-header {
    display: flex;
    justify-content: space-between;
    font-size: 13px;
}

.prob-label {
    font-weight: 700;
    color: var(--navy);
}

.prob-pct {
    font-weight: 700;
    color: var(--blue);
    font-family: monospace;
}

[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(
        90deg,
        var(--blue),
        var(--cyan)
    );
}

/* =========================================================
   FOOTER
   ========================================================= */

.footer {
    background: white;
    border: 1px solid var(--border);
    border-top: 3px solid var(--blue);
    border-radius: 15px;
    text-align: center;
    color: var(--muted);
    font-size: 12.5px;
    line-height: 1.8;
    padding: 26px 24px;
}

/* =========================================================
   RESPONSIVE DESIGN
   ========================================================= */

@media (max-width: 768px) {

    .block-container {
        padding: 1rem 1rem 2rem;
    }

    .hero {
        padding: 25px 22px;
        min-height: 230px;
    }

    .hero h1 {
        font-size: 25px;
        max-width: 85%;
    }

    .hero p {
        font-size: 13px;
        max-width: 90%;
    }

    .hero-shaka {
        font-size: 55px;
        right: 5%;
        top: 17%;
        transform: none;
        opacity: 0.4;
    }

    .section-heading {
        font-size: 18px;
    }
}

@media (max-width: 480px) {

    .hero {
        padding: 23px 18px;
    }

    .hero h1 {
        font-size: 22px;
        max-width: 100%;
    }

    .hero p {
        font-size: 12px;
        max-width: 100%;
    }

    .hero-shaka {
        font-size: 42px;
        top: 12px;
        right: 12px;
        opacity: 0.3;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. HEADER APLIKASI - YOMANS
# =========================================================

render_html(f"""
<div class="hero">

    <div class="hero-badge">
        {svg_icon("activity", 14, "#B2F0F5")}
        <span>AI IMAGE CLASSIFICATION SYSTEM</span>
    </div>

    <h1>YOMANS - Your Medical AI Neuro Scan</h1>

    <p>
        Brain Tumor MRI Classification System.
        Sistem klasifikasi citra MRI otak menggunakan
        Convolutional Neural Network (CNN) dan EfficientNetB0
        untuk menganalisis empat kategori citra.
    </p>

    <div class="hero-shaka" aria-hidden="true">🤙</div>

</div>
""")



# =========================================================
# 4. KOMPATIBILITAS MODEL KERAS
# =========================================================

class CompatibleGlorotUniform(tf.keras.initializers.GlorotUniform):
    """
    Kompatibilitas konfigurasi GlorotUniform
    untuk model yang disimpan dengan parameter tambahan.
    """

    def __init__(
        self,
        seed=None,
        input_axes=None,
        output_axes=None,
        **kwargs
    ):
        super().__init__(seed=seed)
        self.input_axes = input_axes
        self.output_axes = output_axes

    def get_config(self):
        return {"seed": self.seed}


CUSTOM_OBJECTS = {
    "GlorotUniform": CompatibleGlorotUniform,
    "keras.initializers>GlorotUniform": CompatibleGlorotUniform,
    "keras.src.initializers.random_initializers>GlorotUniform":
        CompatibleGlorotUniform
}


# =========================================================
# 5. MEMUAT MODEL
# =========================================================

@st.cache_resource(show_spinner=False)
def load_models():

    cnn_model = tf.keras.models.load_model(
        str(MODEL_CNN_PATH),
        custom_objects=CUSTOM_OBJECTS,
        compile=False,
        safe_mode=True
    )

    efficientnet_model = tf.keras.models.load_model(
        str(MODEL_EFFICIENTNET_PATH),
        compile=False,
        safe_mode=True
    )

    return cnn_model, efficientnet_model


section_heading("settings", "Model System Status")

missing_models = []

if not MODEL_CNN_PATH.is_file():
    missing_models.append(MODEL_CNN_PATH.name)

if not MODEL_EFFICIENTNET_PATH.is_file():
    missing_models.append(MODEL_EFFICIENTNET_PATH.name)

if missing_models:
    st.error("File model tidak ditemukan.")

    for filename in missing_models:
        st.write(f"- {filename}")

    st.info(
        "Letakkan kedua file model dalam folder yang sama "
        "dengan app.py."
    )
    st.stop()


try:
    with st.spinner("Memuat model CNN dan EfficientNetB0..."):
        cnn_model, efficientnet_model = load_models()

    render_html(
        f'<div class="hero-badge" style="background:#E8F5F1;'
        f'color:#125B4D;border-color:#B5DFD4;">'
        f'{svg_icon("check", 15, "#125B4D")}'
        f'<span>Kedua model berhasil dimuat</span></div>'
    )

except Exception as error:
    st.error("Gagal memuat model AI.")
    st.exception(error)
    st.warning(
        "Periksa file model serta kompatibilitas versi "
        "TensorFlow dan Keras."
    )
    st.stop()


# =========================================================
# 6. VALIDASI ARSITEKTUR MODEL
# =========================================================

section_heading("layers", "Model Architecture")

architecture_col1, architecture_col2 = st.columns(2)

with architecture_col1:
    render_html(f"""
    <div class="arch-card">
        <div class="arch-title">Convolutional Neural Network</div>
        <div class="arch-row">
            <span class="arch-key">Input</span>
            <span class="arch-val">{cnn_model.input_shape}</span>
        </div>
        <div class="arch-row">
            <span class="arch-key">Output</span>
            <span class="arch-val">{cnn_model.output_shape}</span>
        </div>
    </div>
    """)

with architecture_col2:
    render_html(f"""
    <div class="arch-card">
        <div class="arch-title">EfficientNetB0</div>
        <div class="arch-row">
            <span class="arch-key">Input</span>
            <span class="arch-val">{efficientnet_model.input_shape}</span>
        </div>
        <div class="arch-row">
            <span class="arch-key">Output</span>
            <span class="arch-val">{efficientnet_model.output_shape}</span>
        </div>
    </div>
    """)


for model_name, model in [
    ("CNN", cnn_model),
    ("EfficientNetB0", efficientnet_model)
]:

    if len(model.output_shape) != 2:
        st.error(
            f"Output {model_name} bukan berbentuk "
            "klasifikasi dua dimensi."
        )
        st.stop()

    if model.output_shape[-1] != len(CLASS_NAMES):
        st.error(
            f"Jumlah output {model_name} tidak sesuai "
            "dengan empat kelas."
        )
        st.stop()


# =========================================================
# 7. PERBANDINGAN KINERJA MODEL
# =========================================================

st.divider()

section_heading("chart", "Model Performance")

col1, col2 = st.columns(2)

with col1:
    render_html(
        f'<div class="model-heading">'
        f'{svg_icon("brain", 19, "#1686A2")}'
        f'<span>CNN</span></div>'
    )

    st.metric(
        "Accuracy Pengujian",
        f"{CNN_ACCURACY:.2f}%"
    )

    st.progress(CNN_ACCURACY / 100)
    st.caption("Model utama berdasarkan hasil penelitian.")

with col2:
    render_html(
        f'<div class="model-heading">'
        f'{svg_icon("activity", 19, "#1686A2")}'
        f'<span>EfficientNetB0</span></div>'
    )

    st.metric(
        "Accuracy Pengujian",
        f"{EFFICIENTNET_ACCURACY:.2f}%"
    )

    st.progress(EFFICIENTNET_ACCURACY / 100)
    st.caption("Model pembanding berdasarkan hasil penelitian.")


st.info(
    "Selisih accuracy pengujian: "
    f"{CNN_ACCURACY - EFFICIENTNET_ACCURACY:.2f} "
    "poin persentase."
)

st.caption(
    "Angka accuracy merupakan hasil evaluasi penelitian, "
    "bukan hasil prediksi satu gambar yang diunggah."
)


# =========================================================
# 8. PILIH MODEL
# =========================================================

st.divider()

section_heading("settings", "Classification Settings")

selected_model = st.selectbox(
    "Pilih model klasifikasi:",
    [
        "CNN (Primary Model)",
        "EfficientNetB0 (Comparison Model)"
    ]
)

if selected_model == "CNN (Primary Model)":
    active_model = cnn_model
    st.success("CNN aktif sebagai model klasifikasi.")

else:
    active_model = efficientnet_model
    st.info("EfficientNetB0 aktif sebagai model klasifikasi.")


# =========================================================
# 9. UNGGAH CITRA
# =========================================================

st.divider()

section_heading("upload", "MRI Image Upload")

uploaded_file = st.file_uploader(
    "Pilih gambar MRI otak untuk diklasifikasikan:",
    type=["jpg", "jpeg", "png"],
    max_upload_size=MAX_UPLOAD_MB,
    help=(
        f"Format JPG, JPEG, atau PNG. "
        f"Ukuran maksimum {MAX_UPLOAD_MB} MB."
    )
)

st.caption(
    "Pemeriksaan format dan kualitas teknis tidak dapat "
    "memastikan bahwa gambar merupakan MRI otak."
)


# =========================================================
# 10. VALIDASI CITRA
# =========================================================

def validate_image_file(image):
    """
    Pemeriksaan teknis dasar terhadap berkas gambar.
    Fungsi ini bukan detektor MRI otak.
    """

    width, height = image.size

    if width < MIN_IMAGE_SIDE or height < MIN_IMAGE_SIDE:
        raise ValueError(
            "Resolusi gambar terlalu rendah. "
            f"Lebar dan tinggi minimal {MIN_IMAGE_SIDE} piksel."
        )

    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError(
            "Resolusi gambar terlalu besar. "
            "Gunakan gambar maksimal 25 megapiksel."
        )

    if width <= 0 or height <= 0:
        raise ValueError("Dimensi gambar tidak valid.")

    return True


# =========================================================
# 11. PREPROCESSING CITRA
# =========================================================

def preprocess_image(image):

    # Memperbaiki orientasi berdasarkan metadata EXIF.
    image = ImageOps.exif_transpose(image)

    # Mengubah gambar menjadi RGB.
    image = image.convert("RGB")

    # Mengubah ukuran sesuai input model.
    image = image.resize(
        (IMG_SIZE, IMG_SIZE),
        Image.Resampling.BILINEAR
    )

    # Mengubah gambar menjadi array float32.
    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # Mempertahankan rentang piksel 0-255.
    # CNN memiliki Rescaling internal pada model.
    # EfficientNetB0 menggunakan preprocessing internal
    # sesuai konfigurasi model yang digunakan pada notebook.
    #
    # Jangan membagi array dengan 255 di sini tanpa
    # memeriksa kembali konfigurasi model yang dilatih.

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# =========================================================
# 12. PREDIKSI MODEL
# =========================================================

def predict_image(model, image_array):

    prediction = model.predict(
        image_array,
        verbose=0
    )

    prediction = np.asarray(
        prediction[0],
        dtype=np.float64
    )

    if prediction.shape != (len(CLASS_NAMES),):
        raise ValueError(
            "Jumlah output prediksi tidak sesuai "
            "dengan empat kelas."
        )

    if not np.all(np.isfinite(prediction)):
        raise ValueError(
            "Model menghasilkan nilai prediksi tidak valid."
        )

    # Memastikan keluaran berupa probabilitas.
    # Model dengan aktivasi softmax akan dipertahankan.
    # Jika keluaran berupa logits, terapkan softmax.

    if (
        np.any(prediction < 0)
        or np.any(prediction > 1)
        or not np.isclose(
            np.sum(prediction),
            1.0,
            atol=1e-3
        )
    ):

        shifted = prediction - np.max(prediction)
        exp_values = np.exp(shifted)

        prediction = (
            exp_values / np.sum(exp_values)
        )

    return prediction


# =========================================================
# 13. PENYARINGAN HASIL PREDIKSI
# =========================================================

def assess_prediction(probabilities):

    sorted_probabilities = np.sort(probabilities)[::-1]

    confidence = float(sorted_probabilities[0])

    margin = float(
        sorted_probabilities[0] -
        sorted_probabilities[1]
    )

    accepted = (
        confidence >= MIN_CONFIDENCE
        and margin >= MIN_PROBABILITY_MARGIN
    )

    return accepted, confidence, margin


# =========================================================
# 14. PROSES KLASIFIKASI
# =========================================================

if uploaded_file is not None:

    try:

        # Membaca berkas gambar.
        uploaded_file.seek(0)

        image = Image.open(uploaded_file)

        # Memperbaiki orientasi dan memuat data gambar.
        image = ImageOps.exif_transpose(image)
        image.load()

        # Pemeriksaan teknis.
        validate_image_file(image)

        # Mengubah gambar menjadi RGB.
        image = image.convert("RGB")

        # Preprocessing.
        processed_image = preprocess_image(image)

        # Menjalankan prediksi.
        with st.spinner(
            "Model sedang menganalisis citra..."
        ):

            probabilities = predict_image(
                active_model,
                processed_image
            )

        # Menghitung hasil penyaringan.
        accepted, confidence, probability_margin = (
            assess_prediction(probabilities)
        )

        predicted_index = int(
            np.argmax(probabilities)
        )

        predicted_class = CLASS_NAMES[predicted_index]

        confidence_percent = confidence * 100
        margin_percent = probability_margin * 100

        # =================================================
        # 15. HASIL YANG TIDAK MEMENUHI AMBANG
        # =================================================

        if not accepted:

            st.divider()

            section_heading(
                "activity",
                "Prediction Screening"
            )

            st.warning(
                "Prediksi belum memenuhi ambang penyaringan. "
                "Sistem tidak menampilkan hasil ini sebagai "
                "klasifikasi yang diterima."
            )

            result_col1, result_col2 = st.columns(2)

            with result_col1:
                st.metric(
                    "Probabilitas tertinggi",
                    f"{confidence_percent:.2f}%"
                )

            with result_col2:
                st.metric(
                    "Selisih dua kelas teratas",
                    f"{margin_percent:.2f}%"
                )

            st.caption(
                f"Ambang probabilitas minimum: "
                f"{MIN_CONFIDENCE * 100:.0f}%."
            )

            st.caption(
                f"Ambang selisih probabilitas minimum: "
                f"{MIN_PROBABILITY_MARGIN * 100:.0f}%."
            )

            st.info(
                "Silakan periksa kembali gambar yang diunggah. "
                "Gunakan citra MRI otak yang jelas dan sesuai "
                "dengan format penelitian."
            )

            st.warning(
                "Penyaringan ini tidak dapat memastikan bahwa "
                "gambar merupakan MRI otak. Gambar non-MRI masih "
                "dapat lolos jika model memberikan probabilitas "
                "yang tinggi. Deteksi MRI/non-MRI memerlukan "
                "model tambahan yang dilatih dan diuji secara terpisah."
            )

            st.stop()


        # =================================================
        # 16. HASIL KLASIFIKASI YANG LOLOS PENYARINGAN
        # =================================================

        st.divider()

        section_heading(
            "activity",
            "Classification Results"
        )

        col_image, col_result = st.columns(
            [1, 1],
            gap="large"
        )

        with col_image:

            st.markdown("**Citra yang diunggah**")

            st.image(
                image,
                caption="Citra yang diproses oleh model",
                use_container_width=True
            )

            st.caption(
                f"Resolusi asli: "
                f"{image.width} × {image.height} piksel"
            )

            st.caption(
                f"Resolusi input model: "
                f"{IMG_SIZE} × {IMG_SIZE} piksel"
            )

        with col_result:

            st.markdown("**Hasil prediksi model**")

            render_html(f"""
            <div class="result-panel">
                <p class="result-kicker">Predicted Class</p>
                <h2 class="result-value">
                    {predicted_class.upper()}
                </h2>
                <p style="margin:0;color:#1F3347;font-size:13.5px;">
                    Model: <strong>{selected_model}</strong>
                </p>
            </div>
            """)

            st.metric(
                "Probabilitas kelas terpilih",
                f"{confidence_percent:.2f}%"
            )

            st.caption(
                "Probabilitas merupakan keluaran model, "
                "bukan ukuran kepastian diagnosis."
            )


        # =================================================
        # 17. DISTRIBUSI PROBABILITAS
        # =================================================

        st.divider()

        section_heading(
            "chart",
            "Class Probability Distribution"
        )

        prob_col1, prob_col2 = st.columns(2)

        for index, class_name in enumerate(CLASS_NAMES):

            probability = float(
                probabilities[index] * 100
            )

            target_col = (
                prob_col1 if index < 2 else prob_col2
            )

            with target_col:

                render_html(f"""
                <div class="prob-card">
                    <div class="prob-header">
                        <span class="prob-label">
                            {class_name.upper()}
                        </span>
                        <span class="prob-pct">
                            {probability:.2f}%
                        </span>
                    </div>
                </div>
                """)

                st.progress(
                    float(
                        np.clip(
                            probabilities[index],
                            0,
                            1
                        )
                    )
                )


        # =================================================
        # 18. RINGKASAN HASIL
        # =================================================

        st.divider()

        section_heading(
            "layers",
            "Classification Summary"
        )

        summary_col1, summary_col2, summary_col3 = (
            st.columns(3)
        )

        with summary_col1:
            st.metric(
                "Model",
                "CNN" if "CNN" in selected_model
                else "EfficientNetB0"
            )

        with summary_col2:
            st.metric(
                "Prediksi",
                predicted_class.upper()
            )

        with summary_col3:
            st.metric(
                "Probabilitas",
                f"{confidence_percent:.2f}%"
            )


        # =================================================
        # 19. PERINGATAN MEDIS
        # =================================================

        st.warning(
            """
            **Peringatan Medis**

            Aplikasi ini merupakan prototipe penelitian akademik.
            Hasil klasifikasi dan probabilitas model bukan diagnosis
            medis, tidak membuktikan keberadaan tumor, serta tidak
            dapat menggantikan pemeriksaan radiolog atau dokter.
            """
        )


    except UnidentifiedImageError:

        st.error(
            "Berkas tidak dapat dikenali sebagai gambar. "
            "Unggah berkas JPG, JPEG, atau PNG yang valid."
        )

    except Image.DecompressionBombError:

        st.error(
            "Gambar memiliki ukuran piksel yang terlalu besar "
            "dan tidak dapat diproses."
        )

    except ValueError as error:

        st.error(str(error))

    except Exception as error:

        st.error(
            "Terjadi kesalahan saat memproses gambar."
        )

        st.exception(error)


# =========================================================
# 20. FOOTER
# =========================================================

st.divider()

render_html("""
<div class="footer">
    <h3>YOMANS</h3>
    <div>
        Brain Tumor MRI Classification System
    </div>
    <div>
        CNN | EfficientNetB0 | Deep Learning
    </div>
    <br>
    <div>
        Academic Research Prototype
    </div>
    <div>
        This system is intended for educational and research
        purposes only. It is not a medical diagnostic tool.
    </div>
</div>
""")