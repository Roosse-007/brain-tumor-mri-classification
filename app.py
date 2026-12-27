import textwrap
import streamlit as st
import tensorflow as tf
import numpy as np

from PIL import Image, ImageOps
from pathlib import Path


# =========================================================
# 1. KONFIGURASI APLIKASI
# =========================================================

st.set_page_config(
    page_title="Brain Tumor MRI Classification",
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
MODEL_EFFICIENTNET_PATH = (
    BASE_DIR / "model_efficientnetb0.keras"
)

CNN_ACCURACY = 90.63
EFFICIENTNET_ACCURACY = 78.75


# =========================================================
# PROFESSIONAL UI - NEUROSCAN AI
# =========================================================

# Inline SVG icons: crisp, consistent, and independent of emoji fonts.
ICON_PATHS = {
    "settings": '<circle cx="12" cy="12" r="3"/><path d="m19.4 15 .1.1 1.4 1.1-1.4 2.4-1.7-.6a8 8 0 0 1-1.6.9l-.3 1.8h-2.8l-.3-1.8a8 8 0 0 1-1.6-.9l-1.7.6-1.4-2.4 1.4-1.1a7 7 0 0 1 0-1.8L6.1 11l1.4-2.4 1.7.6a8 8 0 0 1 1.6-.9l.3-1.8h2.8l.3 1.8a8 8 0 0 1 1.6.9l1.7-.6 1.4 2.4-1.4 1.1a7 7 0 0 1-.1 1.9Z"/>',
    "layers": '<path d="m12 3 9 5-9 5-9-5 9-5Z"/><path d="m3 12 9 5 9-5M3 16l9 5 9-5"/>',
    "chart": '<path d="M4 19V5M4 19h17"/><path d="m7 15 4-4 3 2 6-7"/>',
    "upload": '<path d="M12 16V4m-4 4 4-4 4 4"/><path d="M4 16v3h16v-3"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="8.5" cy="9" r="1.5"/><path d="m21 15-5-5L5 20"/>',
    "activity": '<path d="M3 12h4l3-8 4 16 3-8h4"/>',
    "brain": '<path d="M12 18V5a3 3 0 0 0-5.8-1A3.5 3.5 0 0 0 4 10a3.5 3.5 0 0 0 2 6.3A3 3 0 0 0 12 18Z"/><path d="M12 18V5a3 3 0 0 1 5.8-1A3.5 3.5 0 0 1 20 10a3.5 3.5 0 0 1-2 6.3A3 3 0 0 1 12 18Z"/>',
    "check": '<path d="m5 12 4 4L19 6"/>',
}


def render_html(html: str):
    st.markdown(textwrap.dedent(html).strip(), unsafe_allow_html=True)


def svg_icon(name, size=18, color="currentColor"):
    path = ICON_PATHS.get(name, ICON_PATHS["activity"])
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true" style="vertical-align:middle;flex:none">'
        f'{path}</svg>'
    )


def section_heading(icon_name, title):
    render_html(
        f'<div class="section-heading">{svg_icon(icon_name, 20, "#1686A2")}'
        f'<span>{title}</span></div>'
    )


render_html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --navy: #0E2034;
    --navy-mid: #153854;
    --blue: #167D9B;
    --cyan: #24B8C6;
    --bg: #F3F6FA;
    --surface: #FFFFFF;
    --text: #1F3347;
    --muted: #5E7287;
    --border: #DCE5EE;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--bg);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: rgba(243, 246, 250, 0.92);
    border-bottom: 1px solid var(--border);
}

.block-container {
    max-width: 1260px;
    padding-top: 1.7rem;
    padding-bottom: 2.6rem;
}

h1, h2, h3, h4 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--navy) !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1F33, #153854);
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}

[data-testid="stSidebar"] * {
    color: #E2EBF3;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255, 255, 255, 0.15);
}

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
    border: 1px solid rgba(255, 255, 255, 0.08);
    box-shadow: 0 12px 26px rgba(13, 31, 51, 0.11);
}

.hero:after {
    content: "";
    position: absolute;
    width: 260px;
    height: 260px;
    right: -85px;
    top: -125px;
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 50%;
    box-shadow: 0 0 0 28px rgba(255, 255, 255, 0.025),
    0 0 0 58px rgba(255, 255, 255, 0.02);
    pointer-events: none;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 34px;
    font-weight: 800 !important;
    margin-bottom: 8px;
}

.hero p {
    color: #D2E2EC;
    font-size: 14px;
    line-height: 1.7;
    max-width: 720px;
    margin: 0;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(36, 184, 198, 0.15);
    border: 1px solid rgba(36, 184, 198, 0.35);
    border-radius: 30px;
    padding: 6px 13px;
    color: #B2F0F5;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-bottom: 13px;
}

.status-ok {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    background: #E8F5F1;
    border: 1px solid #B5DFD4;
    color: #125B4D;
    border-radius: 11px;
    padding: 10px 15px;
    font-size: 13.5px;
    font-weight: 600;
    margin-bottom: 8px;
}

.arch-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 3px solid var(--blue);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 3px 12px rgba(13, 31, 51, 0.03);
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
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}

.model-heading {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-family: 'Manrope', sans-serif;
    font-size: 18px;
    font-weight: 700;
    color: var(--navy);
    margin-bottom: 10px;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 19px;
    box-shadow: 0 3px 12px rgba(13, 31, 51, 0.03);
}

[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
    font-size: 13px !important;
}

[data-testid="stMetricValue"] {
    color: var(--navy) !important;
    font-family: 'Manrope', sans-serif !important;
    font-weight: 800 !important;
}

[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1.5px dashed #8EC2D0;
    border-radius: 14px;
    padding: 16px;
}

[data-testid="stFileUploaderDropzone"] {
    background: #F8FBFD !important;
    border-radius: 12px;
    color: var(--text) !important;
}

[data-testid="stFileUploader"] button {
    background: #FFFFFF !important;
    color: var(--navy) !important;
    border: 1px solid #C6D6E4 !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
}

[data-testid="stFileUploader"] button:hover {
    background: #E9F3F8 !important;
    border-color: var(--blue) !important;
    color: var(--blue) !important;
}

[data-testid="stSelectbox"] > div > div {
    background: #FFFFFF;
    color: var(--text);
    border-radius: 10px;
    border-color: var(--border);
}

.stButton > button {
    background: var(--blue);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
}

.stButton > button:hover {
    background: var(--navy);
    color: white;
}

.result-panel {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-left: 4px solid var(--cyan);
    border-radius: 14px;
    padding: 23px;
    margin-bottom: 14px;
    box-shadow: 0 4px 16px rgba(13, 31, 51, 0.04);
}

.result-kicker {
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1px;
    margin: 0 0 4px 0;
}

.result-value {
    color: var(--blue) !important;
    font-family: 'Manrope', sans-serif !important;
    font-size: 29px !important;
    font-weight: 800 !important;
    margin: 0 0 6px 0 !important;
}

.prob-card {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 13px 16px;
    margin-bottom: 10px;
}

.prob-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 6px;
    font-size: 13px;
}

.prob-label {
    font-weight: 700;
    color: var(--navy);
    letter-spacing: 0.03em;
}

.prob-pct {
    font-weight: 700;
    color: var(--blue);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}

[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, var(--blue), var(--cyan));
}

.stProgress > div > div > div > div {
    border-radius: 20px;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}

hr {
    border-color: var(--border);
    margin: 22px 0;
}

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
    box-shadow: 0 3px 12px rgba(13, 31, 51, 0.03);
}

.footer h3 {
    margin: 0 0 4px 0 !important;
    font-size: 18px !important;
}

.section-heading {
    display: flex;
    align-items: center;
    gap: 11px;
    color: #102A43;
    font-family: 'Manrope', sans-serif;
    font-size: 21px;
    font-weight: 750;
    letter-spacing: -0.35px;
    margin: 1.35rem 0 1rem;
}

.stCaption, [data-testid="stCaptionContainer"] {
    color: #718399;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

[data-testid="stImage"] img {
    border-radius: 14px;
    border: 1px solid var(--border);
}

@media (max-width: 768px) {
    .block-container { padding: 1rem 1rem 2rem; }
    .hero { padding: 25px 22px; }
    .hero h1 { font-size: 28px; }
    .section-heading { font-size: 18px; }
}
</style>
""")


# =========================================================
# 2. TAMPILAN DAN INFORMASI APLIKASI
# =========================================================

render_html(f"""
<div class="hero">
    <div class="hero-badge">
        {svg_icon("activity", 14, "#B2F0F5")}
        <span>CLINICAL AI PROTOTYPE</span>
    </div>
    <h1>NEUROSCAN AI</h1>
    <p>
        Brain Tumor MRI Classification System.
        Sistem klasifikasi citra MRI otak menggunakan
        Convolutional Neural Network (CNN) dan EfficientNetB0
        untuk analisis empat kategori citra.
    </p>
</div>
""")


# =========================================================
# 3. KOMPATIBILITAS KERAS
# =========================================================

class CompatibleGlorotUniform(
    tf.keras.initializers.GlorotUniform
):
    """
    Kompatibilitas konfigurasi GlorotUniform
    untuk model yang disimpan dengan parameter
    input_axes dan output_axes.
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
        return {
            "seed": self.seed
        }


CUSTOM_OBJECTS = {
    "GlorotUniform": CompatibleGlorotUniform,
    "keras.initializers>GlorotUniform":
        CompatibleGlorotUniform,
    "keras.src.initializers.random_initializers>GlorotUniform":
        CompatibleGlorotUniform
}


# =========================================================
# 4. FUNGSI MEMUAT MODEL
# =========================================================

@st.cache_resource(show_spinner=False)
def load_models():

    # Memuat CNN
    cnn_model = tf.keras.models.load_model(
        str(MODEL_CNN_PATH),
        custom_objects=CUSTOM_OBJECTS,
        compile=False,
        safe_mode=True
    )

    # Memuat EfficientNetB0
    efficientnet_model = tf.keras.models.load_model(
        str(MODEL_EFFICIENTNET_PATH),
        compile=False,
        safe_mode=True
    )

    return cnn_model, efficientnet_model


# =========================================================
# 5. VALIDASI DAN PEMUATAN MODEL
# =========================================================

section_heading("settings", "Model System Status")

missing_files = []

if not MODEL_CNN_PATH.is_file():
    missing_files.append(MODEL_CNN_PATH.name)

if not MODEL_EFFICIENTNET_PATH.is_file():
    missing_files.append(MODEL_EFFICIENTNET_PATH.name)

if missing_files:

    st.error("File model belum ditemukan!")

    for filename in missing_files:
        st.write(f"- {filename}")

    st.info(
        "Letakkan kedua file model dalam folder yang sama "
        "dengan app.py."
    )

    st.stop()


try:

    with st.spinner("Memuat CNN dan EfficientNetB0..."):

        cnn_model, efficientnet_model = load_models()

    render_html(
        f'<div class="status-ok">{svg_icon("check", 16, "#125B4D")}'
        f'<span>Kedua model berhasil dimuat!</span></div>'
    )

except Exception as e:

    st.error("Gagal memuat model AI.")

    st.markdown("**Informasi error:**")

    st.exception(e)

    st.warning("""
    Periksa kompatibilitas konfigurasi model dengan
    versi TensorFlow dan Keras yang terpasang.
    """)

    st.stop()


# =========================================================
# 6. VALIDASI ARSITEKTUR MODEL
# =========================================================

section_heading("layers", "Model Architecture")

architecture_col1, architecture_col2 = st.columns(2)

with architecture_col1:

    render_html(
        f'<div class="arch-card">'
        f'<div class="arch-title">CNN</div>'
        f'<div class="arch-row"><span class="arch-key">Input</span>'
        f'<span class="arch-val">{cnn_model.input_shape}</span></div>'
        f'<div class="arch-row"><span class="arch-key">Output</span>'
        f'<span class="arch-val">{cnn_model.output_shape}</span></div>'
        f'</div>'
    )

with architecture_col2:

    render_html(
        f'<div class="arch-card">'
        f'<div class="arch-title">EfficientNetB0</div>'
        f'<div class="arch-row"><span class="arch-key">Input</span>'
        f'<span class="arch-val">{efficientnet_model.input_shape}</span></div>'
        f'<div class="arch-row"><span class="arch-key">Output</span>'
        f'<span class="arch-val">{efficientnet_model.output_shape}</span></div>'
        f'</div>'
    )


# Pastikan input dan output model sesuai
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
            f"Output {model_name} tidak sesuai dengan "
            "jumlah empat kelas."
        )
        st.stop()


st.divider()


# =========================================================
# 7. INFORMASI PERBANDINGAN KINERJA
# =========================================================

section_heading("chart", "Model Performance")

col1, col2 = st.columns(2)

with col1:

    render_html(
        f'<div class="model-heading">{svg_icon("brain", 19, "#1686A2")}'
        f'<span>CNN</span></div>'
    )

    st.metric(
        label="Accuracy Pengujian",
        value=f"{CNN_ACCURACY:.2f}%"
    )

    st.progress(CNN_ACCURACY / 100)

    st.caption("Model utama berdasarkan hasil penelitian.")

with col2:

    render_html(
        f'<div class="model-heading">{svg_icon("activity", 19, "#1686A2")}'
        f'<span>EfficientNetB0</span></div>'
    )

    st.metric(
        label="Accuracy Pengujian",
        value=f"{EFFICIENTNET_ACCURACY:.2f}%"
    )

    st.progress(EFFICIENTNET_ACCURACY / 100)

    st.caption("Model pembanding berdasarkan hasil penelitian.")


st.info(
    f"Selisih accuracy pengujian: "
    f"{CNN_ACCURACY - EFFICIENTNET_ACCURACY:.2f} "
    "poin persentase."
)

st.caption(
    "Angka accuracy merupakan hasil pengujian penelitian, "
    "bukan hasil prediksi satu gambar yang diunggah."
)

st.divider()


# =========================================================
# 8. PILIH MODEL KLASIFIKASI
# =========================================================

section_heading("settings", "Classification Settings")

selected_model = st.selectbox(
    "Select classification model:",
    [
        "CNN (Primary Model)",
        "EfficientNetB0 (Comparison Model)"
    ]
)

if selected_model == "CNN (Primary Model)":

    active_model = cnn_model

    st.success("CNN model is active.")

else:

    active_model = efficientnet_model

    st.info("EfficientNetB0 model is active.")


# =========================================================
# 9. UPLOAD CITRA MRI
# =========================================================

st.divider()

section_heading("upload", "MRI Image Upload")

uploaded_file = st.file_uploader(
    "Pilih gambar MRI otak untuk diklasifikasikan:",
    type=["jpg", "jpeg", "png"],
    help="Gunakan citra MRI otak dengan format JPG, JPEG, atau PNG."
)


# =========================================================
# 10. PREPROCESSING CITRA
# =========================================================

def preprocess_image(image):

    # Mengatur orientasi gambar
    image = ImageOps.exif_transpose(image)

    # Mengubah gambar menjadi RGB
    image = image.convert("RGB")

    # Mengubah ukuran gambar
    image = image.resize(
        (IMG_SIZE, IMG_SIZE),
        Image.Resampling.BILINEAR
    )

    # Mengubah gambar menjadi array
    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # Input piksel 0-255.
    # CNN memiliki Rescaling internal sesuai konfigurasi
    # yang terlihat pada model.
    #
    # EfficientNetB0 standar TensorFlow juga memiliki
    # preprocessing Rescaling internal.
    #
    # Pastikan kedua model memang dilatih dengan
    # konfigurasi preprocessing tersebut.

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# =========================================================
# 11. FUNGSI PREDIKSI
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
            "Prediksi menghasilkan nilai tidak valid."
        )

    # Jika output model berupa logits,
    # ubah menjadi probabilitas dengan softmax.
    # Jika sudah berupa probabilitas softmax,
    # pertahankan hasil aslinya.

    if (
        np.any(prediction < 0)
        or np.any(prediction > 1)
        or not np.isclose(np.sum(prediction), 1.0, atol=1e-3)
    ):

        exp_values = np.exp(
            prediction - np.max(prediction)
        )

        prediction = exp_values / np.sum(exp_values)

    return prediction


# =========================================================
# 12. PROSES KLASIFIKASI
# =========================================================

if uploaded_file is not None:

    try:

        # Membaca gambar
        image = Image.open(
            uploaded_file
        )

        image = ImageOps.exif_transpose(
            image
        ).convert("RGB")

        # Preprocessing
        processed_image = preprocess_image(
            image
        )

        # Prediksi
        with st.spinner("Model sedang menganalisis citra MRI..."):

            probabilities = predict_image(
                active_model,
                processed_image
            )

        # Hasil prediksi
        predicted_index = int(
            np.argmax(probabilities)
        )

        predicted_class = CLASS_NAMES[
            predicted_index
        ]

        confidence = float(
            probabilities[predicted_index] * 100
        )

        # =================================================
        # 13. TAMPILAN GAMBAR DAN HASIL
        # =================================================

        st.divider()

        section_heading("activity", "Classification Results")

        col_image, col_result = st.columns(
            [1, 1],
            gap="large"
        )

        with col_image:

            st.markdown("**Citra MRI yang diunggah**")

            st.image(
                image,
                caption="Citra MRI Otak",
                use_container_width=True
            )

            st.caption(
                f"Resolusi gambar: "
                f"{image.width} × {image.height} piksel"
            )

        with col_result:

            st.markdown("**Hasil prediksi model**")

            render_html(
                f'<div class="result-panel">'
                f'<p class="result-kicker">Hasil Prediksi</p>'
                f'<h2 class="result-value">{predicted_class.upper()}</h2>'
                f'<p style="margin:0;color:var(--text);font-size:13.5px;">'
                f'Model: <strong>{selected_model}</strong></p>'
                f'</div>'
            )

            st.metric(
                label="Probabilitas Kelas Terpilih",
                value=f"{confidence:.2f}%"
            )

        # =================================================
        # 14. PROBABILITAS SETIAP KELAS
        # =================================================

        st.divider()

        section_heading("chart", "Class Probability Distribution")

        prob_col1, prob_col2 = st.columns(2, gap="medium")

        for index, class_name in enumerate(CLASS_NAMES):

            probability = float(
                probabilities[index] * 100
            )
            target_col = prob_col1 if index < 2 else prob_col2

            with target_col:

                render_html(
                    f'<div class="prob-card">'
                    f'<div class="prob-header">'
                    f'<span class="prob-label">{class_name.upper()}</span>'
                    f'<span class="prob-pct">{probability:.2f}%</span>'
                    f'</div>'
                    f'</div>'
                )

                st.progress(
                    float(
                        np.clip(
                            probability / 100,
                            0,
                            1
                        )
                    )
                )

        # =================================================
        # 15. RINGKASAN HASIL
        # =================================================

        st.divider()

        section_heading("layers", "Classification Summary")

        result_col1, result_col2, result_col3 = st.columns(3)

        with result_col1:

            st.metric(
                "Model",
                selected_model
            )

        with result_col2:

            st.metric(
                "Prediksi",
                predicted_class.upper()
            )

        with result_col3:

            st.metric(
                "Probabilitas",
                f"{confidence:.2f}%"
            )

        # Peringatan medis
        st.warning("""
        **Perhatian:** Aplikasi ini merupakan prototipe
        penelitian akademik. Hasil klasifikasi bukan
        diagnosis medis dan tidak dapat menggantikan
        pemeriksaan oleh dokter atau tenaga medis.
        """)

    except Exception as e:

        st.error(
            "Terjadi kesalahan saat memproses citra MRI."
        )

        st.exception(e)


# =========================================================
# 16. FOOTER
# =========================================================

st.divider()

render_html("""
<div class="footer">
    <h3>NEUROSCAN AI</h3>
    <p>
        Brain Tumor MRI Classification System
    </p>
    <p>
        Perbandingan Kinerja Convolutional Neural Network (CNN)
        dan EfficientNetB0 dalam Klasifikasi Tumor Otak
        Berdasarkan Citra Magnetic Resonance Imaging (MRI).
    </p>
    <p>
        <b>Proyek Ujian Akhir Semester</b>
    </p>
    <p style="margin-bottom:0;">
        Academic Research Prototype
    </p>
</div>
""")