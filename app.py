
import streamlit as st
import numpy as np
import tensorflow as tf
import time

from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps, UnidentifiedImageError
from pathlib import Path

from tensorflow.keras.applications import xception
from tensorflow.keras.models import load_model

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Bird Image Classification System",
    page_icon="🐦",
    layout="centered",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. CUSTOM FRONTEND STYLING
# =====================================================

st.markdown("""
<style>

.main-title {
    text-align: center;
    font-size: 34px;
    font-weight: bold;
    color: #16803c;
}

.subtitle {
    text-align: center;
    color: #777777;
    font-size: 16px;
}

.result-card {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    background-color: rgba(128,128,128,0.08);
    margin-top: 15px;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. APPLICATION HEADER
# =====================================================

st.markdown(
    '<div class="main-title">Bird Image Classifier</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'An AI-powered system for identifying birds in images'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

st.write(
    "Upload an image to determine whether it contains "
    "a bird or does not contain a bird."
)

# =====================================================
# 4. MODEL FILE LOCATIONS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

FEATURE_MODEL_PATH = (
    BASE_DIR / "xception_feature_extractor.keras"
)

CLASSIFIER_MODEL_PATH = (
    BASE_DIR / "bird_feature_classifier.keras"
)

# =====================================================
# 5. LOAD MODELS ONLY ONCE
# =====================================================


@st.cache_resource(show_spinner="Downloading and loading AI models...")
def load_models():

    repo_id = "nguono042/Bird_Classifier_App"

    # Download Xception feature extractor
    feature_path = hf_hub_download(
        repo_id=repo_id,
        filename="xception_feature_extractor.keras"
    )

    # Download trained classifier
    classifier_path = hf_hub_download(
        repo_id=repo_id,
        filename="bird_feature_classifier.keras"
    )

    # Load both models
    feature_extractor = load_model(
        feature_path,
        compile=False
    )

    classifier = load_model(
        classifier_path,
        compile=False
    )

    return feature_extractor, classifier
try:

    feature_extractor, classifier = load_models()

    st.sidebar.success("AI models loaded successfully")

except Exception as e:

    st.error(f"Model loading failed: {e}")
    st.stop()

# =====================================================
# 6. IMAGE PREPROCESSING FUNCTION
# =====================================================

def preprocess_image(image):

    # Correct image orientation
    image = ImageOps.exif_transpose(image)

    # Convert image to RGB
    image = image.convert("RGB")

    # Resize to match the training input dimensions
    image = image.resize(
        (73, 73),
        Image.Resampling.BILINEAR
    )

    # Convert to NumPy array
    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # Add batch dimension
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # Apply Xception preprocessing
    image_array = xception.preprocess_input(
        image_array
    )

    return image_array

# =====================================================
# 7. IMAGE PREDICTION FUNCTION
# =====================================================

def classify_image(image):

    start_time = time.perf_counter()

    # Preprocess image
    images = preprocess_image(image)

    preprocessing_end = time.perf_counter()

    # Extract Xception features
    features = feature_extractor(
        images,
        training=False
    )

    feature_end = time.perf_counter()

    # Classify extracted features
    result = classifier(
        features,
        training=False
    )

    prediction_end = time.perf_counter()

    # Extract probability
    probability = float(
        np.asarray(result)[0][0]
    )

    # Determine class
    if probability > 0.5:

        prediction = "BIRD"

        confidence = probability * 100

    else:

        prediction = "NOT BIRD"

        confidence = (1 - probability) * 100

    # Measure execution time
    timings = {

        "Preprocessing": (
            preprocessing_end - start_time
        ),

        "Feature extraction": (
            feature_end - preprocessing_end
        ),

        "Classification": (
            prediction_end - feature_end
        ),

        "Total prediction": (
            prediction_end - start_time
        )
    }

    return prediction, probability, confidence, timings

# =====================================================
# 8. IMAGE UPLOAD SECTION
# =====================================================

st.divider()

st.subheader("Upload Image")

uploaded_file = st.file_uploader(

    "Choose an image from your device",

    type=["jpg", "jpeg", "png"],

    help="Supported formats: JPG, JPEG and PNG"

)

# =====================================================
# 9. DISPLAY AND CLASSIFY IMAGE
# =====================================================

if uploaded_file is not None:

    try:

        # Read uploaded image
        img = Image.open(uploaded_file)

        img = ImageOps.exif_transpose(img).convert("RGB")

        st.subheader("Image Preview")

        st.image(
            img,
            caption="Selected image",
            use_container_width=True
        )

        st.write("")

        # Classification button
        if st.button(
            "🔍 Classify Image",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Analysing image..."):

                prediction, probability, confidence, timings = (
                    classify_image(img)
                )

            # Save prediction in session state
            st.session_state["prediction"] = prediction

            st.session_state["probability"] = probability

            st.session_state["confidence"] = confidence

            st.session_state["timings"] = timings

        # Display results
        if "prediction" in st.session_state:

            st.divider()

            st.subheader("Classification Results")

            prediction = st.session_state["prediction"]

            probability = st.session_state["probability"]

            confidence = st.session_state["confidence"]

            timings = st.session_state["timings"]

            if prediction == "BIRD":

                st.success(
                    "The image is classified as BIRD."
                )

            else:

                st.warning(
                    "The image is classified as NOT BIRD."
                )

            # Confidence metric
            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            # Probability distribution
            st.write("### Prediction Probabilities")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Bird",
                    f"{probability * 100:.2f}%"
                )

            with col2:

                st.metric(
                    "Not Bird",
                    f"{(1 - probability) * 100:.2f}%"
                )

            st.write("Bird probability")

            st.progress(
                float(probability)
            )

            # Performance information
            st.divider()

            st.subheader("Model Performance")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Feature Extraction",
                    f"{timings['Feature extraction']:.3f}s"
                )

            with col2:

                st.metric(
                    "Total Prediction",
                    f"{timings['Total prediction']:.3f}s"
                )

            with st.expander("View detailed processing time"):

                for stage, duration in timings.items():

                    st.write(
                        f"**{stage}:** {duration:.4f} seconds"
                    )

            st.info(
                "Classification performed using your trained "
                "Xception feature extractor and neural network."
            )

    except (UnidentifiedImageError, OSError, ValueError):

        st.error(
            "Unable to process this image. "
            "Please upload a valid JPG, JPEG or PNG image."
        )

    except Exception as e:

        st.error(f"Classification failed: {e}")

# =====================================================
# 10. SIDEBAR INFORMATION
# =====================================================

with st.sidebar:

    st.title("About the System")

    st.write(
        "This application uses deep learning to classify "
        "images into two categories."
    )

    st.markdown("""
    **Classification Categories**

    -  Bird
    - Not Bird

    **Model Architecture**

    - Xception feature extractor
    - Custom neural network classifier

    **Input Image**

    - 73 × 73 pixels
    - RGB format

    **Processing**

    - Image preprocessing
    - Feature extraction
    - Binary classification
    """)

    st.divider()

    st.caption(
        "Bird Image Classification System | "
        "Powered by TensorFlow and Streamlit"
    )
