
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import json

from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

# Load model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("best_plant_model.keras")


# Load class names from JSON
with open("class_indices.json", "r") as file:
    class_indices = json.load(file)

class_names = [
    name for name, index in sorted(
        class_indices.items(),
        key=lambda item: item[1]
    )
]


# Grad-CAM function
def make_gradcam_heatmap(img_array, model, last_conv_layer_name):

    base_model = model.get_layer("mobilenetv2_1.00_224")

    grad_model = tf.keras.models.Model(
        inputs=base_model.inputs,
        outputs=[
            base_model.get_layer(last_conv_layer_name).output,
            base_model.output
        ]
    )

    with tf.GradientTape() as tape:

        conv_outputs, features = grad_model(
            img_array,
            training=False
        )

        x = model.get_layer("global_average_pooling2d")(features)
        x = model.get_layer("dropout")(x, training=False)
        predictions = model.get_layer("dense")(x)

        class_index = tf.argmax(predictions[0])
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_grads,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()


# Sidebar navigation
st.sidebar.title("🌿 Plant Disease AI")

page = st.sidebar.radio(
    "Navigation",
    ["Disease Detection", "Model Performance"]
)


# PAGE 1: DISEASE DETECTION
if page == "Disease Detection":

    st.title("🌿 Plant Disease Detection")

    st.write(
        "Upload a plant leaf image to identify its disease."
    )

    st.write(
        f"Model supports {len(class_names)} disease classes."
    )

    uploaded_file = st.file_uploader(
        "Choose a leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Leaf",
            width="stretch"
        )

        if st.button("Predict Disease"):

            model = load_model()

            resized_image = image.resize((224, 224))

            image_array = np.array(resized_image) / 255.0

            image_array = np.expand_dims(
                image_array,
                axis=0
            ).astype(np.float32)

            prediction = model.predict(
                image_array,
                verbose=0
            )[0]

            top_indices = np.argsort(prediction)[-3:][::-1]

            st.success("Prediction completed!")

            st.subheader("Top 3 Predictions")

            for index in top_indices:

                disease = class_names[index]
                confidence = float(prediction[index])

                readable_name = disease.replace(
                    "___", " - "
                ).replace("_", " ")

                st.write(f"**{readable_name}**")
                st.progress(confidence)

                st.write(
                    f"Confidence: {confidence * 100:.2f}%"
                )

            # Grad-CAM
            st.subheader("🔥 Grad-CAM Heatmap")

            heatmap = make_gradcam_heatmap(
                image_array,
                model,
                "Conv_1"
            )

            heatmap = cv2.resize(heatmap, (224, 224))
            heatmap = np.uint8(255 * heatmap)

            heatmap_color = cv2.applyColorMap(
                heatmap,
                cv2.COLORMAP_JET
            )

            original_image = np.array(resized_image)

            superimposed_image = cv2.addWeighted(
                original_image,
                0.6,
                heatmap_color,
                0.4,
                0
            )

            st.image(
                superimposed_image,
                caption="Grad-CAM: Model Attention Area",
                width="stretch"
            )

            st.info(
                "This prediction is indicative and is not a "
                "definitive agricultural diagnosis."
            )


# PAGE 2: MODEL PERFORMANCE
elif page == "Model Performance":

    st.title("📊 Model Performance Dashboard")

    st.subheader("Model Accuracy")

    col1, col2 = st.columns(2)

    col1.metric("Validation Accuracy", "94.86%")
    col2.metric("Training Accuracy", "95.85%")

    st.divider()

    st.subheader("Classification Metrics")

    metric_data = {
        "Metric": ["Precision", "Recall", "F1-Score"],
        "Macro Average": [0.94, 0.92, 0.93],
        "Weighted Average": [0.95, 0.95, 0.95]
    }

    st.table(metric_data)

    st.divider()

    st.subheader("Confusion Matrix")

    st.image(
        "confusion_matrix.png",
        caption="38-Class Plant Disease Confusion Matrix",
        width="stretch"
    )

    st.info(
        "Results are from the validation split of the "
        "PlantVillage dataset. Real-world performance may vary."
    )
