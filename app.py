import os

import joblib
import pandas as pd
import streamlit as st

from preprocess import clean_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="Product Category Classifier", page_icon="🛒", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(BASE_DIR, "model", "best_model.pkl"))
    vectorizer = joblib.load(os.path.join(BASE_DIR, "model", "tfidf_vectorizer.pkl"))
    return model, vectorizer


model, vectorizer = load_artifacts()

EXAMPLES = {
    "Electronics": "Samsung 55 inch 4K smart LED TV with HDMI ports and built-in WiFi",
    "Household": "Stainless steel non-stick frying pan for kitchen, 3 piece cookware set",
    "Books": "A gripping novel by a bestselling author, paperback edition with 400 pages",
    "Clothing & Accessories": "Men's cotton round neck t-shirt, slim fit, available in multiple colours",
}

if "text_input" not in st.session_state:
    st.session_state["text_input"] = ""


def set_example(text):
    st.session_state["text_input"] = text


# ---------- Sidebar ----------
with st.sidebar:
    st.header("About")
    st.write(
        "This app classifies an e-commerce product description into one of "
        "four categories using a TF-IDF text representation and a machine "
        "learning classifier trained on the E-commerce Text Classification dataset."
    )
    st.subheader("Categories")
    for c in model.classes_:
        st.write(f"- {c}")
    st.subheader("Try an example")
    for label, text in EXAMPLES.items():
        st.button(label, on_click=set_example, args=(text,), use_container_width=True)

# ---------- Main page ----------
st.title("🛒 Product Category Classifier")
st.write("Paste a product description and the model will predict its category.")

user_text = st.text_area(
    "Product description",
    key="text_input",
    height=160,
    placeholder="e.g. Wireless bluetooth headphones with noise cancellation...",
)

if st.button("Predict category", type="primary"):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        cleaned = clean_text(user_text)
        if not cleaned.strip():
            st.warning(
                "After cleaning, no usable words were left. "
                "Please enter a longer, more descriptive text."
            )
        else:
            features = vectorizer.transform([cleaned])
            predicted = model.predict(features)[0]
            probabilities = model.predict_proba(features)[0]

            prob_df = (
                pd.DataFrame({"Category": model.classes_, "Confidence": probabilities})
                .sort_values("Confidence", ascending=False)
                .reset_index(drop=True)
            )
            top_conf = prob_df.loc[0, "Confidence"]

            st.success(f"Predicted category: **{predicted}**")
            st.metric("Confidence", f"{top_conf * 100:.1f}%")
            if top_conf < 0.6:
                st.info("The model is not very confident about this prediction.")

            st.subheader("Confidence for each category")
            st.bar_chart(prob_df.set_index("Category")["Confidence"])

            display_df = prob_df.copy()
            display_df["Confidence"] = (display_df["Confidence"] * 100).round(2).astype(str) + "%"
            st.dataframe(display_df, hide_index=True, use_container_width=True)

            with st.expander("See the cleaned text the model used"):
                st.code(cleaned)
