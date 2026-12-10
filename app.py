import re
import joblib
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Intelligent Customer Query System",
    page_icon="💬",
    layout="wide"
)

@st.cache_resource
def load_bundle():
    return joblib.load("customer_query_model.joblib")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

st.title("💬 Intelligent Multi-Domain Customer Query Classification")
st.caption("NLP • Machine Learning • Intent Detection • Department Routing")

try:
    bundle = load_bundle()
except Exception:
    st.error("Model file not found. Run the Colab notebook and place customer_query_model.joblib beside app.py.")
    st.stop()

model = bundle["model"]
intent_to_category = bundle["intent_to_category"]
intent_to_response = bundle["intent_to_response"]
category_to_department = bundle["category_to_department"]
threshold = bundle.get("confidence_threshold", 0.40)

with st.sidebar:
    st.header("Project information")
    st.write("Selected model:", bundle.get("best_model_name", "Saved classifier"))
    st.write("Dataset:", bundle.get("dataset_id", "Bitext customer support"))
    st.info("The model predicts only among the intents represented in its training dataset. Low scores should be reviewed by a human.")
    st.caption("The model score is not a guarantee or calibrated certainty.")

st.subheader("Submit a customer query")
query = st.text_area(
    "Customer message",
    placeholder="Example: I have not received my refund yet...",
    height=130
)

if st.button("Classify query", type="primary"):
    cleaned = clean_text(query)
    if not cleaned:
        st.warning("Please enter a customer query.")
    else:
        intent = model.predict([cleaned])[0]
        scores = model.predict_proba([cleaned])[0]
        classes = model.named_steps["classifier"].classes_
        order = scores.argsort()[::-1][:3]
        score = float(scores[order[0]])
        category = intent_to_category.get(intent, "OTHER")
        department = category_to_department.get(
            str(category).upper(), "General Customer Support"
        )

        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted intent", str(intent).replace("_", " ").title())
        c2.metric("Category", str(category).replace("_", " ").title())
        c3.metric("Model score", f"{score:.1%}")

        st.write("**Suggested support department:**", department)
        if score < threshold:
            st.warning("Low model score: send this query for human review. Do not auto-route.")
        else:
            st.success("Suggested route generated. Review before taking action.")

        st.write("**Top three intent predictions**")
        top_df = pd.DataFrame([
            {"Intent": str(classes[i]), "Model score": float(scores[i])}
            for i in order
        ])
        st.dataframe(top_df, use_container_width=True, hide_index=True)

        st.write("**Suggested response template (review before sending)**")
        st.info(intent_to_response.get(
            intent,
            "Thank you for contacting us. A support representative will review your request."
        ))

st.divider()
st.caption(
    "Research / internship demonstration only. The training dataset is described by its publisher "
    "as hybrid synthetic data. Validate on representative, consented real-world examples before deployment."
)
