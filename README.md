# Intelligent Multi-Domain Customer Query Classification and Routing System

## Contents
- `Intelligent_Multi_Domain_Customer_Query_Classification.ipynb` — Google Colab notebook. Downloads the dataset online, preprocesses it, compares models, evaluates on a held-out test split, builds routing and saves model artifacts.
- `app.py` — Streamlit user interface. Run after exporting the trained model artifact from Colab.
- `requirements.txt` — application dependencies.

## Run in Google Colab
1. Upload/open the `.ipynb` notebook in Google Colab.
2. Run cells from top to bottom. Internet access is required for the dataset download.
3. The final cells save and download `customer_query_model.joblib` inside a ZIP of model/evaluation artifacts.
4. Extract the ZIP and place `customer_query_model.joblib` in the same folder as `app.py`.

## Run the web application locally
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Dataset and attribution
Bitext Customer Support LLM Chatbot Training Dataset:
https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset

The Hugging Face dataset page lists the license as CDLA-Sharing-1.0. The publisher describes the corpus as hybrid synthetic data, with 26,872 examples, 27 intents and 10 categories. Review the dataset license and retain attribution before redistributing any dataset-derived materials.

## Important limitations
This is a multi-domain customer-support intent demonstration using shared intents selected from a collection of vertical-specific datasets. It is not a universal classifier for every industry. Its label set is fixed; add representative labeled data and an out-of-scope detector before real use. The displayed top-class score is not a calibrated probability. Human review is required for uncertain or sensitive requests.
