# 🎭 Sentiment Analysis with TensorFlow, GloVe & Transformers

An end-to-end sentiment analysis pipeline using **TensorFlow**, **Keras**, **Pandas**, and optional **pre-trained GloVe embeddings** or **Transformers (DistilBERT)** for enhanced accuracy.

---

## 🧠 Overview

This project demonstrates how to build, train, and deploy multiple NLP models for movie review sentiment classification (positive / negative):

1. 🧹 Text Cleaning & Preprocessing  
2. ✍️ Tokenization & Padding with Keras  
3. 🧠 Baseline Model — Embedding + GlobalAveragePooling  
4. 🔁 BiLSTM Model — captures sequential word context  
5. 🌍 GloVe Embedding Integration (pretrained vectors)  
6. 🤗 Transformer Fine-tuning (DistilBERT via Hugging Face)  
7. 💾 Save / Load Model (.keras + tokenizer.json)  
8. 💬 Interactive Prediction Function  

---

## 📊 Dataset

**IMDB Movie Reviews** — loaded via [`tensorflow_datasets`](https://www.tensorflow.org/datasets/catalog/imdb_reviews).

- 25,000 training reviews  
- 25,000 testing reviews  
- Balanced: 50% positive, 50% negative  

---

## 🌍 Using Pre-trained GloVe Embeddings

Enhance your model with **GloVe word vectors** (trained on billions of tokens).

**Steps:**
1. Download `glove.6B.100d.txt` from [https://nlp.stanford.edu/projects/glove/](https://nlp.stanford.edu/projects/glove/)
2. Place it in your working directory.
3. Load and build embedding matrix aligned with your tokenizer.

> 💡 *Tip:* Set `trainable=True` to fine-tune embeddings for better accuracy.

---

## 🤗 Fine-tuning a Transformer (DistilBERT)

For state-of-the-art performance, fine-tune `distilbert-base-uncased` using the **Hugging Face Transformers** library.

✅ **Trainer Features:**
- GPU-optimized training loop  
- Built-in evaluation metrics  
- Easy save / load with `trainer.save_model()`

> 🧩 Recommended for advanced users with GPU (e.g., Google Colab Pro).

---

## 💬 Interactive Prediction

```python
def predict_sentiment(raw_text):
    cleaned = clean_text(raw_text)
    seq = tokenizer.texts_to_sequences([cleaned])
    pad = pad_sequences(seq, maxlen=200)
    prob = model.predict(pad)[0][0]
    label = "😊 Positive" if prob >= 0.5 else "☹️ Negative"
    print(f"{label} (Probability: {prob:.3f})")
```

**Example Output:**
```
😊 Positive (Probability: 0.94)
☹️ Negative (Probability: 0.33)
```

---

## 🧰 Requirements

Install all dependencies with:
```bash
pip install -r requirements.txt
```

---

## 🧪 Folder Structure

```
📂 sentiment_analysis_tf_glove_transformer/
├── sentiment_analysis_tf_glove_transformer_v2.ipynb
├── tokenizer.json
├── sentiment_bilstm.keras
├── requirements.txt
└── README.md
```

---

## 🚀 Next Steps

- 🔧 Add cross-validation with **KerasTuner**
- 📊 Visualize attention weights (for interpretability)
- 🌐 Deploy via **Streamlit** or **Gradio**
- ⚡ Export to **TF-Serving** or **ONNX**

---

## 🏆 Acknowledgements
- [TensorFlow Datasets](https://www.tensorflow.org/datasets)
- [Stanford GloVe](https://nlp.stanford.edu/projects/glove/)
- [Hugging Face Transformers](https://huggingface.co/transformers)
- IMDB Movie Reviews dataset authors.

---

## 📜 License
MIT License © 2025 Vasudha Thorat  
Feel free to fork and build upon this work.
