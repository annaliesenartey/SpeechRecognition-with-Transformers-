# Advanced Speech Recognition: From-Scratch Transformers & SOTA Domain Adaptation

This repository demonstrates the development of an end-to-end Automatic Speech Recognition (ASR) system. The project bridges the gap between fundamental architectural understanding,building a **Transformer from scratch**, and industry-standard application—fine-tuning **OpenAI’s Whisper** and **Meta’s Wav2Vec2** for specialized medical and African-context datasets.

## Project Context: The "Ayamra" Medical Initiative
In many African clinical settings, doctors spend significant time on manual documentation. This project was developed to create a high-accuracy transcription tool for **Ayamra**, a network of African hospitals. The goal is to accurately transcribe medical dictations, accounting for:
* **Diverse African Accents:** Leveraging the `AfriSpeech-200` dataset.
* **Clinical Terminology:** Adapting models to handle complex medical vocabulary.
* **Architectural Efficiency:** Comparing custom-built models against pre-trained SOTA (State-of-the-Art) transformers.

---

##  Key Features

### 1. Transformer Implementation "From Scratch"
A deep dive into the `Attention is All You Need` architecture.
* **Encoder/Decoder Layers:** Full implementation of multi-head self-attention and cross-attention.
* **Positional Encoding:** Sinusoidal encodings to provide temporal context to the model.
* **Optimization:** Custom training loops with label smoothing and Adam optimization.

### 2. SOTA Fine-Tuning (Whisper & Wav2Vec2)
Leveraging transfer learning for high-performance ASR.
* **OpenAI Whisper:** Fine-tuned on `AfriSpeech-200` for robust multilingual and multi-accent performance.
* **Wav2Vec2 Framework:** Exploration of self-supervised representations for low-resource speech.
* **Medical Domain Adaptation:** Focused training on clinical audio samples to minimize Word Error Rate (WER) in healthcare contexts.

### 3. Comprehensive Evaluation Suite
* **Quantitative Metrics:** Detailed tracking of **WER** (Word Error Rate), **CER** (Character Error Rate), and **BLEU** scores.
* **Qualitative Analysis:** Comparison of ground-truth transcripts vs. model predictions to identify phonological edge cases.

---

## 🛠 Tech Stack
* **Language:** Python 3.11
* **Deep Learning:** PyTorch / TensorFlow
* **Libraries:** Hugging Face `transformers`, `datasets`, `torchaudio`, `evaluate`
* **Infrastructure:** Optimized for T4 GPU acceleration (Google Colab/Kaggle)

---

##  Repository Structure
```text
├── transformer_from_scratch.ipynb       # Manual implementation of Transformer layers
├── pre-trained-transformer-whisper.ipynb # Fine-tuning workflow for Whisper & Wav2Vec2
├── Final_Project_Report.pdf             # Detailed research and sociotechnical analysis
└── README.md                            # Project overview and documentation
