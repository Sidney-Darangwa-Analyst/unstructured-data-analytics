# unstructured-data-analytics
Unstructured data Analytics
# Unstructured Data Analytics — NLP & LLM Pipeline Portfolio

Graduate coursework portfolio from MISY436: Unstructured Data Analytics 
at the University of Delaware (Spring 2026).

This repository contains Python notebooks covering the full NLP and 
LLM pipeline — from raw text extraction to classification, 
topic modeling, and multi-model API integration.

---

## Key Notebooks

### SEC_Letters_LDA.ipynb — LDA on SEC Comment Letters
Applies spaCy parsing and LDA topic modeling to 5,352 SEC regulatory 
letters — including document-term vectorization, model evaluation, 
and word-cloud topic inspection.

### SEC_Letters_BERTopic.ipynb — BERTopic on SEC Comment Letters
Trains and evaluates BERTopic models on SEC letters, using topic 
probabilities as document associations and comparing multiple model 
configurations.

### Gemini_LLM_API_Calls.ipynb — LLM API Integration
Implements Gemini/LangChain API calls for text analysis tasks, 
demonstrating prompt engineering, classification, structured output, 
and result formatting.

### TF_IDF_spaCy_NER.ipynb — TF-IDF, spaCy & Named Entity Recognition
Covers TF-IDF document-term matrices, spaCy tokenization and POS 
tagging, and NER on JPMorgan earnings call text — including country 
mention analysis from the 2025 Q4 transcript.

### LDA_BERTopic_Topic_Modeling.ipynb — LDA & BERTopic Topic Modeling
Applies LDA and BERTopic to JPMorgan earnings call transcripts using 
spaCy, CountVectorizer, and sklearn. Evaluates optimal topic counts 
using coherence and perplexity metrics across Management Discussion, 
Q&A, and Answer sections.

### Recommenders_Social_Networks_Computer_Vision.ipynb — Recommenders, Networks & CV
Implements content-based and collaborative filtering movie recommenders, 
Marvel Universe social network metrics, and computer vision tasks 
including a facial authentication workflow.

### 11_2_Social_Networks.ipynb — Social Network Analysis
Graph-based network analysis using Python — node relationships, 
centrality measures, and community detection.

### 12_2_Computer_Vision.ipynb — CNN & YOLO Image Classification
Image classification using YOLO and CNNs — object detection 
and visual recognition pipelines.

---

## Technical Stack
- Python (Pandas, Polars, NumPy, Scikit-Learn, spaCy)
- LLM APIs: Gemini (Google), OpenAI-compatible
- NLP: LDA, BERTopic, NER, Sentiment Analysis, Text Classification
- Visualization: Matplotlib, Seaborn, WordCloud
- Environment: Google Colab

---

## Author
Sidney Munetsi Darangwa
MS Business Analytics and Information Management
University of Delaware | dsidneym@udel.edu
