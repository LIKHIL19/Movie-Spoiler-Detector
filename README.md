# 🎭 SpoilerShield

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python\&logoColor=white)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-NLP-FF6F00)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit\&logoColor=white)](https://streamlit.io/)
[![NLP](https://img.shields.io/badge/NLP-Text%20Classification-8A2BE2)]()
[![Status](https://img.shields.io/badge/Status-Working%20Prototype-brightgreen)]()

**SpoilerShield is an NLP-based movie review analyzer that helps users avoid unwanted plot reveals by detecting spoiler-heavy review content before they read it.**

Instead of depending on users to manually mark spoilers, SpoilerShield automatically evaluates review text and presents a clear spoiler-risk result through an interactive web interface.

---
<img width="1918" height="987" alt="Screenshot 2026-06-14 103048" src="https://github.com/user-attachments/assets/1053f16b-a04c-4988-a400-4fd91b57b56f" />

## 🧠 Why SpoilerShield?

Movie reviews are useful, but they are also risky.

A review can begin with harmless opinions about acting, direction, or music, and suddenly reveal a major death, twist, betrayal, or ending. Spoiler tags are often missing, inconsistent, or ignored completely.

SpoilerShield addresses this problem by using Natural Language Processing and Machine Learning to classify review text as:

* **Safe**
* **Possibly Spoiler**
* **High Spoiler Risk**

The goal is not just to classify text, but to make the result understandable and usable for real people.

---

## ✨ Highlights

*  Detects potential spoilers in movie review text
*  Uses an NLP-based machine learning classifier
*  Provides spoiler probability and confidence score
*  Highlights influential spoiler-indicating terms
*  Includes a full data cleaning and preprocessing workflow
*  Handles class imbalance during model development
*  Evaluated using validation and test datasets
*  Includes a polished Streamlit interface
*  Avoids storing user input or personal data

---

## 🖼 Preview

> Add screenshots here after pushing the UI images.

```text
Movie Review Input
        ↓
Spoiler Risk Prediction
        ↓
Confidence + Probability
        ↓
Highlighted Warning Terms
```

---

##  Core Idea

SpoilerShield treats spoiler detection as a supervised text classification problem.

The system learns from labeled movie reviews and identifies language patterns commonly associated with spoilers, such as reveal-heavy phrasing, ending-related descriptions, plot twist references, character outcomes, and event-specific wording.

The final application presents the result in a user-friendly way rather than exposing raw model output.

---

## 📚 Dataset Overview

The project uses a large labeled movie review dataset containing both spoiler and non-spoiler reviews.

During preparation, the dataset was cleaned, validated, and split into separate training, validation, and test sets.

### Dataset Preparation Includes

* duplicate review removal
* empty and low-quality text filtering
* label normalization
* text normalization
* stratified dataset splitting
* class distribution analysis

The dataset contains two main label categories:

| Label       | Meaning                                                        |
| ----------- | -------------------------------------------------------------- |
| Non-Spoiler | Review does not reveal major plot information                  |
| Spoiler     | Review contains or strongly implies plot-sensitive information |

---

## 🧪 Methodology

The project follows a standard machine learning workflow:

```text
Raw Movie Reviews
        ↓
Dataset Cleaning
        ↓
Text Preprocessing
        ↓
Feature Representation
        ↓
Model Comparison
        ↓
Final Model Selection
        ↓
Evaluation
        ↓
Interactive Application
```

### Development Stages

1. **Dataset Inspection**
   The dataset was first analyzed for missing values, duplicates, label balance, and review length distribution.

2. **Preprocessing**
   Review text was normalized and cleaned to reduce noise while preserving meaningful spoiler-related language.

3. **Class Imbalance Handling**
   Multiple strategies were compared, including class-weighted learning and balanced sampling.

4. **Model Comparison**
   Several classical machine learning models were tested for spoiler classification.

5. **Final Model Selection**
   The best-performing model was selected based on validation and test performance, with focus on spoiler-class recall and F1-score.

6. **Application Layer**
   The trained model was connected to a Streamlit interface for real-time review analysis.

---

## 🤖 Models Explored

The following models were considered during experimentation:

* Logistic Regression
* Linear Support Vector Machine
* Multinomial Naive Bayes
* Random Forest
* Gradient Boosting

The final model was selected based on its balance between interpretability, performance, speed, and reliability.

---

## 🖥 Application Features

The Streamlit application provides:

* movie review input box
* spoiler-risk prediction
* confidence score
* spoiler probability
* safe probability
* risk-level badge
* highlighted spoiler-indicating words
* clean, dark-themed interface
* example inputs for quick testing

The UI is designed to be simple enough for casual users but informative enough for demonstrating the model behavior.

---

## 🏗 Project Structure

```text
SpoilerShield/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── scripts/
│   ├── data_preparation scripts
│   ├── model_training scripts
│   ├── prediction utilities
│   └── Streamlit application
│
├── requirements.txt
└── README.md
```

The repository is organized around a simple research-to-application workflow:
data preparation, experimentation, model training, prediction, and user interface.

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/spoilershield.git
cd spoilershield
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Environment

#### Windows

```bash
venv\Scripts\activate
```

#### macOS / Linux

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run scripts/app.py
```

The app will open locally in the browser.

---

## 🧪 Example Usage

### Safe Review Example

```text
The movie was beautifully shot, the acting was excellent, and the soundtrack added strong emotional depth.
```

Expected result:

```text
Safe / Low Spoiler Risk
```

### Spoiler-Risk Review Example

```text
The ending reveals that the killer was actually the main character's brother, and the final twist changes the entire story.
```

Expected result:

```text
High Spoiler Risk
```

---

## 🔐 Privacy

SpoilerShield is designed as a local prototype.

* User input is processed during prediction
* No user accounts are required
* No review text is stored by the application
* No external API is required for prediction

---

## ⚠️ Limitations

Spoiler detection is difficult because spoilers are not always explicit.

The model may struggle with:

* vague hints
* sarcasm
* indirect references
* heavily contextual spoilers
* reviews requiring knowledge of the movie plot
* subtle emotional foreshadowing

The current version is best at detecting direct spoiler language such as endings, deaths, reveals, twists, identities, and major plot outcomes.

---

## 🛣 Roadmap

* [ ] Sentence-level spoiler highlighting
* [ ] Spoiler-free review generation
* [ ] Better handling of subtle and implicit spoilers
* [ ] Transformer-based model comparison
* [ ] Browser extension prototype
* [ ] User feedback loop
* [ ] Movie-specific context awareness
* [ ] Deployment-ready packaging

---

## 📌 Project Status

SpoilerShield is currently a working NLP prototype with:

* completed dataset preparation
* trained spoiler classification model
* tested evaluation workflow
* working prediction system
* interactive Streamlit UI

Future work will focus on finer-grained sentence-level detection and stronger semantic understanding.

---
