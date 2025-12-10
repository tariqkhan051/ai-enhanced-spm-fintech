# AI-Enhanced Software Project Management in FinTech
### Balancing Speed, Reliability, and Risk with Machine Learning & Streamlit Dashboard

This repository contains the source code developed for the MS thesis **“AI-Enhanced Software Project Management in Fintech: Balancing Speed, Reliability, and Risk in Rapid Development Cycles.”**  
The project integrates machine learning models with an interactive dashboard to help project managers monitor **speed**, **reliability**, and **risk** in software development workflows.

---

## 🚀 Features

- **Automated Data Preprocessing**  
  Cleans and transforms datasets (public + optional GitLab metadata).

- **Machine Learning Models**  
  - Sprint performance prediction (Speed)  
  - Defect prediction (Reliability)  
  - CI/CD failure prediction (Risk)  
  Generates confusion matrices, ROC curves, and feature importance plots.

- **Interactive Dashboard (Streamlit)**  
  Real-time visualization of:
  - KPIs  
  - Risk indicators  
  - Velocity metrics  
  - Data summaries  
  - Model outputs  
  - Predictive alerts  

- **Optional Organizational Data Integration**  
  Scripts available for fetching anonymized GitLab issues & pipelines.

---

## 📁 Repository Structure

```
/code
    preprocess_data.py
    ml_modeling.py
    dashboard.py
    fetch_gitlab_issues.py
    fetch_gitlab_pipelines.py

/docs
    dashboard_screenshots/
    model_figures/

/data
    raw/
    processed/

README.md
requirements.txt
```

---

## 🔧 Setup

### 1. Clone the repository

```
git clone https://github.com/your-username/ai-enhanced-spm-fintech.git
cd ai-enhanced-spm-fintech
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

### 3. Add datasets

Place datasets inside:

```
/data/raw/
```

### 4. Run preprocessing

```
python code/preprocess_data.py
```

### 5. Train models

```
python code/ml_modeling.py
```

### 6. Launch dashboard

```
streamlit run code/dashboard.py
```

---

## 🔐 Important Notes

- No confidential or proprietary data is included.
- Do not commit GitLab tokens or sensitive files.
- Organizational data must remain local and anonymized.

---

## 📘 Related Thesis Work

This repository supports the MS thesis submitted to:  
**FAST – National University of Computer & Emerging Sciences**

---

## 📄 License

Academic and educational use only.
