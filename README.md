# 🎓 Student Performance Prediction System (India)

A **production-ready ML web application** that predicts students' final exam scores based on study habits, family background, and learning environment. Built for the Indian education context.

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.2+-orange)

---

## ✨ Features

- **Predict Final Exam Score** – Input study habits & get a predicted score (0–100)
- **Performance Categories** – Poor (0–40), Average (41–60), Good (61–80), Excellent (81–100)
- **Confidence Range** – Prediction uncertainty based on model R²
- **Analytics Dashboard** – Average, min, max scores at a glance
- **Interactive Charts** – Feature importance, scatter plots, correlation heatmap, score distribution
- **Dataset Preview** – Browse the synthetic dataset
- **Download Predictions** – Export your predictions as CSV
- **Gen Z Design** – Modern, colorful, professional UI

---

## 🛠 Tech Stack

| Component    | Technology          |
|-------------|---------------------|
| Frontend    | Streamlit           |
| ML Framework| scikit-learn        |
| Data        | Pandas, NumPy       |
| Visualization| Matplotlib, Seaborn |
| Model Storage| Joblib             |

---

## 📁 Project Structure

```
student-performance-ml/
├── dataset.csv            # Synthetic student data (generated)
├── generate_dataset.py    # Creates dataset.csv
├── train_model.py         # Preprocessing + ML training
├── setup.py               # One-click: dataset + model
├── run_app.bat            # Windows: auto-train + run app
├── model.pkl              # Saved best model (after training)
├── model_metrics.json     # Model comparison metrics
├── feature_importance.pkl # Feature importance (after training)
├── utils.py               # Helper functions
├── app.py                 # Streamlit web app
├── requirements.txt       # Dependencies
└── README.md
```

---

## 🚀 Installation

### 1. Clone or download the project

```bash
git clone https://github.com/yourusername/student-performance-ml.git
cd student-performance-ml
```

### 2. Create virtual environment (recommended)

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate dataset & train model

**Option A – One command:**
```bash
python setup.py
```

**Option B – Step by step:**
```bash
python generate_dataset.py
python train_model.py
```

### 5. Run the Streamlit app

```bash
python -m streamlit run app.py
```

**Windows:** If `streamlit` is not recognized, always use `python -m streamlit run app.py`.

**Double-click alternative:** Run `run_app.bat` (trains model if missing, then starts app).

Open your browser at **http://localhost:8501**.

### Troubleshooting

| Issue | Solution |
|-------|----------|
| Blank screen / app stuck | Fixed: App uses `matplotlib.use("Agg")` to prevent Windows blocking. Ensure you have the latest `app.py`. |
| `streamlit` not recognized | Use `python -m streamlit run app.py` instead. |
| Model not found | Run `python setup.py` (takes 1-2 min for training). |
| Port 8501 in use | Run `python -m streamlit run app.py --server.port 8502` |

---

## 🧠 How the ML Model Works

1. **Data** – 800 synthetic student records with 10 features
2. **Preprocessing**
   - Categorical encoding: `internet_access`, `parental_education_level`, `extra_coaching_classes`
   - Feature scaling with `StandardScaler`
3. **Models** – Linear Regression, Random Forest, Gradient Boosting
4. **Evaluation** – MAE, RMSE, R²
5. **Best Model** – Automatically selected and saved as `model.pkl`

### Simulated Patterns

- More study hours → higher score  
- Higher attendance → higher score  
- Extra coaching → slight boost  
- More social media → lower score  
- Higher parental education → small positive effect  

---

## 📸 Screenshots

_Add screenshots of your app here for portfolio impact._

---

## 🌐 Deploy for College Use (Free)

**Full guide:** See [DEPLOYMENT.md](DEPLOYMENT.md) for step-by-step instructions.

### Quick summary

1. **Push to GitHub:**
   ```bash
   cd student-performance-ml
   git init
   git add .
   git commit -m "Student Performance Prediction System"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/student-performance-ml.git
   git push -u origin main
   ```

2. **Deploy on Streamlit Cloud:**
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Sign in with GitHub → **New app**
   - Repository: `YOUR_USERNAME/student-performance-ml`, Main file: `app.py`
   - Click **Deploy** → get a public URL (e.g. `https://student-performance-ml.streamlit.app`)

3. **Share the link** with classmates – no installation required.

---

## 🔮 Future Improvements

- [ ] Add more features (school type, medium of instruction)
- [ ] Use real Indian education datasets
- [ ] Implement model versioning
- [ ] Add user feedback for model improvement
- [ ] Support multiple exam boards (CBSE, ICSE, State boards)
- [ ] Dark/light theme toggle

---

## 📄 License

MIT License – feel free to use for learning and portfolio.

---

*Built with ❤️ for students | ML Portfolio Project*
