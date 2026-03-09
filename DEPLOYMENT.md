# Deploy Student Performance Prediction for College Use

This guide walks you through pushing the project to GitHub and deploying it online so your classmates/college can use it via a link.

---

## Part 1: Push to GitHub

### Step 1: Install Git (if not installed)
- Download: https://git-scm.com/download/win
- Install with default options

### Step 2: Create GitHub Account
- Go to https://github.com
- Sign up (free)

### Step 3: Create New Repository on GitHub
1. Click **+** (top right) → **New repository**
2. Name: `student-performance-ml`
3. Description: `Student Performance Prediction System for India`
4. Choose **Public**
5. **Do NOT** check "Add a README" (you already have files)
6. Click **Create repository**

### Step 4: Push Your Project
Open **Command Prompt** or **PowerShell** and run:

```cmd
cd c:\Users\DATTA\OneDrive\Desktop\Vedant\student-performance-ml

git init

git add .
git status

git commit -m "Initial commit - Student Performance Prediction System"

git branch -M main

git remote add origin https://github.com/YOUR_USERNAME/student-performance-ml.git

git push -u origin main
```

**Replace `YOUR_USERNAME`** with your actual GitHub username.

When prompted for credentials:
- **Username:** your GitHub username
- **Password:** use a **Personal Access Token** (GitHub no longer accepts passwords)
  - GitHub → Settings → Developer settings → Personal access tokens → Generate new token
  - Give it `repo` scope
  - Copy the token and paste it as the password

---

## Part 2: Deploy on Streamlit Cloud (Free)

### Step 1: Ensure Required Files Are Committed
Your repo must include:
- `app.py`
- `dataset.csv`
- `model.pkl`
- `model_metrics.json`
- `feature_importance.pkl`
- `utils.py`
- `requirements.txt`

If `model.pkl` is missing, run locally first:
```cmd
python setup.py
```
Then:
```cmd
git add model.pkl model_metrics.json feature_importance.pkl dataset.csv
git commit -m "Add model and dataset"
git push
```

### Step 2: Deploy
1. Go to **https://share.streamlit.io**
2. Sign in with **GitHub**
3. Click **New app**
4. Fill in:
   - **Repository:** `YOUR_USERNAME/student-performance-ml`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL:** (optional) e.g. `student-performance-predictor`
5. Click **Deploy**
6. Wait 2–5 minutes for the build

### Step 3: Share Your App
- Your app URL will be: `https://YOUR_APP_NAME.streamlit.app`
- Share this link with classmates – they can use it in a browser without installing anything

---

## Part 3: Use for College

### Share the link
- Post in college group/Teams
- Add to project report or presentation
- Anyone with the link can:
  - Enter student details
  - Get predicted score
  - View analytics and charts
  - Download predictions as CSV

### Custom domain (optional)
- Streamlit Cloud provides a free URL
- You can later add a custom domain if needed

---

## Quick Command Reference

| Task | Command |
|------|---------|
| First-time push | `git init` → `git add .` → `git commit -m "message"` → `git remote add origin URL` → `git push -u origin main` |
| Update and push | `git add .` → `git commit -m "message"` → `git push` |
| Check status | `git status` |
| View remote | `git remote -v` |

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `model.pkl` not found after deploy | Run `python setup.py` locally, then `git add model.pkl model_metrics.json feature_importance.pkl` and push |
| Build fails on Streamlit Cloud | Check `requirements.txt` has all packages; check the build logs on Streamlit Cloud |
| Push rejected | `git pull origin main --rebase` then `git push` |
| Forgot to add model files | Run setup, then `git add model.pkl dataset.csv model_metrics.json feature_importance.pkl` and push |
