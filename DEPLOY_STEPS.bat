@echo off
echo ========================================
echo  Student Performance - Deploy to GitHub
echo ========================================
echo.
echo STEP 1: Create repo on GitHub first!
echo   1. Open: https://github.com/new
echo   2. Repository name: student-performance-ml
echo   3. Public, then Create repository
echo   4. DO NOT add README
echo.
pause

cd /d "%~dp0"

echo.
echo Adding all files...
git add .
git status

echo.
echo Committing...
git commit -m "Student Performance Prediction - college ready" 2>nul || echo (nothing new to commit)

echo.
echo Setting remote...
git remote remove origin 2>nul
set /p GITHUB_USER=Enter your GitHub username: 
git remote add origin https://github.com/%GITHUB_USER%/student-performance-ml.git

echo.
echo Pushing to GitHub...
git push -u origin main

if %ERRORLEVEL%==0 (
    echo.
    echo SUCCESS! Now deploy:
    echo   1. Go to: https://share.streamlit.io
    echo   2. Sign in with GitHub
    echo   3. New app ^> Repo: %GITHUB_USER%/student-performance-ml, File: app.py
    echo   4. Deploy!
) else (
    echo.
    echo Push failed. Check:
    echo   - Repo exists at github.com/%GITHUB_USER%/student-performance-ml
    echo   - You are logged in (Git Credential Manager)
)

echo.
pause
