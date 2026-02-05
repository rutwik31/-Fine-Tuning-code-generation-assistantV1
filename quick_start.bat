@echo off
echo ========================================
echo CODE GENERATION MODEL - QUICK START
echo ========================================
echo.

echo Step 1: Checking setup...
python setup.py
if errorlevel 1 (
    echo.
    echo Setup check failed! Please install requirements first.
    echo Run: pip install -r requirements.txt
    pause
    exit /b 1
)

echo.
echo Step 2: Preparing dataset...
python data_preparation.py
if errorlevel 1 (
    echo.
    echo Data preparation failed!
    pause
    exit /b 1
)

echo.
echo Step 3: Starting training...
echo This will take some time...
python train.py
if errorlevel 1 (
    echo.
    echo Training failed!
    pause
    exit /b 1
)

echo.
echo ========================================
echo SUCCESS! Training complete.
echo ========================================
echo.
echo Ready to test! Run: python inference.py
echo.
pause
