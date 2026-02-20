# 🔧 Complete Installation Guide

## System Requirements

### Minimum Requirements
- **Operating System**: Windows 10+, macOS 10.14+, or Linux
- **Python**: 3.8 or higher
- **RAM**: 4GB
- **Disk Space**: 500MB free
- **Browser**: Chrome, Firefox, Safari, or Edge (latest version)
- **Internet**: Required for initial package installation

### Recommended Requirements
- **Python**: 3.9 or 3.10
- **RAM**: 8GB or more
- **Disk Space**: 1GB free
- **Screen Resolution**: 1920x1080 or higher

## Step-by-Step Installation

### Step 1: Verify Python Installation

#### Check Python Version
```bash
python --version
```

**Expected output**: `Python 3.8.x` or higher

#### If Python is not installed:

**Windows:**
1. Download from [python.org](https://www.python.org/downloads/)
2. Run installer
3. ✅ Check "Add Python to PATH"
4. Click "Install Now"

**macOS:**
```bash
# Using Homebrew
brew install python@3.10
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt update
sudo apt install python3.10 python3-pip
```

### Step 2: Download the Project

#### Option A: Clone with Git
```bash
git clone <repository-url>
cd heart-disease-prediction
```

#### Option B: Download ZIP
1. Download the project ZIP file
2. Extract to a folder
3. Open terminal/command prompt in that folder

### Step 3: Create Virtual Environment (Recommended)

#### Why use a virtual environment?
- Isolates project dependencies
- Prevents version conflicts
- Easy to manage and clean up

#### Create and activate:

**Windows:**
```bash
# Create virtual environment
python -m venv venv

# Activate
venv\Scripts\activate
```

**macOS/Linux:**
```bash
# Create virtual environment
python3 -m venv venv

# Activate
source venv/bin/activate
```

**You should see `(venv)` in your terminal prompt**

### Step 4: Install Dependencies

#### Install all required packages:
```bash
pip install -r requirements.txt
```

#### Verify installation:
```bash
pip list
```

**You should see:**
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- streamlit
- plotly

#### If installation fails:

**Try updating pip first:**
```bash
python -m pip install --upgrade pip
```

**Then install again:**
```bash
pip install -r requirements.txt
```

**Or install packages individually:**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit plotly
```

### Step 5: Get the Dataset

#### Option A: Download from Kaggle (Recommended)

1. Go to [Kaggle Heart Disease Dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)
2. Click "Download"
3. Extract the CSV file
4. Rename to `heart.csv`
5. Place in project folder

#### Option B: Generate Sample Data (For Testing)

```bash
python generate_sample_data.py
```

This creates a `heart.csv` file with 300 sample records.

### Step 6: Test Installation

#### Test Python imports:
```bash
python -c "import streamlit; import plotly; import sklearn; print('✅ All packages installed successfully!')"
```

#### Test Streamlit:
```bash
streamlit hello
```

This should open a demo in your browser.

### Step 7: Launch the Dashboard

#### Start the dashboard:
```bash
streamlit run dashboard.py
```

#### Or use launcher scripts:

**Windows:**
```bash
run_dashboard.bat
```

**Linux/Mac:**
```bash
chmod +x run_dashboard.sh
./run_dashboard.sh
```

#### Expected output:
```
You can now view your Streamlit app in your browser.

Local URL: http://localhost:8501
Network URL: http://192.168.x.x:8501
```

### Step 8: Verify Everything Works

1. Dashboard opens in browser ✅
2. Upload `heart.csv` file ✅
3. Click "Load & Process Data" ✅
4. Click "Clean Data" ✅
5. Click "Train Models" ✅
6. Explore all tabs ✅

## Platform-Specific Instructions

### Windows Installation

#### Using Command Prompt:
```cmd
# Navigate to project folder
cd C:\path\to\heart-disease-prediction

# Create virtual environment
python -m venv venv

# Activate
venv\Scripts\activate

# Install packages
pip install -r requirements.txt

# Run dashboard
streamlit run dashboard.py
```

#### Using PowerShell:
```powershell
# Navigate to project folder
cd C:\path\to\heart-disease-prediction

# Create virtual environment
python -m venv venv

# Activate (may need to enable scripts)
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
venv\Scripts\Activate.ps1

# Install packages
pip install -r requirements.txt

# Run dashboard
streamlit run dashboard.py
```

### macOS Installation

```bash
# Navigate to project folder
cd ~/path/to/heart-disease-prediction

# Create virtual environment
python3 -m venv venv

# Activate
source venv/bin/activate

# Install packages
pip install -r requirements.txt

# Run dashboard
streamlit run dashboard.py
```

### Linux Installation

#### Ubuntu/Debian:
```bash
# Install Python and pip
sudo apt update
sudo apt install python3.10 python3-pip python3-venv

# Navigate to project folder
cd ~/path/to/heart-disease-prediction

# Create virtual environment
python3 -m venv venv

# Activate
source venv/bin/activate

# Install packages
pip install -r requirements.txt

# Run dashboard
streamlit run dashboard.py
```

#### Fedora/RHEL:
```bash
# Install Python
sudo dnf install python3 python3-pip

# Follow same steps as Ubuntu
```

## Troubleshooting Installation

### Issue: "python: command not found"

**Solution:**
- Windows: Reinstall Python with "Add to PATH" checked
- macOS/Linux: Use `python3` instead of `python`

### Issue: "pip: command not found"

**Solution:**
```bash
# Windows
python -m ensurepip --upgrade

# macOS/Linux
python3 -m ensurepip --upgrade
```

### Issue: "Permission denied"

**Solution:**
```bash
# Don't use sudo with pip in virtual environment
# If outside venv, use --user flag
pip install --user -r requirements.txt
```

### Issue: Package installation fails

**Solution:**
```bash
# Update pip
pip install --upgrade pip setuptools wheel

# Try again
pip install -r requirements.txt

# Or install one by one
pip install pandas
pip install numpy
# ... etc
```

### Issue: "Port 8501 already in use"

**Solution:**
```bash
# Use different port
streamlit run dashboard.py --server.port 8502

# Or kill existing process
# Windows:
netstat -ano | findstr :8501
taskkill /PID <PID> /F

# Linux/Mac:
lsof -ti:8501 | xargs kill -9
```

### Issue: Virtual environment won't activate

**Solution:**

**Windows PowerShell:**
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

**Windows Command Prompt:**
- Use `venv\Scripts\activate.bat` instead

**macOS/Linux:**
```bash
# Make sure you're using source
source venv/bin/activate

# Not just
./venv/bin/activate
```

## Post-Installation

### Verify Installation Checklist

- [ ] Python 3.8+ installed
- [ ] Virtual environment created
- [ ] All packages installed
- [ ] Dataset file (`heart.csv`) present
- [ ] Dashboard launches successfully
- [ ] Can load and process data
- [ ] Models train without errors
- [ ] All tabs display correctly

### Optional: IDE Setup

#### VS Code
1. Install Python extension
2. Select Python interpreter (from venv)
3. Open project folder
4. Run dashboard from integrated terminal

#### PyCharm
1. Open project folder
2. Configure Python interpreter (from venv)
3. Run dashboard from terminal

#### Jupyter Notebook
```bash
# Install Jupyter
pip install jupyter

# Launch
jupyter notebook
```

## Updating the Project

### Update packages:
```bash
pip install --upgrade -r requirements.txt
```

### Update Streamlit:
```bash
pip install --upgrade streamlit
```

### Clear cache:
```bash
streamlit cache clear
```

## Uninstallation

### Remove virtual environment:
```bash
# Deactivate first
deactivate

# Remove folder
# Windows:
rmdir /s venv

# Linux/Mac:
rm -rf venv
```

### Remove packages (if not using venv):
```bash
pip uninstall -r requirements.txt -y
```

## Next Steps

After successful installation:

1. Read [QUICKSTART.md](QUICKSTART.md) for usage guide
2. Explore [FEATURES.md](FEATURES.md) for capabilities
3. Check [TROUBLESHOOTING.md](TROUBLESHOOTING.md) if issues arise
4. Review [README.md](README.md) for complete documentation

## Getting Help

### Check logs:
```bash
# Streamlit logs location
# Windows: %USERPROFILE%\.streamlit\logs
# macOS/Linux: ~/.streamlit/logs
```

### Run with debug:
```bash
streamlit run dashboard.py --logger.level=debug
```

### Test imports:
```bash
python -c "import sys; print(sys.version); import streamlit; print('Streamlit OK')"
```

## Quick Reference

### Common Commands

| Task | Command |
|------|---------|
| Activate venv (Windows) | `venv\Scripts\activate` |
| Activate venv (Mac/Linux) | `source venv/bin/activate` |
| Deactivate venv | `deactivate` |
| Install packages | `pip install -r requirements.txt` |
| Run dashboard | `streamlit run dashboard.py` |
| Generate data | `python generate_sample_data.py` |
| Check Python version | `python --version` |
| List packages | `pip list` |

---

**Installation complete! You're ready to start predicting heart disease.** 🎉

For usage instructions, see [QUICKSTART.md](QUICKSTART.md)
