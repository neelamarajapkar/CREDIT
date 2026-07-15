# Credit Approval Classifier

Files added:

- `train_model.py`: trains three classifiers and saves models to `models/`.
- `app.py`: Streamlit app that loads trained models and predicts on user input.
- `requirements.txt`: Python dependencies.

How to run:

1. Create and activate virtual environment (PowerShell):

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Train models:

```bash
python train_model.py
```

3. Run Streamlit app:

```bash
streamlit run app.py
```

Open the local Streamlit link (usually http://localhost:8501) to use the app.
