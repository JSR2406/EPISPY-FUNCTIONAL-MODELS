# EpiSpy · Predictive Health Guardian Models

Experimental companion repository containing a FastAPI prediction interface, a Streamlit UI, synthetic data and serialized machine-learning artifacts. The system explores health-risk modeling; it has not been independently clinically validated and must not be used to diagnose or predict personal medical outcomes.

`Python` · `FastAPI` · `Streamlit` · `LangGraph` · `scikit-learn` · `Plotly`

## Engineering map

| Path | Role |
| --- | --- |
| [`api.py`](api.py) | Pydantic input schemas and FastAPI service |
| [`agents.py`](agents.py) | Model/agent workflow |
| [`app.py`](app.py) | Streamlit demonstration |
| [`data.py`](data.py) | Data and model generation code |
| [`check_models.py`](check_models.py) | Model artifact checks |
| [`requirements.txt`](requirements.txt) | Dependencies |
| [`test_symptoms.py`](test_symptoms.py) | Existing scenario checks |

The committed sample data and model artifacts are provided for experimentation. Treat untrusted serialized model files cautiously.

## Local development

```bash
python -m venv .venv
# Activate your environment.
python -m pip install -r requirements.txt
python api.py
```

In a second terminal:
```bash
streamlit run app.py
```

Review [`.env.example`](.env.example) and the [launch script](run.sh) for optional provider settings. Use synthetic inputs only; never submit real patient data.

## Contributing

Review the implementation before proposing changes. Keep changes scoped to data generation, contracts, or reproducible model checks, include a reproducible example or validation step, and submit a pull request against the default branch. Never commit credentials or real user data.
