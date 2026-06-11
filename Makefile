# Convenience targets for the churn project.
.PHONY: install train test serve app mlflow clean

install:
	pip install -r requirements.txt && pip install -e .

train:
	python -m churn.train

test:
	pytest -q

serve:
	uvicorn churn.api:app --reload

app:
	streamlit run app/streamlit_app.py

mlflow:
	mlflow ui --backend-store-uri ./mlruns

clean:
	rm -rf models mlruns mlartifacts .pytest_cache
