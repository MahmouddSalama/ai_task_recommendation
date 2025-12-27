# AI Task Recommendation

Project: AI Task Recommendation — a small ML pipeline and HTTP API that suggests a suitable task for a user based on their preferences and skills.

**Contents**
- **Project:** simple task recommendation system using scikit-learn.
- **Model training:** in [model.ipynb](model.ipynb).
- **API server:** in [deploy/api.py](deploy/api.py).
- **Dataset:** [data/user_task_preferences.csv](data/user_task_preferences.csv).

**Quick summary**
- Input: JSON with fields like `Task Type`, `Field`, `Difficulty`, `Current Skills`, `Skills to Learn`, `Available Time per Day (hrs)`.
- Output: a recommended task label (string) produced by a trained classifier.

## Files
- [model.ipynb](model.ipynb) — Jupyter notebook used to preprocess data, train the pipeline, evaluate, and save artifacts.
- [deploy/api.py](deploy/api.py) — Flask app exposing a `/task_recommendation` POST endpoint.
- [data/user_task_preferences.csv](data/user_task_preferences.csv) — dataset used to train the model.
- `task_recommendation_model.pkl` and `label_encoder.pkl` — model artifacts created by the notebook (expected to be in working dir when running the API).

## Requirements
- Python 3.8+
- Recommended packages:

```bash
pip install flask pandas scikit-learn joblib numpy
```

You can pin versions or create a `requirements.txt` with the packages above.

## Running the notebook (train / regenerate models)
1. Open the notebook:

```bash
jupyter notebook model.ipynb
```

2. Inspect and run cells to load `data/user_task_preferences.csv`, preprocess, train the pipeline, evaluate and save artifacts:

- The notebook trains a pipeline using `ColumnTransformer` + `RandomForestClassifier` and saves two files with `joblib.dump`:
  - `task_recommendation_model.pkl`
  - `label_encoder.pkl`

Ensure these files are saved in the same working directory where you'll run the API (or update paths in `deploy/api.py`).

## Running the API
Start the Flask server (from the repo root):

```bash
python deploy/api.py
```

The server listens on port `8000` by default (`0.0.0.0:8000`).

### Endpoint
- POST `/task_recommendation` — accepts JSON body with these required fields:

```json
{
  "Task Type": "Volunteer",
  "Field": "Design",
  "Difficulty": "Medium",
  "Current Skills": "Photoshop, Excel",
  "Skills to Learn": "Communication, Ads",
  "Available Time per Day (hrs)": 9
}
```

Example curl request:

```bash
curl -X POST http://localhost:8000/task_recommendation \
  -H "Content-Type: application/json" \
  -d '{
    "Task Type": "Volunteer",
    "Field": "Design",
    "Difficulty": "Medium",
    "Current Skills": "Photoshop, Excel",
    "Skills to Learn": "Communication, Ads",
    "Available Time per Day (hrs)": 9
  }'
```

Example JSON response (successful):

```json
{
  "status": "success",
  "recommended_task": "<task_label>",
  "confidence": null
}
```

On error, the API returns a JSON object with `status: "error"` and an error `message`.

## How it works (brief)
- The notebook builds a pipeline that vectorizes textual columns (`Task Type`, `Field`, `Difficulty`, lists of skills) and trains a `RandomForestClassifier`.
- Labels are encoded with `LabelEncoder`; predictions are inverse-transformed to human-readable task labels.
- The Flask API expects the same input format used during training; it loads the saved `task_recommendation_model.pkl` and `label_encoder.pkl` via `joblib.load`.

## Tips & Notes
- The API expects `Current Skills` and `Skills to Learn` as comma-separated strings; `deploy/api.py` sorts and joins these fields before creating the input DataFrame.
- If you retrain or change preprocessing, re-generate `task_recommendation_model.pkl` and `label_encoder.pkl` and place them where the API can load them (or change the paths in `deploy/api.py`).
- Consider adding a `requirements.txt` and a simple `Dockerfile` for reproducible deployments.

## Next steps you might want
- Add input validation and schema checks (e.g., with `pydantic` or `marshmallow`).
- Return prediction probabilities/confidence from the model (e.g., `predict_proba`) and expose them in the API response.
- Add unit tests for the API and model pipeline.

## License
No license file is included. Add a `LICENSE` if you want to publish with explicit terms (e.g., MIT).

## Contact
For questions or improvements, open an issue or edit the notebook and API files directly.
