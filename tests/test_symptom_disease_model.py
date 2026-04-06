from pathlib import Path
import shutil

import pandas as pd

from symptom_disease_model import predict_disease_from_text, train_symptom_classifier


def test_train_and_predict_symptom_model():
    tmp_dir = Path("tests/.tmp_symptom")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    csv_path = tmp_dir / "symptoms.csv"
    df = pd.DataFrame(
        {
            "label": [
                "Flu",
                "Flu",
                "Migraine",
                "Migraine",
                "Flu",
                "Migraine",
                "Flu",
                "Migraine",
                "Flu",
                "Migraine",
                "Flu",
                "Migraine",
                "Flu",
                "Migraine",
                "Flu",
                "Migraine",
                "Flu",
                "Migraine",
                "Flu",
                "Migraine",
            ],
            "text": [
                "fever cough body pain",
                "high fever and cough with weakness",
                "severe headache with light sensitivity",
                "head pain and nausea",
                "chills fever and sore throat",
                "migraine headache and vomiting",
                "fever cough fatigue",
                "throbbing headache with nausea",
                "viral fever body ache",
                "one-sided headache pain",
                "flu symptoms cough",
                "migraine aura headache",
                "body pain and fever",
                "intense migraine pain",
                "sore throat cough fever",
                "recurrent headache nausea",
                "temperature cough fatigue",
                "headache photophobia",
                "flu cough chills",
                "migraine with head pain",
            ],
        }
    )
    df.to_csv(csv_path, index=False)

    model_path = tmp_dir / "model.joblib"
    metrics = train_symptom_classifier(
        csv_path=str(csv_path),
        model_path=str(model_path),
        min_df=1,
        test_size=0.2,
        random_state=1,
    )

    assert metrics["rows"] == 20

    preds = predict_disease_from_text(
        "I have fever and cough",
        top_k=2,
        model_path=str(model_path),
    )
    assert len(preds) >= 1
    assert preds[0]["condition"] in {"Flu", "Migraine"}
