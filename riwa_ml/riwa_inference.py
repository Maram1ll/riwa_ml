import joblib, os, numpy as np

MODEL_DIR = r'C:\Users\meem0\Desktop\riwa_ml\models'
_gi_model = joblib.load(os.path.join(MODEL_DIR, 'gi_pred_model.joblib'))
_days_path = os.path.join(MODEL_DIR, 'days_left_model.joblib')
_days_model = joblib.load(_days_path) if os.path.exists(_days_path) else None

def predict(day, temp, moisture, ec, cn_initial):
    X = np.array([[day, temp, moisture, ec, cn_initial]])
    gi = float(_gi_model.predict(X)[0])
    days = float(_days_model.predict(X)[0]) if _days_model is not None else None
    return {'gi_pred': gi, 'days_left': days}
