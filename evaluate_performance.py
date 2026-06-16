import pickle
from typing import Tuple

import numpy as np

from model_utils import load_data, predict, mse, mae


def _load_model(model_path: str = "model_params.pkl") -> Tuple[np.ndarray, np.ndarray]:
    with open(model_path, "rb") as f:
        params = pickle.load(f)

    if isinstance(params, dict):
        return params["W"], params["b"]
    if isinstance(params, (list, tuple)) and len(params) == 2:
        return params  # 구버전 호환
    raise ValueError("알 수 없는 모델 파라미터 형식입니다.")


if __name__ == "__main__":
    W, b = _load_model()
    X_test, y_test = load_data("test_data.txt")

    y_pred = predict(X_test, W, b)

    print("=== 모델 성능 평가 ===")
    print(f"MSE: {mse(y_test, y_pred):.3f}")
    print(f"MAE: {mae(y_test, y_pred):.3f} 만원")
