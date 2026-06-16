"""
기본 모델 유틸리티 모듈
- 데이터 로드
- 선형 예측 함수
- 손실 계산(MSE/MAE)
"""

import numpy as np
import sys

# 기본 설정
FEATURE_DIM = 3        # 특징 개수 (사용 기간, 브랜드 등급, 초기 가격)
LEARNING_RATE = 0.0001 # 사용되지 않지만 참고용으로 유지


# --- 데이터 로딩 함수 ---

def load_data(file_path: str):
    """
    콤마(,)로 구분된 .txt 파일에서 특징(X)과 레이블(Y)을 읽어옵니다.
    """
    try:
        data = np.loadtxt(file_path, delimiter=",")
    except FileNotFoundError:
        print(f"오류: 데이터 파일 '{file_path}'을 찾을 수 없습니다. 경로를 확인해주세요.")
        sys.exit(1)

    X = data[:, :-1]
    Y = data[:, -1]

    if X.shape[1] != FEATURE_DIM:
        print(f"오류: 데이터 파일의 특징 개수가 {FEATURE_DIM}개와 일치하지 않습니다.")
        sys.exit(1)

    return X, Y


# --- 모델 연산 함수 ---

def linear_function(X, W, b):
    """
    선형 모델 예측:
    Y_pred = X @ W + b
    """
    X_mat = np.atleast_2d(X)
    W_mat = np.asarray(W).reshape(-1, 1)
    b_mat = np.asarray(b).reshape(1, 1)
    return X_mat @ W_mat + b_mat


# --- 손실 함수 ---

def calculate_mse(Y_true, Y_pred):
    """Mean Squared Error 계산."""
    y_true_arr = np.asarray(Y_true).reshape(-1, 1)
    y_pred_arr = np.asarray(Y_pred).reshape(-1, 1)
    error = y_true_arr - y_pred_arr
    return np.mean(error ** 2)


def calculate_mae(Y_true, Y_pred):
    """Mean Absolute Error 계산."""
    y_true_arr = np.asarray(Y_true).reshape(-1, 1)
    y_pred_arr = np.asarray(Y_pred).reshape(-1, 1)
    error = y_true_arr - y_pred_arr
    return np.mean(np.abs(error))


# --- 공개 유틸리티(기존 이름 호환) ---

def predict(X, W, b):
    """단일 샘플 또는 배치 입력을 받아 예측 벡터를 반환합니다."""
    return linear_function(X, W, b).ravel()


def mse(Y_true, Y_pred):
    """MSE 별칭 (기존 코드 호환용)."""
    return calculate_mse(Y_true, Y_pred)


def mae(Y_true, Y_pred):
    """MAE 별칭 (기존 코드 호환용)."""
    return calculate_mae(Y_true, Y_pred)
