import numpy as np  
import random      
import pickle      
from model_utils import load_data, linear_function, FEATURE_DIM, LEARNING_RATE  

EPOCHS = 300  # 전체 학습 데이터를 몇 번 반복해서 학습할지(반복 횟수)

def train_sgd(X_train, Y_train):

    W = np.random.uniform(low=-0.1, high=0.1, size=(FEATURE_DIM, 1))  # 가중치 W를 작은 난수로 초기화 (D,1)
    b = np.random.uniform(low=-0.1, high=0.1, size=(1, 1))            # 편향 b를 작은 난수로 초기화 (1,1)

    print("--- SGD 기반 선형 회귀 모델 학습 ---")  # 학습 시작 안내 출력
    print(f"초기 W: {W.flatten()}, b: {b.flatten()}")  # 초기 파라미터 확인용 출력

    for epoch in range(EPOCHS):  # EPOCHS만큼 반복 학습
        total_loss = 0  # 한 epoch 동안의 손실 누적(평균 손실 계산용)

        data_indices = list(range(len(X_train)))  # 전체 샘플 인덱스 생성
        random.shuffle(data_indices)  # 매 epoch마다 샘플 순서를 랜덤으로 섞어서 학습 안정화

        for i in data_indices:  # 섞인 순서대로 샘플 1개씩 SGD 업데이트
            X_sample = X_train[i].reshape(1, FEATURE_DIM)  # i번째 특징 벡터를 (1,D) 형태로 변환
            Y_sample = Y_train[i].reshape(1, 1)            # i번째 정답 값을 (1,1) 형태로 변환

            Y_pred = linear_function(X_sample, W, b)  # 현재 W,b로 예측값 계산

            error = Y_pred - Y_sample          # 오차(예측-정답)
            loss = 0.5 * (error ** 2)          # 0.5*MSE 형태 손실(미분 단순화를 위해 0.5 곱)

            grad_W = np.dot(X_sample.T, error) # W에 대한 기울기
            grad_b = error                     # b에 대한 기울기

            W = W - LEARNING_RATE * grad_W     # 경사하강법으로 W 업데이트
            b = b - LEARNING_RATE * grad_b     # 경사하강법으로 b 업데이트

            total_loss += loss[0, 0]           # 스칼라 손실을 누적

        avg_loss = total_loss / len(X_train)   # epoch 평균 손실 계산
        if (epoch + 1) % 50 == 0 or epoch == 0:  # 50 epoch마다(또는 첫 epoch) 진행 상황 출력
            print(f"Epoch {epoch + 1:4d}/{EPOCHS} | 평균 손실(Loss): {avg_loss:.4f}")

    print("\n--- 학습 완료 ---")  
    return W, b 

def run_training():
    X_train, Y_train = load_data("train_data.txt")  # 학습 데이터 로드
    if X_train is None:  # 로드 실패 시 종료
        return None, None

    final_W, final_b = train_sgd(X_train, Y_train)  # SGD 학습 실행 후 최종 W,b 획득

    model_params = {"W": final_W, "b": final_b}     # 저장할 파라미터를 dict로 묶기
    with open("model_params.pkl", "wb") as f:       # 결과를 model_params.pkl에 바이너리로 저장
        pickle.dump(model_params, f)

    print("모델 파라미터가 'model_params.pkl' 파일에 저장되었습니다.") 
    return final_W, final_b  # 최종 파라미터 반환(필요 시 다른 코드에서 사용 가능)

if __name__ == "__main__":
    run_training() 
