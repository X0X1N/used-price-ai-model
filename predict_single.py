"""
단일 샘플 중고가 예측 스크립트
- 브랜드명을 직접 입력하면 프리미엄/일반을 자동 판단합니다.
- 특징 순서: 사용 기간(개월), 브랜드 등급(1=프리미엄, 0=일반), 초기 가격(원 단위 입력 → 내부에서 10만 원 단위로 변환)
"""

import pickle
import numpy as np
from model_utils import linear_function

# 프리미엄(명품) 브랜드 목록
PREMIUM_BRANDS = [
    "샤넬",
    "루이비통",
    "에르메스",
    "구찌",
    "프라다",
    "애플",
    "디올",
]

# 상태별 가중치 (사용자가 입력한 상태에 따라 추천가를 조정)
CONDITION_FACTORS = {
    "새상품": 1.0,
    "상": 0.9,
    "중": 0.75,
    "하": 0.6,
}
USED_MAX_FACTOR = 0.95  # 사용감이 있으면 원가 대비 최대 95%로 제한
MIN_RATIO_BY_CONDITION = {
    "새상품": 1.0,   # 미개봉은 원가 기준
    "상": 0.7,      # 상: 최소 70%
    "중": 0.55,     # 중: 최소 55%
    "하": 0.4,      # 하: 최소 40%
}

# 판매 상품(품종)별 가중치 및 최소 보장 비율
CATEGORY_ALIASES = {
    "지갑": "wallet",
    "가방": "bag",
    "의류": "clothing",
    "신발": "shoes",
    "모자": "hat",
    "액세서리": "accessory",
}
CATEGORY_LABELS = {
    "wallet": "지갑",
    "bag": "가방",
    "clothing": "의류",
    "shoes": "신발",
    "hat": "모자",
    "accessory": "액세서리",
}
CATEGORY_FACTORS = {
    "wallet": 0.95,
    "bag": 1.0,
    "clothing": 0.75,
    "shoes": 0.85,
    "hat": 0.8,
    "accessory": 0.9,
}
CATEGORY_MIN_RATIO = {
    "wallet": 0.8,
    "bag": 0.85,
    "clothing": 0.55,
    "shoes": 0.6,
    "hat": 0.55,
    "accessory": 0.7,
}


def _normalize_brand(name: str) -> str:
    """소문자/공백 제거 후 비교를 위한 정규화"""
    return "".join(name.strip().lower().split())


def map_brand_to_grade(brand_name: str) -> int:
    """
    입력된 브랜드명이 프리미엄 목록에 있으면 1, 없으면 0을 반환합니다.
    브랜드명이 비어있거나 목록에 없으면 일반 브랜드(0)로 처리합니다.
    """
    premium_set = {_normalize_brand(b) for b in PREMIUM_BRANDS}
    normalized = _normalize_brand(brand_name)
    return 1 if normalized in premium_set else 0


def single_test():
    # 1. 학습된 모델 파라미터 로드
    try:
        with open("model_params.pkl", "rb") as f:
            model_params = pickle.load(f)
        W = model_params["W"]
        b = model_params["b"]
    except FileNotFoundError:
        print("오류: 모델 파라미터가 없습니다. 먼저 train_model.py를 실행하세요.")
        return

    print("--- 중고거래 적정 가격 예측 프로그램 시작 (브랜드 직접 입력) ---")
    print("안내: 초기 가격 입력 단위는 '원'입니다. (예: 250000 → 250,000원)")

    while True:
        try:
            # 2. 브랜드 입력
            print("\n[브랜드 입력] 예: 나이키, 아디다스, 구찌, 샤넬")
            brand_input = input("브랜드명을 직접 입력하세요: ").strip()
            if not brand_input:
                raise ValueError("브랜드명을 비워둘 수 없습니다.")
            brand_name = brand_input

            grade = map_brand_to_grade(brand_name)
            grade_label = "프리미엄" if grade == 1 else "일반"

            # 3. 품종 입력
            print("\n[품종 선택] 지갑, 가방, 의류, 신발, 모자, 액세서리")
            category_raw = input("품종을 입력하세요: ").strip()
            if category_raw not in CATEGORY_ALIASES:
                raise ValueError("품종은 지갑/가방/의류/신발/모자/액세서리 중 하나로 입력해주세요.")
            category = CATEGORY_ALIASES[category_raw]
            category_label = CATEGORY_LABELS[category]
            category_factor = CATEGORY_FACTORS[category]
            category_min_ratio = CATEGORY_MIN_RATIO[category]

            # 4. 상태 입력 (새상품/상/중/하)
            print("\n[상태 선택] 새상품, 상, 중, 하 중 하나를 입력하세요.")
            condition_input = input("상태 입력(예: 새상품): ").strip()
            if condition_input not in CONDITION_FACTORS:
                raise ValueError("상태는 새상품/상/중/하 중에서 입력해주세요.")
            condition_factor = CONDITION_FACTORS[condition_input]

            # 5. 나머지 두 특징(사용 기간, 초기 가격) 입력
            other_input = input("사용 기간(개월), 초기 가격(원 단위) 입력 (예: 12, 250000): ")
            features_2_items = [float(f.strip()) for f in other_input.split(",")]
            if len(features_2_items) != 2:
                raise ValueError("사용 기간과 초기 가격, 두 개의 숫자를 입력해야 합니다.")

            usage_months = features_2_items[0]
            initial_price_won = features_2_items[1]

            # 허용 범위: 100원~1,000만 원
            if not (100 <= initial_price_won <= 10_000_000):
                raise ValueError("초기 가격은 100원 이상 10,000,000원 이하로 입력해주세요.")

            # 학습 데이터는 10만 원 단위이므로 원 단위를 10만 원 단위로 변환
            initial_price_10k = initial_price_won / 100_000

            # 6. 특징 벡터 구성 (순서: 사용 기간, 브랜드 등급, 초기 가격)
            X_sample = np.array([[usage_months, grade, initial_price_10k]])
            predicted_price_100k = linear_function(X_sample, W, b)[0, 0]
            # 상태·품종 가중치를 곱한 뒤, 0 이상이며 초기 가격을 넘지 않도록 제한
            raw_price_won = predicted_price_100k * 100000 * condition_factor * category_factor
            # 거래라는 점을 고려해 최소 1원 보장, 구매가 초과 차단
            clipped_price_won = min(initial_price_won, max(1, raw_price_won))
            # 새상품이 아니면 원가보다 조금이라도 낮게 제한
            if condition_input != "새상품":
                clipped_price_won = min(clipped_price_won, initial_price_won * USED_MAX_FACTOR)
            # 상태/품종별 최소 보장 비율 적용
            min_ratio = max(MIN_RATIO_BY_CONDITION[condition_input], category_min_ratio)
            lower_bounded = max(clipped_price_won, initial_price_won * min_ratio)
            # 최종 원 단위 반올림
            final_price_won = max(1, round(lower_bounded))

            print("\n--- 입력 정보 ---")
            print(f"브랜드: {brand_name} → {grade_label} 브랜드(등급 {grade})")
            print(f"품종: {category_label} (가중치 {category_factor}, 최소 {category_min_ratio*100:.0f}%)")
            print(f"상태: {condition_input} (가중치 {condition_factor})")
            print(f"사용 기간: {usage_months}개월 | 초기 가격: {initial_price_won:,.0f}원")
            print("==============================================")
            print(f"예상 중고 가격: {final_price_won:,.0f} 원")
            print("==============================================")

        except ValueError as e:
            print(f"오류: 입력을 확인해주세요. {e}")
        except Exception as e:
            print(f"예상치 못한 오류가 발생했습니다: {e}")

        # 반복 여부 확인
        again = input("\n다른 상품도 가격을 측정할까요? (y=계속 / n=종료): ").strip().lower()
        if again not in ("y", "yes", "예"):
            print("프로그램을 종료합니다.")
            break


if __name__ == "__main__":
    single_test()
