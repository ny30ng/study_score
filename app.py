import pandas as pd
import joblib

model = joblib.load("model.joblib")

features = ["G1", "G2", "studytime", "absences", "failures", "freetime"]

def predict_grade():
    print("\n학생 정보를 입력해 주세요.")

    student = {
        "G1": float(input("1차 시험 점수 (0~20): ")),
        "G2": float(input("2차 시험 점수 (0~20): ")),
        "studytime": int(input("주당 공부 시간 (1~4): ")),
        "absences": int(input("결석 횟수: ")),
        "failures": int(input("과거 낙제 횟수: ")),
        "freetime": int(input("여가 시간 (1~5): "))
    }

    student_data = pd.DataFrame([student], columns=features)

    prediction = model.predict(student_data)[0]
    prediction = max(0, min(20, prediction))

    print(f"\n예측 최종 성적: {prediction:.1f}점")


if __name__ == "__main__":
    predict_grade()