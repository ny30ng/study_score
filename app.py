
import pandas as pd
import joblib

# 저장된 예측 모델 불러오기
model = joblib.load("model.joblib")

# 예측에 사용할 입력 항목
features = ["G1", "G2", "studytime", "absences", "failures", "freetime"]


# 학생 정보 입력 함수
def get_student_info():
    print("\n학생 정보를 입력해 주세요.")

    student = {
        "G1": float(input("1차 시험 점수 (0~20): ")),
        "G2": float(input("2차 시험 점수 (0~20): ")),
        "studytime": int(input("주당 공부 시간 (1~4): ")),
        "absences": int(input("결석 횟수: ")),
        "failures": int(input("과거 낙제 횟수: ")),
        "freetime": int(input("여가 시간 (1~5): "))
    }

    return pd.DataFrame([student], columns=features)


# 기능 1. 최종 성적 예측
def predict_grade():
    student_data = get_student_info()

    prediction = model.predict(student_data)[0]
    prediction = max(0, min(20, prediction))

    print(f"\n예측 최종 성적: {prediction:.1f}점")


# 기능 2. 학습 조건 비교
def compare_conditions():
    student_data = get_student_info()

    original = model.predict(student_data)[0]

    print("\n비교할 조건을 입력해 주세요.")
    new_studytime = int(input("변경할 주당 공부 시간 (1~4): "))
    new_absences = int(input("변경할 결석 횟수: "))

    changed_data = student_data.copy()
    changed_data["studytime"] = new_studytime
    changed_data["absences"] = new_absences

    changed = model.predict(changed_data)[0]

    original = max(0, min(20, original))
    changed = max(0, min(20, changed))

    print(f"\n기존 조건의 예상 성적: {original:.1f}점")
    print(f"변경 조건의 예상 성적: {changed:.1f}점")
    print(f"예상 점수 차이: {changed - original:+.1f}점")


# 기능 3. 학습 환경 분석
def analyze_environment():
    data = pd.read_csv("data/student-mat.csv", sep=";")

    print("\n===== 학습 환경 분석 =====")

    study_avg = data.groupby("studytime")["G3"].mean()

    print("\n[공부 시간별 평균 최종 성적]")
    for time, score in study_avg.items():
        print(f"공부 시간 {time}: {score:.1f}점")

    absence_avg = data.groupby("absences")["G3"].mean()

    print("\n[결석 횟수별 평균 최종 성적]")
    for absence, score in absence_avg.items():
        print(f"결석 {absence}회: {score:.1f}점")
        
# 프로그램 실행
if __name__ == "__main__":
    while True:
        print("\n===== STUDY SCORE =====")
        print("1. 최종 성적 예측")
        print("2. 학습 조건 비교")
        print("3. 학습 환경 분석")
        print("0. 종료")

        choice = input("\n원하는 기능을 선택하세요: ")

        if choice == "1":
            predict_grade()
        elif choice == "2":
            compare_conditions()
        elif choice == "3":
            analyze_environment()
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("올바른 번호를 입력해 주세요.")