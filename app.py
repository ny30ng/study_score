
import pandas as pd
import joblib

# 저장된 모델 불러오기
model = joblib.load("model.joblib")

# 학생 데이터 불러오기
data = pd.read_csv("data/student-mat.csv", sep=";")

features = ["G1", "G2", "studytime", "absences", "failures", "freetime"]


# 학생 정보 입력받기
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
    student = get_student_info()
    prediction = model.predict(student)[0]

    prediction = max(0, min(20, prediction))

    print(f"\n예측 최종 성적: {prediction:.1f}점")


# 기능 2. 학습 조건 비교
def compare_conditions():
    student = get_student_info()

    print("\n현재 조건의 예상 성적:")
    original = model.predict(student)[0]
    print(f"{original:.1f}점")

    print("\n비교할 공부 시간을 입력하세요 (1~4):")
    new_studytime = int(input("공부 시간: "))

    print("비교할 결석 횟수를 입력하세요:")
    new_absences = int(input("결석 횟수: "))

    changed = student.copy()
    changed["studytime"] = new_studytime
    changed["absences"] = new_absences

    new_prediction = model.predict(changed)[0]
    new_prediction = max(0, min(20, new_prediction))

    print(f"\n변경된 조건의 예상 성적: {new_prediction:.1f}점")
    print(f"예상 점수 차이: {new_prediction - original:+.1f}점")


# 기능 3. 학습 환경 분석
def analyze_environment():
    print("\n===== 학습 환경 분석 =====")

    print("\n[공부 시간별 평균 최종 성적]")
    study_result = data.groupby("studytime")["G3"].mean()

    for time, score in study_result.items():
        print(f"공부 시간 단계 {time}: 평균 {score:.2f}점")

    print("\n[결석 횟수별 평균 최종 성적]")
    absence_result = data.groupby("absences")["G3"].mean()

    print(absence_result.round(2).to_string())

    print("\n※ 위 결과는 실제 데이터의 평균이며, 개인의 성적을 보장하지 않습니다.")


# 메인 메뉴
def main():
    while True:
        print("\n==============================")
        print("       STUDY SCORE")
        print("     학생 성적 예측 프로그램")
        print("==============================")
        print("1. 최종 성적 예측")
        print("2. 학습 조건 비교")
        print("3. 학습 환경 분석")
        print("4. 프로그램 종료")

        choice = input("\n원하는 기능을 선택하세요: ")

        if choice == "1":
            predict_grade()
        elif choice == "2":
            compare_conditions()
        elif choice == "3":
            analyze_environment()
        elif choice == "4":
            print("프로그램을 종료합니다.")
            break
        else:
            print("잘못된 입력입니다. 다시 선택해 주세요.")


if __name__ == "__main__":
    main()
