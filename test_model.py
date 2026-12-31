
import joblib

model = joblib.load("fake_job_model.pkl")

job = input("Enter Job Description: ")

prediction = model.predict([job])[0]

if prediction == 1:
    print("Result: Suspicious / Fake Job")
else:
    print("Result: Likely Genuine Job")

print("Prediction Completed!")
