from src.pipeline.predict_pipeline import (
    CustomData,
    PredictPipeline
)


# Create sample student input
student = CustomData(
    gender="male",
    race_ethnicity="group B",
    parental_level_of_education="bachelor's degree",
    lunch="standard",
    test_preparation_course="completed",
    reading_score=75,
    writing_score=80
)

# Convert input into DataFrame
student_data = student.get_data_as_data_frame()

print("\nStudent Input:")
print(student_data)

# Generate prediction
predict_pipeline = PredictPipeline()

prediction = predict_pipeline.predict(student_data)

print("\nPredicted Mathematics Score:")
print(prediction[0])