import dlib
import numpy as np
import face_recognition_models
from sklearn.svm import SVC
import streamlit as st

from src.database.db import get_all_students


@st.cache_resource
def load_dlib_models():

    # Face detector
    detector = dlib.get_frontal_face_detector()

    # Face landmark predictor
    sp = dlib.shape_predictor(
        face_recognition_models.pose_predictor_model_location()
    )

    # Face recognition model
    facerec = dlib.face_recognition_model_v1(
        face_recognition_models.face_recognition_model_location()
    )

    return detector, sp, facerec


def get_face_embeddings(image_np):

    detector, sp, facrec = load_dlib_models()

    # Detect faces
    faces = detector(image_np, 1)

    encodings = []

    for face in faces:

        # Face landmarks
        shape = sp(image_np, face)

        # Face embedding
        face_descriptor = facrec.compute_face_descriptor(
            image_np,
            shape
        )

        encodings.append(np.array(face_descriptor))

    return encodings


def get_trained_model():

    x = []
    y = []

    student_db = get_all_students()

    if not student_db:
        return None

    for student in student_db:

        embedding = student.get('face_embeddings')

        if embedding:

            x.append(np.array(embedding))
            y.append(student.get('student_id'))

    if len(x) == 0:
        return None

    # Train SVM classifier
    clf = SVC(
        kernel='linear',
        probability=True,
        class_weight='balanced'
    )

    try:
        clf.fit(x, y)

    except ValueError:
        return None

    return {
        'clf': clf,
        'x': x,
        'y': y
    }


# Retrain classifier when new student added
def train_classifier():

    st.cache_resource.clear()

    model_data = get_trained_model()

    return bool(model_data)


def predict_attendance(class_image_np):

    # Get embeddings from classroom image
    encodings = get_face_embeddings(class_image_np)

    detected_student = {}

    model_data = get_trained_model()

    if not model_data:
        return detected_student, [], len(encodings)

    clf = model_data['clf']
    x = model_data['x']
    y = model_data['y']

    all_students = sorted(list(set(y)))

    for encoding in encodings:

        # Predict student
        if len(all_students) >= 2:

            predicted_id = clf.predict([encoding])[0]

        else:
            predicted_id = all_students[0]

        # Compare with stored embedding
        student_embedding = x[y.index(predicted_id)]

        best_match_score = np.linalg.norm(
            student_embedding - encoding
        )

        resemblance_threshold = 0.6

        if best_match_score <= resemblance_threshold:

            detected_student[predicted_id] = True

    return detected_student, all_students, len(encodings)