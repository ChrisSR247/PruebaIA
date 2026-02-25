import os
import pickle
import numpy as np
from deepface import DeepFace
from sklearn.svm import SVC

DATASET_DIR = "dataset"
OUT_MODEL = "face_svm.pkl"

X = []
y = []

print("Extrayendo embeddings...")

for person in os.listdir(DATASET_DIR):
    person_dir = os.path.join(DATASET_DIR, person)

    if not os.path.isdir(person_dir):
        continue

    for img_name in os.listdir(person_dir):
        img_path = os.path.join(person_dir, img_name)

        try:
            emb = DeepFace.represent(
                img_path = img_path,
                model_name = "Facenet512",
                enforce_detection = False
            )[0]["embedding"]

            X.append(emb)
            y.append(person)

        except Exception as e:
            print("Saltando:", img_path)

print("Embeddings generados:", len(X))

clf = SVC(kernel="linear", probability=True)
clf.fit(X, y)

with open(OUT_MODEL, "wb") as f:
    pickle.dump(clf, f)

print("Modelo guardado:", OUT_MODEL)