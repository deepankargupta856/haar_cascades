import os 
import cv2 as cv
import numpy as np

DIR = 'Faces'
people = [name for name in os.listdir(DIR) if os.path.isdir(os.path.join(DIR, name))]

# Load Haar Cascade
haar_cascade = cv.CascadeClassifier('haar_face.xml')

features = []
labels = []

# Function to train the model
def create_train():
    for person in people:
        path = os.path.join(DIR, person)
        label = people.index(person)
        print(person)
        for img in os.listdir(path):
            print(img)
            img_path = os.path.join(path, img)
            img_array = cv.imread(img_path)
            print(img_path)
            if img_array is None:
                continue

            gray = cv.cvtColor(img_array, cv.COLOR_BGR2GRAY)
            faces_rect = haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

            for (x, y, w, h) in faces_rect:
                faces_roi = gray[y:y + h, x:x + w]
                features.append(faces_roi)
                labels.append(label)

# Train the face recognizer
create_train()

# Convert to numpy arrays
features = np.array(features, dtype='object')
labels = np.array(labels)

# Train the recognizer
face_recognizer = cv.face.LBPHFaceRecognizer_create()
face_recognizer.train(features, labels)
print("should occur")
print("should not occur")
# Save the model and the features/labels
face_recognizer.save('face_trained.yml')
np.save('features.npy', features)
np.save('labels.npy', labels)