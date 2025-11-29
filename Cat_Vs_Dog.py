import cv2
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

data = []
labels = []

for category in ["cats", "dogs"]:
    path = os.path.join("Datasets", category)
    label = 0 if category == "cats" else 1

    for file in os.listdir(path):
        img_path = os.path.join(path, file)
        img = cv2.imread(img_path)
        img = cv2.resize(img, (64, 64))
        data.append(img.flatten())     # flatten image to 1D
        labels.append(label)

X = np.array(data)
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = SVC(kernel='linear')
model.fit(X_train, y_train)

# y_pred = model.predict(X_test)
# test_img = cv2.imread("download.jpg")
# test_img = cv2.resize(test_img, (64,64)).flatten().reshape(1, -1)

# pred = model.predict(test_img)
# print("Prediction:", "Dog 🐶" if pred[0] == 1 else "Cat 🐱")


cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame, (64,64)).flatten().reshape(1, -1)
    pred = model.predict(img)
    label = "Dog 🐶" if pred[0] == 1 else "Cat 🐱"

    cv2.putText(frame, label, (20,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Cat vs Dog - ML Model", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()