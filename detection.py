import cv2 as cv


capture = cv.VideoCapture(0)
haar_cascade = cv.CascadeClassifier('haar_face.xml')

count = 72
mod = 3

while True:
    isTrue, frame = capture.read()
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) # haar_face is for grayscale
    faces_rect = haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

    if len(faces_rect)==0:
        cv.imshow('Live Video', frame)
        print("No face")
        continue

    for (x, y, w, h) in faces_rect:
        cv.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), thickness=2)

    if count:
        if count%mod==0 :
            cv.imwrite(f"detected/frame_{count}.jpg",frame)
        count-=1
    cv.imshow('Live Video', frame)

    if cv.waitKey(100) & 0xFF == ord('x'):
        break

capture.release()
cv.destroyAllWindows()