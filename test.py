import cv2
import time
import numpy as np

def process_img(img):
  face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
  gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
  faces = face_cascade.detectMultiScale(gray, 1.1, 4)

  face_count = len(faces)

  for (x, y, w, h) in faces:
    # Blur with convolution
    laplacian_kernel = np.ones((25, 25))/625 
    img[y:y + h, x:x + w, :] = cv2.filter2D(img[y:y + h, x:x + w, :], -1, laplacian_kernel)
  
  return img, face_count

prev_time = time.time()
fps = 0
cap = cv2.VideoCapture(0)
while True:
  ret, frame = cap.read()
  height, width, channels = frame.shape

  font = cv2.FONT_HERSHEY_SIMPLEX

  current_time = time.time()
  fps = 1/(current_time-prev_time)
  prev_time = current_time
  
  fps = str(int(fps))
  frame, face_count= process_img(frame)
  
  text_frame = frame
  text = f"{width}x{height} | fps:{fps} | Faces: {face_count}"
  cv2.putText(text_frame, text, (7, 70), font, 1, (100, 255, 0), 3, cv2.LINE_AA)

  cv2.imshow("frame", frame)
  if cv2.waitKey(40) == 27:
    break

cv2.destroyAllWindows()
cap.release()
