import cv2
import argparse
import os
import numpy as np

def process_img(img):
  face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
  gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
  faces = face_cascade.detectMultiScale(gray, 1.1, 4)
  for (x, y, w, h) in faces:
	  cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 4)
  return img

args = argparse.ArgumentParser()

args.add_argument("--mode", default='webcam-FaceDetection') # mode contain the mode selection of the user
args.add_argument("--filePath", default=None) # Path

args = args.parse_args()

if args.mode in ['webcam-FaceDetection']:
  cap = cv2.VideoCapture(0)
  while True:
    ret, frame = cap.read()
    height, width, channels = frame.shape
    
    frame = process_img(frame)

    cv2.imshow("frame", frame)
    if cv2.waitKey(40) & 0xFF == ord("q"): # once user presses the letter Q we are going to out the loop
      break
    
  cv2.destroyAllWindows()
  cap.release()