from flask import Flask, Response, render_template
import cv2

app = Flask(__name__)

# Use 0 for USB webcam, or try 1/2 if you have multiple
camera = cv2.VideoCapture(0)  # Or use the Pi Camera with cv2.VideoCapture(0, cv2.CAP_V4L2)

def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            # Encode frame as JPEG
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            
            # MJPEG stream
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')  # Simple HTML page

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True)
