import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

#*************************************************************************************
#particle tracking from vortex video

def track_particle(video_path):
    cap = cv2.VideoCapture(video_path)

    positions = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        
        blur = cv2.GaussianBlur(gray, (11,11), 0)

        # threshold (assumes particle brighter than background)
        thresh = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            21,
            5
        )

        kernel = np.ones((5,5),np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        

        # find contours
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if contours:
            c = max(contours, key=cv2.contourArea)
            (x,y), radius = cv2.minEnclosingCircle(c)

            if radius > 3:
                positions.append([x,y])

    cap.release()
    positions = np.array(positions)

    filtered = [positions[0]]

    for p in positions[1:]:
        dist = np.linalg.norm(p - filtered[-1])

        if dist < 50:
            filtered.append(p)

    positions = np.array(filtered)

# smooth trajectory
    if len(positions) > 5:
        for i in range(2, len(positions)):
            positions[i] = 0.6*positions[i] + 0.3*positions[i-1] + 0.1*positions[i-2]

    return positions
#************************************************************************************************
#loading training videos

videos = [
    "vortex1.mp4",
    "vortex3.mp4",
    "vortex5.mp4"
]

all_positions = []

for v in videos:
    pos = track_particle(v)
    print(v, " -> points detected:", len(pos))
    all_positions.append(pos)

data = np.vstack(all_positions)

# fallback safety
if len(data) < 10:
    print("Not enough tracking data. Particle not detected properly.")
    exit()

for v in videos:
    pos = track_particle(v)
    print(v, " -> points detected:", len(pos))
    all_positions.append(pos)
    
#*************************************************************************************************

#Preparing the ML dataset.

X = []
y = []

for i in range(2, len(data)-1):
    x1, y1 = data[i-2]
    x2, y2 = data[i-1]
    x3, y3 = data[i]

    X.append([x1,y1,x2,y2,x3,y3])
    y.append(data[i+1])

X = np.array(X)
y = np.array(y)
    
#training the model..

from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression

model = make_pipeline(
    StandardScaler(),
    PolynomialFeatures(2),
    LinearRegression()
)

model.fit(X,y)

print("Model trained!")
#*********************************************************************************************

#to predict next few seconds of trajectory

def predict_trajectory(model, last_points, steps=100):
    trajectory = []

    pts = last_points.copy()

    for _ in range(steps):
        inp = pts.flatten().reshape(1,-1)
        pred = model.predict(inp)[0]
        pred = np.clip(pred, 0, 1000)

        trajectory.append(pred)

        pts = np.vstack([pts[1:], pred])

    return np.array(trajectory)

#testing on new vortex video
test_positions = track_particle("vortex5.mp4")

last_pts = test_positions[-3:]

future = predict_trajectory(model, last_pts, steps=150)

#Plotting a curve.

plt.figure(figsize=(6,6))

plt.scatter(test_positions[:,0], test_positions[:,1], s=3, label="Actual path")
plt.plot(future[:,0], future[:,1], '--', linewidth=2, label="Predicted")

plt.legend()
plt.gca().invert_yaxis()
plt.show()

#overlay prediction

def overlay_prediction(video_path, prediction):

    cap = cv2.VideoCapture(video_path)

    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # draw full predicted trajectory
        for (x,y) in prediction:
            cv2.circle(frame, (int(x),int(y)), 2, (0,0,255), -1)

        cv2.imshow("Prediction", frame)

        if cv2.waitKey(30) & 0xFF == 27:
            break

        i += 1

    cap.release()
    cv2.destroyAllWindows()

#FINAL EXECUTION

cv2.namedWindow("Prediction", cv2.WINDOW_NORMAL)
overlay_prediction("vortex5.mp4", future)





 
