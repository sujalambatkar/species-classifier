result = None
text = None
frame = None


import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load the trained model
class_label = ''
confidence = 0
result = [None]*2
model = load_model('SpeciesClassifier.keras')
categories = ["cats", "dogs","elephants", "human", "Peacock", "pigs"]

def getPredictionsFromModel():
    global class_label, confidence, frame, result

    # Preprocess the image
    image = cv2.resize(frame, (224, 224))
    image = np.expand_dims(image, axis=0)
    image = image / 255.0

    # Predict the class of the image
    prediction = model.predict(image)[0]
    class_idx = np.argmax(prediction)
    class_label = categories[class_idx]
    confidence = prediction[class_idx] * 100
    result[0] = class_label
    result[1] = confidence


def getResults():
    global result
    class_label, confidence = result[0], result[1]
    print(f"Class: {class_label}, Confidence: {confidence:.2f}%")
    return result


cap = cv2.VideoCapture(0)
while True:

  ret, frame = cap.read()
  getPredictionsFromModel()
  result = getResults()
  text = ''.join([str(x) for x in ['Species:', result[0], ', Confidence: ', result[-1]]])
  cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

  cv2.imshow("Live Camera", frame)

  if cv2.waitKey(1) & 0xFF == ord('q'):
  		break

cap.release()
cv2.destroyAllWindows()
