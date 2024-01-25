from flask import Flask, render_template, request,jsonify
from keras.models import load_model
import cv2
import numpy as np
import base64
from PIL import Image
import io
import re
import tensorflow

img_size=180

app = Flask(__name__) 

model = tensorflow.keras.models.load_model('models\\kidney_stone.h5', compile=False)

label_dict={0:'Cyst', 1:'Normal', 2:'Stone', 3:'Tumor'}

def preprocess(img):
	img=np.array(img)
	if(img.ndim==4):
		gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
	else:
		gray=img

	gray=gray/255
	resized=cv2.resize(gray,(img_size,img_size))
	reshaped=resized.reshape(1,img_size,img_size,3)
	return reshaped

@app.route("/")
def index():
	return(render_template("index.html"))

@app.route("/predict", methods=["POST"])
def predict():
	print('HERE')
	message = request.get_json(force=True)
	encoded = message['image']
	decoded = base64.b64decode(encoded)
	dataBytesIO=io.BytesIO(decoded)
	dataBytesIO.seek(0)
	image = Image.open(dataBytesIO)

	test_image=preprocess(image)
	
	predictions = model.predict(test_image)
	predicted_class_index = np.argmax(predictions)
	predicted_class_label = label_dict[predicted_class_index]

	accuracy = float(np.max(predictions))

	response = {'prediction': {'result': predicted_class_label,'accuracy': accuracy}}
	return response

app.run(debug=True)