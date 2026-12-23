# Image Classification API

A deep learning project that classifies a photo as a **building, forest, sea or street** and serves predictions through a FastAPI app.

Dataset

Scene images of buildings, forests, seas and streets. The image folders aren't included in this repository because of their size.

* Input: an image (`.jpg`, `.jpeg` or `.png`)
* Target: scene class

 Workflow

1. Group the unlabelled images using MobileNetV2 features, PCA and KMeans
2. Organise and split the dataset
3. Train the image classification model
4. Evaluate it using an accuracy curve and confusion matrix
5. Predict the class of a new image through the API

 Models

* MobileNetV2 (pretrained) - feature extraction for clustering
* KMeans - grouping similar images
* Keras model - image classification

Results

![Accuracy curve](models/accuracy_curve.png)

![Confusion matrix](models/confusion_matrix.png)

 Project Files

* `cluster.py` - groups unlabelled images
* `split.py` - splits the dataset
* `main.py` - training and evaluation
* `predict.py` - predicts the class of an image
* `api.py` - FastAPI app
* `models/` - trained model, class names and graphs
* `requirements.txt` - required libraries

How to Run

```
git clone https://github.com/marojulahari07/image-classification-api.git
cd image-classification-api
pip install -r requirements.txt
python -m uvicorn api:app --reload
```

Open http://127.0.0.1:8000/docs to upload an image and test it.

 Technologies

Python, TensorFlow, Keras, NumPy, Pillow, scikit-learn, FastAPI
