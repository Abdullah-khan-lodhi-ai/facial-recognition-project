# facial-recognition-project

face recognition semester project for ANN and deep learning lab.
trained a siamese cnn with triplet loss on lfw dataset using pytorch then tested in another script and made a fastapi backend with html page for image video and webcam.

## files

modeltrain.py for data exploration plots and model training
test_model.py for testing the saved model and showing plots
backend.py fastapi server
ui.html frontend page
model.pt saved weights settings threshold and test split
gallery.json saved gallery embeddings

## install

pip install -r requirements.txt

## train

python modeltrain.py
lfw downloads outside the repo in scikit learn cache so dataset is not pushed here.
lfw has 5749 people and 13233 images of size 250x250 and 4069 people have only 1 image so i kept people with 2 or more images and split by person so test people are unseen.
used 128 embedding size and 0.45 margin because normalized vectors have distance 0 to 2 so 0.45 works well and 128 doesnt overfit. for gallery matching i used average embedding per person with 0.735 threshold and anything above that is Unknown.

## test

python test_model.py

## run app

uvicorn backend:app --port 8000
open http://localhost:8000 in browser

## results

mining comparison
easy loss 0.1252 val auc 0.8735
semi hard loss 0.0881 val auc 0.9617
hard loss 0.4060 val auc 0.9263

test set 252 unseen people 1060 images
verification accuracy 91.10%
roc auc 0.9722
verification threshold 1.1059
gallery 20 people threshold 0.735
closed set 80.23%
open set 75.58%
unknown rejection 98.84%
