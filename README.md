# Clothes Image-Based Predictions

Predicting two attributes of a clothing image: its type (`jenis`) and its color (`warna`). The work is organised as a sequence of notebooks, from data exploration to final testing.

## Notebooks

1. `1. eda-preprocessing.ipynb` - exploratory data analysis and image preprocessing, including background removal with `rembg`.
2. `2. modelling-base.ipynb` - baseline transfer learning with BigTransfer (BiT) from TensorFlow Hub, with separate training runs for type and color, class weights and evaluation helpers.
3. `3. modelling-pseudo_labeling.ipynb` - MobileViT model trained with a pseudo-labeling approach, again for type and color.
4. `4. testing.ipynb` - loads the saved BiT models and predicts type and color for the test images (224 x 224).

`model/model.txt` lists the pretrained model sources (BiT R50x1 and ViT-S16 on Kaggle Models) and the Keras MobileViT example used as a reference.

## Tech stack

Python, TensorFlow / tf_keras, TensorFlow Hub, scikit-learn, OpenCV, pandas, NumPy, seaborn, Matplotlib, Jupyter.

## Notes

The datasets and trained weights are not part of the repository; the notebooks expect the dataset folders and `weight-model-final/` to exist locally. There is no requirements file, so install the libraries imported at the top of the notebooks.
