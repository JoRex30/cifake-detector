# AI-Generated Image Detection (CIFAKE)

CECS 456 Machine Learning final project (Project 1).

In this project we train two CNN models to tell real photos apart from AI-generated images,
and tested whether JPEG compression, blur and noise change their predictions.

- **Model A:** a small CNN trained from scratch on the 32x32 images
- **Model B:** ResNet-18 pretrained on ImageNet and fine-tuned on CIFAKE

## Results
Results on the test set (20,000 images):

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Custom CNN | 96.5% | 0.964 | 0.996 |
| ResNet-18 | 98.6% | 0.986 | 0.999 |
All plots and metrics are saved in the `results` folder.

## Dataset

We use the CIFAKE dataset from Kaggle:
https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
`src/data.py` downloads it automatically. If that asks for a Kaggle login, download the
dataset from the link above, unzip it, and run `python src/data.py --data-dir PATH_TO_FOLDER`.

## How to run

We ran everything on Google Colab with a T4 GPU. A GPU is recommended.
Install the requirements:

```bash
pip install -r requirements.txt
```
Then run these from the project folder, in order:

```bash
python src/data.py                      # download the data
python src/analyze_data.py              # dataset plots
python src/train.py --model cnn         # train the custom CNN
python src/evaluate.py --model cnn      # test it on clean and changed images
python src/train.py --model resnet18    # train ResNet-18
python src/evaluate.py --model resnet18
python src/compare.py                   # compare the two models
```

Everything is saved in the `results` folder. The random seed is fixed to 42.
