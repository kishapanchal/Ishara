# Ishara: Indian Sign Language Recognition

Real time recognition of Indian Sign Language alphabets (A to Z) from a webcam,
using MediaPipe hand landmarks and a Random Forest classifier. Recognised letters
are shown on screen and can be built into words.

## Setup
1. Install Python 3.11 and create a virtual environment
2. pip install -r requirements.txt

## How it works
1. MediaPipe finds 21 landmarks on each hand (up to two hands)
2. Landmarks are normalised into 126 numbers
3. A Random Forest predicts the letter, and a vote over recent frames smooths it

## Dataset
Trained on a public ISL alphabet image dataset (CC0 license, from GitHub: RealSign62)
plus samples recorded by the author. Dataset images are not included in this repo.

## Run
python main.py