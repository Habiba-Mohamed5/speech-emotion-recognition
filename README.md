# Speech Emotion Recognition (RAVDESS, English)

Recognise the emotion in an English speech clip: angry, calm, disgust, fearful,
happy, neutral, sad, surprised. Trained and evaluated on the RAVDESS acted-speech
corpus with **speaker-independent** evaluation.

**Result on speakers the model never heard: 53.1% accuracy, 0.530 macro F1**
across 8 classes, against a 13.3% majority-class baseline. 360 held-out clips
from actors 19-24, trained on 1080 clips from actors 1-18.

![spectrograms](reports/spectrograms.png)

## Why 53% is the honest number

Speech emotion papers report anything from 40% to 90% on RAVDESS, and the split
is usually the reason. If you split the 1440 clips randomly, the same actor
appears in training and test, and the model learns the voice instead of the
emotion. This repo splits by actor: **actors 1-18 train, actors 19-24 test**.
That is the number quoted above, and it is the one that says something about a
new speaker.

| | |
| --- | --- |
| Dataset | RAVDESS speech, 1440 clips, 24 actors, 8 emotions |
| Train / test | 1080 clips (18 speakers) / 360 clips (6 speakers) |
| Features | 222 per clip: MFCC mean/std, delta, delta-delta, spectral contrast, centroid, rolloff, ZCR, RMS |
| Models compared | SVM (RBF, C=10) and random forest (400 trees) on the same split |
| Best | SVM: accuracy 0.531, macro F1 0.530 |
| Majority baseline | 0.133 |
| Feature extraction | ~30 s for the whole dataset, cached in `data/features.npz` |

![confusion matrix](reports/confusion_matrix.png)

Per-class precision, recall and F1 are in `reports/metrics.json`. Confusions are
what you would expect from acted speech: calm/neutral/sad trade places, and
fearful/surprised are mixed.

## Quick start

```bash
pip install -r requirements.txt
python download_data.py          # ~330 MB of parquet, unpacked to 1440 wav files
python train.py                  # featurise (cached), train, evaluate, write reports
python predict.py --audio data/happy_a20_01234.wav
```

### On a phone (Google Colab)

`colab/Speech_Emotion_Recognition.ipynb` does the download, training and
evaluation, then lets you upload a short recording and get the top-3 emotions.

## How it works

1. `download_data.py` pulls the public Hugging Face dataset `xbgoose/ravdess`
   (RAVDESS audio with its metadata: emotion, intensity, actor, gender) as two
   parquet shards and writes one wav per clip plus `manifest.json`.
2. `train.py` extracts 222 features per clip with librosa (MFCCs and their
   deltas, spectral contrast, centroid, rolloff, zero-crossing rate, RMS - mean
   and standard deviation), caches them, then trains an SVM and a random forest
   on actors 1-18 and scores both on actors 19-24.
3. `predict.py` loads the saved model and prints the top-k emotions for a wav
   file.

## What this does not do

- **Acted speech only.** RAVDESS is eight actors reading two fixed sentences
  with theatrical emotion. Real conversational speech is harder, and a model
  trained here will be less confident on it.
- **Eight classes, no intensity.** The corpus labels intensity (normal/strong);
  this model ignores it.
- **No real-time or streaming path.** `predict.py` takes a file. A live demo
  would need a fixed-length window and a smoothing rule.
- **English only.** It was not trained on Arabic, and it should not be used to
  judge a person's emotional state - this is a pattern classifier on acted
  audio, not a measurement of how someone feels.

## Data credit and licence

RAVDESS: Livingstone and Russo (2018), *The Ryerson Audio-Visual Database of
Emotional Speech and Song*. Distributed here through the Hugging Face dataset
`xbgoose/ravdess`. RAVDESS is licensed **CC BY-NC-SA 4.0**: attribution,
non-commercial, share-alike. The audio is **not** committed to this repo - the
download script fetches it, and the reports contain only derived figures.
