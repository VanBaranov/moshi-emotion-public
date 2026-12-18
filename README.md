# Interpretability of Discrete Speech Representations in the Mimi Neural Audio Codec and the Moshi Dialogue Model

**Ivan Baranov · Group 25155 · Novosibirsk State University**

[Interpretable AI](https://github.com/aigents/iai) · [Русская версия](README.ru.md) · [Listen to the 23-second demo](audio/Mimi-demo.wav)

Can a speech model distinguish a calm voice from an angry one when the words stay the same? A classifier might succeed simply because one recording is quieter. Even if the audio tokens predict emotion, a dialogue model could ignore those cues when generating a reply.

I tested these questions separately. **Removing Mimi’s first codebook reduced emotion Macro F1 by 9.04 percentage points.** A token associated with calm speech was sensitive to recording level. In a separate four-speaker experiment, I found **no reliable evidence that emotion changed Moshi’s text activity** after correcting for multiple tests.

## Study design and contribution

Kyutai developed Mimi and Moshi. I kept both models frozen, extracted discrete speech codes, trained and compared classifiers, tested individual tokens on new speakers and changed the level of the same recordings. I also matched the Mimi inputs to two saved Moshi runs and repeated the statistical analysis of their text activity.

1. **Hold the words fixed.** [RAVDESS Speech](https://zenodo.org/records/1188976) contains 1,440 recordings of 24 actors reading two sentences in eight acted emotional styles. Each actor contributed 60 clips. One duplicate pair from actor 07 stays together in every split.
2. **Count tokens.** [Mimi](extract.py) produces eight indices every 80 ms from 24 kHz mono audio. Each index selects one of 2,048 entries in a codebook. I counted occurrences separately for each codebook and normalized each histogram to unit length. This discards timing and order.
3. **Test on unseen voices.** A [linear ridge classifier](probe.py) learns to predict labels from those counts. Each of four folds trains on 18 actors and tests on six. For speaker identification, all 24 voices occur in training and testing, with a different sentence in each. Intensity excludes 96 neutral clips.
4. **Isolate each codebook’s contribution.** I retrained the classifier on single codebooks, growing prefixes and subsets with one codebook removed. This measures what a classifier can recover. Moshi itself received no codebook intervention.

## What can a classifier recover?

[Held-out Macro F1](results/probes.csv) in percent, giving each class equal weight. C1–C3 means the first three codebooks. MFCCs summarize the audio spectrum and serve as an acoustic baseline.

| Features | Emotion | Sentence | Speaker | Intensity |
|---|---:|---:|---:|---:|
| Uniform random | 12.5 | 50.1 | 3.7 | 49.2 |
| MFCC | 33.8 | 70.5 | 88.3 | 69.3 |
| C1 | 42.9 | 99.3 | 37.3 | 69.7 |
| C1–C3 | 44.9 | 99.1 | 48.3 | 71.7 |
| C1–C8 | 42.4 | 98.8 | 51.6 | 71.8 |
| C2–C8 | 33.4 | 69.3 | 40.3 | 69.9 |

The drop after removing C1 has a [95% interval](results/uncertainty.csv) of 5.83–12.42 points from 10,000 paired speaker bootstrap samples with predictions held fixed. C1–C3 scored highest among the prefixes tested. An independent test would be needed to confirm that choice. The sentence task distinguishes just two phrases.

![Effect of removing one codebook at a time](results/ablation.png)

## Which cues explain the scores?

| Experiment | What changed or held up | Evidence |
|---|---|---|
| Classifier choice | With an RBF SVM at fixed settings, MFCC scored 39.4% on emotion and C1–C8 scored 36.3%. The ranking reversed. | [Code](svm.py) · [Scores](results/svm.csv) |
| Sentence transfer | With 540 training clips per fold, switching to the other sentence cost C1–C3 5.04 points of Macro F1. | [Controls](controls.py) · [Intervals](results/transfer_ci.csv) |
| Error analysis | C1–C3 classified 695 of 1,440 clips correctly (48.3% accuracy). It labeled sad clips as calm 53 times and as sad 45 times. | [Confusion matrix](results/confusion.png) |
| Individual tokens | I chose one candidate per emotion on actors 01–12. On actors 13–24, C1 token 948 appeared in 72/96 calm clips and 85/624 other clips. All 12 actors showed the same direction. | [Search](token_check.py) · [Validation](results/token_hits.csv) |
| Recording level | On a matched subset, token 948 appeared in 18/24 calm clips at original level and 4/24 at −26 dBFS RMS. A quieter recording can help explain the association. | [Intervention](level.py) · [Counts](results/token948.csv) |
| Arousal and valence | Training on one emotion pair and testing on another gave 72.5% accuracy for arousal and 50.1% for valence with C1–C8. RMS and duration alone reached 76.3% for arousal. | [Code](affect.py) · [Intervals](results/affect_ci.csv) |
| Matched Moshi inputs | A six-class probe trained on 20 other actors predicted 25/48 original stimuli correctly with C1–C8. This links the two datasets while keeping the tasks separate. | [Matching](paired.py) · [Predictions](results/paired_predictions.csv) |

![Token 948 on the same recordings at different levels](results/token948.png)

Arousal and valence are proxies derived from four acted categories. For example, the arousal test trains on happy versus calm and tests on angry versus sad, then reverses direction. Chance accuracy is 50%. The dataset provides no independent listener ratings for these axes. See [detailed methods in Russian](AFFECT.md).

## Did emotion change Moshi’s response activity?

Each [saved run](data/) contains 4 actors × 2 sentences × 6 emotions × 3 random seeds, plus 20 silence controls. The first run used original audio and the second used a common RMS level. The two time windows answer different questions.

| Input | Any content text token within 6 s of speech ending | Silence control | Emotion test over first 3 s | Adjusted p |
|---|---:|---:|---:|---:|
| Original | 100/144 | 3/20 | p = 0.016 | 0.160 |
| −21 dBFS RMS | 98/144 | 3/20 | p = 0.303 | 1.000 |

The [three-second test](behavior.py) averages the probability of a non-padding token across frames and seeds. It shuffles emotion labels 20,000 times within actor–sentence pairs and applies a Bonferroni correction for ten tests. [Results by emotion](results/behavior.csv).

Four speakers limit generalization. The two p-values alone cannot establish that normalization changed the effect. Text activity tells us little about the meaning, tone or empathy of a reply.

## Reproduce the analysis

### Check the saved results without a GPU or model weights

Run from the repository root in Bash or Zsh. The original environment used Python 3.12 on macOS arm64. The audit checks 104 pairs of accuracy and Macro F1 against [held-out predictions](results/predictions.npz). The remaining scripts recompute intervals, reanalyse Moshi and redraw figures. Figure labels and supplementary notes are in Russian.

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test_probe.py
python audit.py
python uncertainty.py
python plots.py
python behavior.py
python transfer_ci.py
python control_plot.py
python affect_plots.py
~~~

### Rebuild the Mimi experiments from audio

Use an empty cache directory for a new dataset or checkpoint. Extraction reuses cached tokens.

~~~sh
mkdir -p cache/clean
curl -fL https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip -o cache/full.zip
unzip -oq cache/full.zip -d cache/clean
python validate.py
curl -fL https://huggingface.co/kyutai/moshika-mlx-q4/resolve/ce562a51ae571c1a7b70e8230b9af53ecc0bee5b/tokenizer-e351c8d8-checkpoint125.safetensors -o cache/mimi.safetensors
python extract.py cache/clean cache/mimi.safetensors
python mfcc.py cache/clean
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python probe.py
python svm.py
python audit.py
python uncertainty.py
python plots.py
python demo.py cache/clean cache/mimi.safetensors
python controls.py
python control_plot.py
python transfer_ci.py
RAYON_NUM_THREADS=1 python level.py cache/mimi.safetensors -21
RAYON_NUM_THREADS=1 python level.py cache/mimi.safetensors -26
python paired.py
python affect.py
python token_check.py
python affect_plots.py
~~~

### Generate new Moshi responses

The [GPU protocol](emotion_experiment/README.md) uses a separate environment with PyTorch and Moshi. Follow it only to collect new trials. The original full JSONL logs required by first_look.py are absent. Use the root-level behavior.py with the included CSV files for the reported analysis.

## Sources and licenses

- [Kyutai implementation](https://github.com/kyutai-labs/moshi) and [Moshi paper](https://arxiv.org/abs/2410.00037). Model weights are external and subject to their own terms.
- Livingstone & Russo (2018), [RAVDESS](https://doi.org/10.1371/journal.pone.0196391). The [audio examples and reconstructions](audio/README.md) use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Start playback at low volume.
- Project code is available under the [MIT license](LICENSE).
