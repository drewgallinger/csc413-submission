# Lost in the Noise: Learning the Way to the Words

In this project, we built a speech recognition model that takes a recording of one person speaking English and produces a written transcript. We trained a Conformer from scratch on LibriSpeech using Connectionist Temporal Classification (CTC).

When recording a meeting, a microphone might pick up the sound of a fan along with the person speaking. We wanted to see if adding background noise during training would help the model recognize speech in noisy recordings. We also wanted to see if this would cause the model to make more mistakes on clean recordings.

We used the training transcripts to learn which words tend to follow one another. With this information and a 50% chance of adding noise during training, our model had an average word error rate (WER) of 9.23% on clean speech and 32.05% when the speech and noise had equal power.

## Model

Reading from the bottom up, the right side of the diagram shows how we get a score for each character from a recording. The left side shows what happens inside one Conformer block.

![Conformer–CTC model. The two convolutions shorten the input sequence. Each Conformer block combines feed-forward layers, self-attention, and convolution. The output layer gives a score for each of 28 symbols.](figures/model-architecture.svg)

We first convert each recording into 80-dimensional log-Mel features, which describe how the sound changes over time. Two convolutional layers with a stride of 2 reduce the sequence from T frames to ⌈T/4⌉ steps. This makes self-attention less expensive to compute.

At each step, we flatten 32 channels and 20 frequency bins into a vector of length 640. We convert it to a 128-dimensional vector and add a fixed sinusoidal encoding to tell the model where the step occurs in the recording.

Each of our eight Conformer blocks starts and ends with a feed-forward module. In between, self-attention with four heads helps the model use information from different parts of the recording, while a convolution with a kernel size of 31 helps it recognize nearby sound patterns. Each module adds its output back to its input. We scale the two feed-forward outputs by one half before adding them.

A linear layer followed by log-softmax gives the log probabilities of 28 possible symbols at each step. These are the 26 lowercase English letters, a space, and a CTC blank. During training, CTC adds up the probabilities of all the sequences of symbols that give the correct transcript. This way, we do not need to know exactly when each character is spoken.

For greedy decoding, we choose the most likely symbol at each step, merge consecutive repeats, and then remove blanks. For example, to get both letters “o” in “soon,” the model needs to predict a blank between them.

Beam search keeps several possible transcripts at each step. Our final model uses beam search with a word trigram, which estimates how likely a word is given the two words before it.

### Number of parameters

| Part of the model | Trainable parameters |
| --- | ---: |
| Two input convolutions and the projection from 640 to 128 dimensions | 91,616 |
| Eight Conformer blocks with 384,640 parameters each | 3,077,120 |
| Output layer with 128 × 28 weights and 28 biases | 3,612 |
| **Total** | **3,172,348** |

Most of the parameters come from the feed-forward layers, self-attention, convolutions, and layer normalization in the eight Conformer blocks. The count excludes the separately trained trigram.

### Example transcripts

We added the sound of a train to two recordings from `test-clean`. Both examples use the model trained with 50% noise augmentation and seed 0.

| Transcript | 10 dB · `121-127105-0010` | 0 dB · `61-70968-0044` |
| --- | --- | --- |
| What the speaker said | she sent **me** the pages in question before she died | it will not **be safe** for you to stay here now |
| Beam search alone | she sent **be** the pages in question before she died | it will not **be saye** for you to stay here now |
| Beam search with the trigram | she sent **me** the pages in question before she died | it will not **say** for you to stay here now |

In the first example, both “be” and “me” are words, but “me” makes more sense after “she sent.” With the trigram, the model transcribed the entire sentence correctly. In the second example, it changed “saye” to “say” and left out “be.” Most of the words were correct, but the warning was lost.

## Data

We used [LibriSpeech](https://www.openslr.org/12/), a dataset of English audiobook recordings paired with written transcripts. The splits contain different speakers, so we tested the model on people it did not hear during training.

| Split | How we used it | Recordings | Hours | Speakers |
| --- | --- | ---: | ---: | ---: |
| `train-clean-360` | Train the speech recognition model and the trigram | 104,014 | 363.61 | 921 |
| `dev-clean` | Tune the hyperparameters and choose a model | 2,703 | 5.39 | 40 |
| `test-clean` | Evaluate the selected models | 2,620 | 5.40 | 40 |

The training recordings ranged from 1.07 to 29.74 seconds, with a median length of 13.93 seconds. After normalization, the transcripts ranged from 3 to 524 characters, with a median of 195 characters including spaces.

### Preprocessing

We converted the mono 16 kHz audio into 80-bin log-Mel spectrograms using a 25 ms window, a 10 ms step between windows, and a 512-point Fourier transform. We normalized each Mel bin using only the unpadded frames of the recording. We converted the transcripts to lowercase, removed punctuation including apostrophes, and cleaned up extra spaces.

### Background noise

We used 320 five-second clips from eight [ESC-50](https://github.com/karolpiczak/ESC-50) categories, including rain, wind, and the sounds of trains and vacuum cleaners. A fold is a predefined group of clips, and ESC-50 keeps all clips from the same original recording together in one of five folds. We used 256 clips from folds 1 to 4 for training and decoder tuning. We kept the 64 clips from fold 5 for testing so that clips from the same original recording would not appear in both sets. The [list of selected clips](esc50-selection.csv) includes the fold for each clip.

We first trained one model on clean speech and another with a 50% chance of adding noise to each recording. We later tried 25% to see if we could keep more of the original model's accuracy on clean speech.

We randomly chose which recordings to mix with noise each epoch. For each one, we picked a noise clip and a starting point at random and repeated the clip if it was too short. We added the noise before computing the spectrogram.

We sampled the signal-to-noise ratio (SNR) uniformly between 0 and 20 dB. At 0 dB, the speech and noise have equal power. At 20 dB, the speech has 100 times the power of the noise. We tested each model on the original speech and on copies mixed at 20, 10, and 0 dB. We kept the noise clip and starting point the same for each recording across all three noise levels and all models.

## Training

We trained the model in PyTorch using AdamW with a weight decay of 0.01 and dropout of 0.1. We used batches of 16 recordings and accumulated gradients over two batches, giving an effective batch size of 32. The learning rate increased linearly for the first 2,000 updates and then decreased using a cosine schedule.

We originally planned to use a peak learning rate of 0.0003. We also tried half and twice that value. We used clean training recordings and seed 0 for all three runs and compared the WER on `dev-clean` using greedy decoding.

| Peak learning rate | WER after 5 epochs |
| ---: | ---: |
| 0.00015 | 52.13% |
| 0.0003 | 37.12% |
| 0.0006 | **31.21%** |

We continued training the model with the lowest WER and used 0.0006 for the remaining runs. We trained each model for 50 epochs and kept the checkpoint with the lowest WER on `dev-clean`.

### Training curve

The figure shows the training loss and development WER for the model trained with 50% noise augmentation and seed 0. WER decreased from 32.96% at epoch 5 to 19.70% at epoch 20 and reached its lowest value of 14.40% at epoch 48.

![CTC training loss and word error rate on clean development speech over 50 epochs. The lowest development error rate occurred at epoch 48.](figures/training-curve.png)

### Tuning the decoder

We used a beam width of 32 and tried all nine combinations of trigram weight (0.4, 0.8, 1.2) and word insertion score (−1, 0, 1). We tested each setting on the same 512 recordings from `dev-clean`, both with and without added noise, using the clean and 50% noise models trained with seed 0. A trigram weight of 0.4 and a word insertion score of 0 gave the lowest average WER.

## Results

Word error rate measures how many words the model predicted incorrectly, left out, or added. We counted these errors across all 2,620 test recordings and divided the total by the 52,576 words in the reference transcripts.

WER = (substitutions + deletions + insertions) / reference words × 100%

We trained a model for each noise probability using seeds 0, 1, and 2, giving us nine runs. The table shows the average test WER over the three seeds. We used greedy decoding for all nine models and compared the three decoding methods for the clean and 50% models. Lower WER is better.

| Training noise | Decoding method | Clean | 20 dB | 10 dB | 0 dB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0% | Greedy | 13.93% | 18.43% | 34.31% | 69.88% |
| 25% | Greedy | 14.00% | 15.81% | 21.79% | 44.61% |
| 50% | Greedy | 14.51% | 15.96% | 20.89% | 41.59% |
| 0% | Beam search | 13.64% | 18.11% | 33.94% | 69.99% |
| 50% | Beam search | 14.20% | 15.61% | 20.55% | 41.17% |
| 0% | Beam search with the trigram | 9.28% | 12.50% | 26.44% | 62.30% |
| 50% | Beam search with the trigram | **9.23%** | **10.21%** | **14.05%** | **32.05%** |

### Effect of background noise

With greedy decoding, adding noise 25% of the time gave us almost the same WER on clean speech as training without noise (14.00% compared to 13.93%). At 20 dB, the 25% model had the lowest WER for all three seeds, though the difference between the two models trained with noise was only 0.15 percentage points on average. At 10 and 0 dB, the 50% model worked best for all three seeds.

The largest improvement was at 0 dB, where adding noise half the time reduced WER from 69.88% to 41.59%. One possible explanation is that the model could hear the same sentence with different background sounds from one epoch to the next and still had to predict the same words. For seed 0, substitutions accounted for 10,394 of the 15,266 fewer errors at 0 dB.

### Effect of the word trigram

For the model trained with 50% noise augmentation, switching from greedy decoding to beam search at 0 dB reduced WER from 41.59% to 41.17%. Adding the trigram to the same search brought it down to 32.05%. As we saw in the “she sent me” example, the previous two words can help the model choose between similar-sounding words.

On clean speech, both models gave almost the same results with the trigram. At 0 dB, even with the trigram, the model trained on clean speech still had a WER of 62.30%. Training with noise made the biggest difference when the speech was hardest to hear.

## Ethical Considerations

One concern with using our model for automatic captions is that LibriSpeech mainly contains people reading English audiobooks. The model may make more mistakes for speakers whose accents or dialects are underrepresented in the training data. We did not measure WER separately by accent or dialect.

Voice recordings can contain personal information about the speaker and other people nearby. Anyone using the demo should ask permission before recording others. As the “be safe” example shows, even a short mistake can change the meaning of a sentence. A person should check medical or legal transcripts against the recording before relying on them.
