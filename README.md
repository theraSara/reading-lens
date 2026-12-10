# Reading lens

An interactive website that shows how people read a text, how a language model's surprisal predicts
their reading times, and which model features are active on each word.

- Pick a corpus (Provo, OneStop, Natural Stories) and a reading measure (first fixation, gaze duration,
  total reading time, self-paced reading time).
- Each word is coloured by how far people were from the prediction; a sentence trace plots human and
  predicted reading time under the words.
- Click a word to see how its prediction is built (length, frequency, position, surprisal) and which
  sparse autoencoder (SAE) features of GPT-2 small are active on it.

Live site: https://therasara.github.io/reading-lens/
