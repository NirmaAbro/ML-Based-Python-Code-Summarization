# Python Code Summarization with Seq2Seq

A small-scale PyTorch project that generates short English summaries of Python functions.

## Model
- GRU encoder-decoder (embedding size 256, hidden size 512)
- Cross-entropy loss, Adam optimizer (learning rate 0.001)
- Batch size 16, 5 epochs
- Greedy decoding

## Data
CodeSearchNet Python data from Hugging Face (`kejian/codesearchnet-python-raw`). Preprocessing keeps up to 500 training and 100 validation examples, with at most 200 code words and 30 summary words.

## Setup and usage
```bash
pip install torch datasets scikit-learn tqdm nltk rouge-score
python download_data_hf.py
python src/preprocessing.py
python src/train.py
python src/evaluate.py
python src/infer.py "def add(a, b): return a + b"
```

## Evaluation
`src/evaluate.py` reports BLEU-4 and ROUGE-L on the validation examples.

## Known limitations
- This is a learning project trained on a very small dataset.
- The training loop needs correction: decoder inputs and targets are not shifted, and start/end tokens are not added. Results should not be treated as reliable.
- The separate LSTM and attention files are not used by the current scripts.

## Future work
Fix the training loop, train on more data, add a held-out test set and integrate attention.

## Author
Nirma Abro
