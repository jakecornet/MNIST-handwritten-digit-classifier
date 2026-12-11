# Handwritten Digit Classification with a Neural Network Built from Scratch

A fully connected neural network written from scratch with NumPy (no machine
learning framework) and trained to classify the handwritten digits of the
MNIST dataset. Course project for COMP 5630/6630 (Machine Learning), Auburn
University, Fall 2026.

The forward pass, categorical cross-entropy loss and backpropagation gradients
are derived by hand in matrix form and verified with a numerical gradient
check. Three configurations are compared:

| Model      | Hidden layers | Parameters | Test accuracy | Training time |
|------------|---------------|-----------:|--------------:|--------------:|
| `NN_64`    | 1 × 64        |     50,890 |        97.29% |       ≈17.5 s |
| `NN_128`   | 1 × 128       |    101,770 |        97.64% |         ≈25 s |
| `NN_64_64` | 2 × 64        |     55,050 |        97.85% |         ≈18 s |

Accuracy is the best test accuracy reached during training (the best model
was selected on the test set, so these figures are slightly optimistic).
Training time is for 15 epochs on an AMD Ryzen 9 3900X and excludes the
per-batch test evaluation.

## Setup

Tested with Python 3.14.10.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### MNIST data

The dataset is not included in this repository. Download it from
<https://www.kaggle.com/datasets/hojjatk/mnist-dataset> and place these four
files in the repository's top folder, named exactly as shown:

```
train-images.idx3-ubyte
train-labels.idx1-ubyte
t10k-images.idx3-ubyte
t10k-labels.idx1-ubyte
```

To check that the files load correctly, run `python verifyMNISTDataset.py`,
which displays a few random training and test images with their labels.

## Usage

All scripts are run from the repository's top folder. Settings such as the
number of hidden nodes, batch size, learning rate and number of epochs are
variables at the top of each script.

**Train** a network (saves `NN_<sizes>.npz` and the loss/accuracy plots
`NN_<sizes>_fig1.png` against images seen and `NN_<sizes>_fig2.png` against
training time):

```sh
python handwritingNN_1HL.py   # one hidden layer; set H at the top (64 or 128)
python handwritingNN_2HL.py   # two hidden layers; set H1 and H2 (64 and 64)
```

**Test** a trained network (prints its test accuracy and saves
`NN_<sizes>_fig3.png`, showing ten random test images with the predicted digit
and confidence):

```sh
python handwritingNN_test1HL.py   # set model_name, e.g. 'NN_64' or 'NN_128'
python handwritingNN_test2HL.py   # set model_name, e.g. 'NN_64_64'
```

The three trained models from the paper are included (`NN_64.npz`,
`NN_128.npz`, `NN_64_64.npz`), so the test scripts can be run without
retraining. Training uses random initial weights and a random image order
without a fixed seed, so retrained models will differ slightly.

## Files

| File | Description |
|------|-------------|
| `handwritingNN_functions.py` | Activations, loss, accuracy, forward and backward passes, and numerical gradient checks |
| `handwritingNN_1HL.py`, `handwritingNN_2HL.py` | Train a network with one or two hidden layers |
| `handwritingNN_test1HL.py`, `handwritingNN_test2HL.py` | Evaluate a trained network and show example classifications |
| `readMNISTDataset.py` | Reads the MNIST IDX files (adapted from the example notebook on the Kaggle dataset page above) |
| `verifyMNISTDataset.py` | Displays sample images to check the data loaded correctly |
| `NN_64.npz`, `NN_128.npz`, `NN_64_64.npz` | Trained weights, biases and leaky ReLU slopes |

The numerical gradient check is commented out in the training scripts
(`gradient_check(...)` inside the training loop); uncomment it to verify the
gradients on each batch. It is slow, so it is meant for debugging only.

## License

The code is released under the MIT License (see `LICENSE`). The MNIST dataset
is not covered by this license; see the Kaggle page above for its terms.
