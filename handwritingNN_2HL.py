# handwritingNN_2HL.py
# created: 10-24-26
# author: Jake Stone
#   This toy project is meant to teach the author how neural networks are
#   created and how they function by accomplishing a simple ML task.
#   The task is to classify handwritten digits from the MNIST dataset.

import time
import matplotlib.pyplot as plt
import numpy as np
from handwritingNN_functions import lRELU, softmax, loss, accuracy, dlRELU
from handwritingNN_functions import forward_pass_2HL as forward_pass
from handwritingNN_functions import backward_pass_2HL as backward_pass
from handwritingNN_functions import gradient_check_2HL as gradient_check
from os.path import join
from readMNISTDataset import MnistDataloader
from tqdm import tqdm

# Neural Network parameters
B = 60      # batch size
H1 = 64     # number of nodes in first hidden layer
H2 = 64     # number of nodes in second hidden layer
Mn = 0.01   # leaky RELU negative slope >= 0
Mp = 1      # leaky RELU positive slope > Mn
rate = 0.1  # learning rate
epochs = 15 # number of times each image is trained on

# Set filename to save trained model under
output_name = 'NN_' + str(H1) + '_' + str(H2)

# Set file paths to MNIST Datasets
input_path = './'
training_images_filepath = join(input_path, 'train-images.idx3-ubyte')
training_labels_filepath = join(input_path, 'train-labels.idx1-ubyte')
test_images_filepath = join(input_path, 't10k-images.idx3-ubyte')
test_labels_filepath = join(input_path, 't10k-labels.idx1-ubyte')

# Load MNIST dataset
mnist_dataloader = MnistDataloader(training_images_filepath, training_labels_filepath, test_images_filepath, test_labels_filepath)
(x_train, y_train), (x_test, y_test) = mnist_dataloader.load_data()

# Convert data to (N, 784) float array, with one-hot encoded labels (N, 10)
xTrain3D = np.array(x_train)
xTest3D = np.array(x_test)
xTrain2D = xTrain3D.reshape(xTrain3D.shape[0], -1)
xTest2D = xTest3D.reshape(xTest3D.shape[0], -1)
xTrain = xTrain2D.astype(np.float32)/255.0
xTest = xTest2D.astype(np.float32)/255.0

yTrain1D = np.array(y_train)
yTest1D = np.array(y_test)
yTrain = np.eye(10)[yTrain1D]
yTest = np.eye(10)[yTest1D]

n = xTrain.shape[0]
pixels = xTrain.shape[1]
assert n == yTrain.shape[0], "Number of train images != number of train labels"
assert pixels == xTest.shape[1], "Test images are a different size than train images"
assert xTest.shape[0] == yTest.shape[0], "Number of test images != number of test labels"



# Initialize weights and biases
w1 = np.random.normal(0, np.sqrt(2/pixels), (pixels, H1))
b1 = np.zeros(H1)
w2 = np.random.normal(0, np.sqrt(2/H1), (H1, H2))
b2 = np.zeros(H2)
w3 = np.random.normal(0, np.sqrt(2/H2), (H2, 10))
b3 = np.zeros(10)

a1, a2, P = forward_pass(Mn, Mp, xTest, w1, b1, w2, b2, w3, b3)
L = loss(yTest, P).mean()
A = accuracy(yTest, P)

# Training loop
times = [0]
iterations = [0]
losses = [L]
accuracies = [A]
A_last = A
A_best = A
w1_best, w2_best, w3_best = w1.copy(), w2.copy(), w3.copy()
b1_best, b2_best, b3_best = b1.copy(), b2.copy(), b3.copy()
with tqdm(total=n*epochs, unit="img") as pbar:
    for k in range(epochs):
        i = 0
        idx = np.random.permutation(n)      # Randomize training data order
        while i < n:
            time_1 = time.time()
            j = i + B
            if j > n:
                j = n

            # Run forward pass
            X = xTrain[idx[i:j], :]
            Y = yTrain[idx[i:j], :]
            a1, a2, P = forward_pass(Mn, Mp, X, w1, b1, w2, b2, w3, b3)

            # Run backward pass
            dL_dw1, dL_db1, dL_dw2, dL_db2, dL_dw3, dL_db3 = backward_pass(Mn, Mp, X, a1, w2, a2, w3, P, Y)

            # gradient_check(Mn, Mp, X, w1, b1, w2, b2, w3, b3, Y, dL_dw1, dL_db1, dL_dw2, dL_db2, dL_dw3, dL_db3)

            # Update weights
            w1 -= rate*dL_dw1
            b1 -= rate*dL_db1
            w2 -= rate*dL_dw2
            b2 -= rate*dL_db2
            w3 -= rate*dL_dw3
            b3 -= rate*dL_db3

            # Iterate
            time_2 = time.time()
            times.append(times[-1] + time_2 - time_1)
            iterations.append(i + k*n)
            pbar.update(j - i)
            i = j

            # Test current weights
            a1, a2, P = forward_pass(Mn, Mp, xTest, w1, b1, w2, b2, w3, b3)
            L = loss(yTest, P).mean()
            losses.append(L)
            A = accuracy(yTest, P)
            accuracies.append(A)
            pbar.set_postfix(loss=f"{L:.4f}", acc=f"{A:.4f}")

            # Save best model
            if A > A_best:
                A_best = A
                w1_best, w2_best, w3_best = w1.copy(), w2.copy(), w3.copy()
                b1_best, b2_best, b3_best = b1.copy(), b2.copy(), b3.copy()

        rate = rate*0.9

print("Best accuracy: " + str(A_best))



# Save trained model
np.savez(output_name + '.npz', \
         weights1=w1_best, biases1=b1_best, \
         weights2=w2_best, biases2=b2_best, \
         weights3=w3_best, biases3=b3_best, \
         lRELU_neg=Mn, lRELU_pos=Mp)

# Plot loss and accuracy over images seen
fig1, (ax11, ax12) = plt.subplots(2, 1, sharex=True)
ax11.plot(iterations, losses)
ax11.set_yscale("log")
ax11.set_ylabel("loss")
ax12.plot(iterations, accuracies)
ax12.set_ylabel("accuracy")
ax12.set_xlabel("training images seen")
plt.savefig(output_name + "_fig1.png")

# Plot loss and accuracy over time
fig2, (ax21, ax22) = plt.subplots(2, 1, sharex=True)
ax21.plot(times, losses)
ax21.set_yscale("log")
ax21.set_ylabel("loss")
ax22.plot(times, accuracies)
ax22.set_ylabel("accuracy")
ax22.set_xlabel("training time (s)")
plt.savefig(output_name + "_fig2.png")
