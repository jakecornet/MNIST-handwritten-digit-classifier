# handwritingNN_test2HL.py
# created: 11-15-26
# author: Jake Stone
#   Load a trained handwritingNN model, test its accuracy on the test set,
#   and classify specific handwriting images

import numpy as np
import matplotlib.pyplot as plt
from handwritingNN_functions import lRELU, softmax, loss, accuracy
# from handwritingNN_functions import forward_pass_1HL as forward_pass
from handwritingNN_functions import forward_pass_2HL as forward_pass
from os.path import join
from readMNISTDataset import MnistDataloader

# Set filename of trained model
model_name = 'NN_64_64'

# Set number of images to show
images = 10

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
xTest3D = np.array(x_test)
xTest2D = xTest3D.reshape(xTest3D.shape[0], -1)
xTest = xTest2D.astype(np.float32)/255.0

yTest1D = np.array(y_test)
yTest = np.eye(10)[yTest1D]

n = xTest.shape[0]
assert n == yTest.shape[0], "Number of test images != number of test labels"



# Load trained model
model = np.load(model_name + '.npz')
w1 = model["weights1"]
b1 = model["biases1"]
w2 = model["weights2"]
b2 = model["biases2"]
w3 = model["weights3"]
b3 = model["biases3"]
Mn = float(model["lRELU_neg"])
Mp = float(model["lRELU_pos"])

# Test accuracy of trained model
a1, a2, P = forward_pass(Mn, Mp, xTest, w1, b1, w2, b2, w3, b3)
A = accuracy(yTest, P)
print("Model is " + str(A*100) + '% accurate on the test set.')



# Display a few images and the model's guessed categories
def show_images(images, title_texts):
    cols = 5
    rows = int(len(images)/cols) + 1
    plt.figure(figsize=(30,20))
    index = 1    
    for x in zip(images, title_texts):        
        image = x[0]        
        title_text = x[1]
        plt.subplot(rows, cols, index)        
        plt.imshow(image, cmap=plt.cm.gray)
        if (title_text != ''):
            plt.title(title_text, fontsize = 15);        
        index += 1

idx = np.random.choice(n, size=images, replace=False)
a1, a2, P = forward_pass(Mn, Mp, xTest[idx, :], w1, b1, w2, b2, w3, b3)
classes = np.argmax(P, axis=1)
scores = np.max(P, axis=1)
images_2_show = []
labels_2_show = []
for i in range (images):
    images_2_show.append(x_test[idx[i]])
    labels_2_show.append('Test image [' + str(idx[i]) + '] is ' + str(y_test[idx[i]]) + \
                         '\nClassified as ' + str(classes[i]) + \
                         '\nwith ' + str(scores[i]*100) + '% confidence')
show_images(images_2_show, labels_2_show)
plt.savefig(model_name + "_fig3.png")
