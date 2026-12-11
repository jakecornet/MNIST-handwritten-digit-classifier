# handwritingNN_functions.py
# created: 11-15-26
# author: Jake Stone
#   Functions for running the handwritingNN_XXX.py files

import numpy as np

# lRELU activation function
def lRELU(neg_slope, pos_slope, x):
    mask = x <= 0
    slopes = mask*neg_slope - (mask - 1)*pos_slope
    return slopes*x

# softmax activation function
def softmax(z):
    ez = np.exp(z - z.max(axis=1, keepdims=True))
    return ez/np.sum(ez, axis=1, keepdims=True)

# Loss function: categorical cross-entropy
def loss(y_real, y_pred):
    y_pred_safe = np.clip(y_pred, 1e-12, 1.0)
    return -(y_real*np.log(y_pred_safe)).sum(axis=1)

# Accuracy function
def accuracy(y_real, y_pred):
    return (y_pred.argmax(axis=1) == y_real.argmax(axis=1)).mean()

# Perform the forward pass for a NN with 1 hidden layer
def forward_pass_1HL(Mn, Mp, x, w1, b1, w2, b2):
    z1 = x@w1 + b1
    a1 = lRELU(Mn, Mp, z1)
    z2 = a1@w2 + b2
    return a1, softmax(z2)

# Perform the forward pass for a NN with 2 hidden layers
def forward_pass_2HL(Mn, Mp, x, w1, b1, w2, b2, w3, b3):
    z1 = x@w1 + b1
    a1 = lRELU(Mn, Mp, z1)
    z2 = a1@w2 + b2
    a2 = lRELU(Mn, Mp, z2)
    z3 = a2@w3 + b3
    return a1, a2, softmax(z3)

# Derivative of lRELU function
def dlRELU(neg_slope, pos_slope, z):
    mask = z <= 0
    return mask*neg_slope - (mask - 1)*pos_slope

# Perform the backward pass for a NN with 1 hidden layer
def backward_pass_1HL(Mn, Mp, x, a1, w2, P, Y):
    B = P.shape[0]

    # Second layer
    dL_dz2 = (P - Y)/B
    dL_db2 = np.ones(B)@dL_dz2
    dL_dw2 = np.transpose(a1)@dL_dz2
    dL_da1 = dL_dz2@np.transpose(w2)

    # First layer
    dL_dz1 = dL_da1*dlRELU(Mn, Mp, a1)
    dL_db1 = np.ones(B)@dL_dz1
    dL_dw1 = np.transpose(x)@dL_dz1

    return dL_dw1, dL_db1, dL_dw2, dL_db2

# Perform the backward pass for a NN with 2 hidden layers
def backward_pass_2HL(Mn, Mp, x, a1, w2, a2, w3, P, Y):
    B = P.shape[0]

    # Third layer
    dL_dz3 = (P - Y)/B
    dL_db3 = np.ones(B)@dL_dz3
    dL_dw3 = np.transpose(a2)@dL_dz3
    dL_da2 = dL_dz3@np.transpose(w3)

    # Second layer
    dL_dz2 = dL_da2*dlRELU(Mn, Mp, a2)
    dL_db2 = np.ones(B)@dL_dz2
    dL_dw2 = np.transpose(a1)@dL_dz2
    dL_da1 = dL_dz2@np.transpose(w2)

    # First layer
    dL_dz1 = dL_da1*dlRELU(Mn, Mp, a1)
    dL_db1 = np.ones(B)@dL_dz1
    dL_dw1 = np.transpose(x)@dL_dz1

    return dL_dw1, dL_db1, dL_dw2, dL_db2, dL_dw3, dL_db3

# Verify the gradient matches expectations for NN with 1 hidden layer
def gradient_check_1HL(Mn, Mp, x, w1, b1, w2, b2, Y, dL_dw1, dL_db1, dL_dw2, dL_db2):
    for i in range(1000):
        a = np.random.randint(0, w1.shape[0])
        b = np.random.randint(0, w1.shape[1])
        epsilon = np.zeros(w1.shape)
        epsilon[a, b] = 1e-5
        a1_test1, P_test1 = forward_pass_1HL(Mn, Mp, x, w1 + epsilon, b1, w2, b2)
        L_test1 = np.mean(loss(Y, P_test1))
        a1_test2, P_test2 = forward_pass_1HL(Mn, Mp, x, w1 - epsilon, b1, w2, b2)
        L_test2 = np.mean(loss(Y, P_test2))
        g = (L_test1 - L_test2)/(2*1e-5)
        error = np.absolute(g - dL_dw1[a, b])/max(np.absolute(g) + np.absolute(dL_dw1[a, b]), 1e-12)
        if error >= 1e-7:
            print("w1", i, g, dL_dw1[a, b], g - dL_dw1[a, b], error)

    for i in range(1000):
        a = np.random.randint(0, w2.shape[0])
        b = np.random.randint(0, w2.shape[1])
        epsilon = np.zeros(w2.shape)
        epsilon[a, b] = 1e-5
        a1_test1, P_test1 = forward_pass_1HL(Mn, Mp, x, w1, b1, w2 + epsilon, b2)
        L_test1 = np.mean(loss(Y, P_test1))
        a1_test2, P_test2 = forward_pass_1HL(Mn, Mp, x, w1, b1, w2 - epsilon, b2)
        L_test2 = np.mean(loss(Y, P_test2))
        g = (L_test1 - L_test2)/(2*1e-5)
        error = np.absolute(g - dL_dw2[a, b])/max(np.absolute(g) + np.absolute(dL_dw2[a, b]), 1e-12)
        if error >= 1e-7:
            print("w2", i, g, dL_dw2[a, b], g - dL_dw2[a, b], error)

    for i in range(1000):
        a = np.random.randint(0, b1.shape[0])
        epsilon = np.zeros(b1.shape)
        epsilon[a] = 1e-5
        a1_test1, P_test1 = forward_pass_1HL(Mn, Mp, x, w1, b1 + epsilon, w2, b2)
        L_test1 = np.mean(loss(Y, P_test1))
        a1_test2, P_test2 = forward_pass_1HL(Mn, Mp, x, w1, b1 - epsilon, w2, b2)
        L_test2 = np.mean(loss(Y, P_test2))
        g = (L_test1 - L_test2)/(2*1e-5)
        error = np.absolute(g - dL_db1[a])/max(np.absolute(g) + np.absolute(dL_db1[a]), 1e-12)
        if error >= 1e-7:
            print("b1", i, g, dL_db1[a], g - dL_db1[a], error)

    for i in range(1000):
        a = np.random.randint(0, b2.shape[0])
        epsilon = np.zeros(b2.shape)
        epsilon[a] = 1e-5
        a1_test1, P_test1 = forward_pass_1HL(Mn, Mp, x, w1, b1, w2, b2 + epsilon)
        L_test1 = np.mean(loss(Y, P_test1))
        a1_test2, P_test2 = forward_pass_1HL(Mn, Mp, x, w1, b1, w2, b2 - epsilon)
        L_test2 = np.mean(loss(Y, P_test2))
        g = (L_test1 - L_test2)/(2*1e-5)
        error = np.absolute(g - dL_db2[a])/max(np.absolute(g) + np.absolute(dL_db2[a]), 1e-12)
        if error >= 1e-7:
            print("b2", i, g, dL_db2[a], g - dL_db2[a], error)

# Verify the gradient matches expectations for NN with 2 hidden layers
def gradient_check_2HL(Mn, Mp, x, w1, b1, w2, b2, w3, b3, Y, dL_dw1, dL_db1, dL_dw2, dL_db2, dL_dw3, dL_db3):
    for i in range(1000):
        a = np.random.randint(0, w1.shape[0])
        b = np.random.randint(0, w1.shape[1])
        epsilon = np.zeros(w1.shape)
        epsilon[a, b] = 1e-5
        a1_test1, a2_test1, P_test1 = forward_pass_2HL(Mn, Mp, x, w1 + epsilon, b1, w2, b2, w3, b3)
        L_test1 = np.mean(loss(Y, P_test1))
        a1_test2, a2_test2, P_test2 = forward_pass_2HL(Mn, Mp, x, w1 - epsilon, b1, w2, b2, w3, b3)
        L_test2 = np.mean(loss(Y, P_test2))
        g = (L_test1 - L_test2)/(2*1e-5)
        error = np.absolute(g - dL_dw1[a, b])/max(np.absolute(g) + np.absolute(dL_dw1[a, b]), 1e-12)
        if error >= 1e-7:
            print("w1", i, g, dL_dw1[a, b], g - dL_dw1[a, b], error)

    for i in range(1000):
        a = np.random.randint(0, w2.shape[0])
        b = np.random.randint(0, w2.shape[1])
        epsilon = np.zeros(w2.shape)
        epsilon[a, b] = 1e-5
        a1_test1, a2_test1, P_test1 = forward_pass_2HL(Mn, Mp, x, w1, b1, w2 + epsilon, b2, w3, b3)
        L_test1 = np.mean(loss(Y, P_test1))
        a1_test2, a2_test2, P_test2 = forward_pass_2HL(Mn, Mp, x, w1, b1, w2 - epsilon, b2, w3, b3)
        L_test2 = np.mean(loss(Y, P_test2))
        g = (L_test1 - L_test2)/(2*1e-5)
        error = np.absolute(g - dL_dw2[a, b])/max(np.absolute(g) + np.absolute(dL_dw2[a, b]), 1e-12)
        if error >= 1e-7:
            print("w2", i, g, dL_dw2[a, b], g - dL_dw2[a, b], error)

    for i in range(1000):
        a = np.random.randint(0, w3.shape[0])
        b = np.random.randint(0, w3.shape[1])
        epsilon = np.zeros(w3.shape)
        epsilon[a, b] = 1e-5
        a1_test1, a2_test1, P_test1 = forward_pass_2HL(Mn, Mp, x, w1, b1, w2, b2, w3 + epsilon, b3)
        L_test1 = np.mean(loss(Y, P_test1))
        a1_test2, a2_test2, P_test2 = forward_pass_2HL(Mn, Mp, x, w1, b1, w2, b2, w3 - epsilon, b3)
        L_test2 = np.mean(loss(Y, P_test2))
        g = (L_test1 - L_test2)/(2*1e-5)
        error = np.absolute(g - dL_dw3[a, b])/max(np.absolute(g) + np.absolute(dL_dw3[a, b]), 1e-12)
        if error >= 1e-7:
            print("w3", i, g, dL_dw3[a, b], g - dL_dw3[a, b], error)

    for i in range(1000):
        a = np.random.randint(0, b1.shape[0])
        epsilon = np.zeros(b1.shape)
        epsilon[a] = 1e-5
        a1_test1, a2_test1, P_test1 = forward_pass_2HL(Mn, Mp, x, w1, b1 + epsilon, w2, b2, w3, b3)
        L_test1 = np.mean(loss(Y, P_test1))
        a1_test2, a2_test2, P_test2 = forward_pass_2HL(Mn, Mp, x, w1, b1 - epsilon, w2, b2, w3, b3)
        L_test2 = np.mean(loss(Y, P_test2))
        g = (L_test1 - L_test2)/(2*1e-5)
        error = np.absolute(g - dL_db1[a])/max(np.absolute(g) + np.absolute(dL_db1[a]), 1e-12)
        if error >= 1e-7:
            print("b1", i, g, dL_db1[a], g - dL_db1[a], error)

    for i in range(1000):
        a = np.random.randint(0, b2.shape[0])
        epsilon = np.zeros(b2.shape)
        epsilon[a] = 1e-5
        a1_test1, a2_test1, P_test1 = forward_pass_2HL(Mn, Mp, x, w1, b1, w2, b2 + epsilon, w3, b3)
        L_test1 = np.mean(loss(Y, P_test1))
        a1_test2, a2_test2, P_test2 = forward_pass_2HL(Mn, Mp, x, w1, b1, w2, b2 - epsilon, w3, b3)
        L_test2 = np.mean(loss(Y, P_test2))
        g = (L_test1 - L_test2)/(2*1e-5)
        error = np.absolute(g - dL_db2[a])/max(np.absolute(g) + np.absolute(dL_db2[a]), 1e-12)
        if error >= 1e-7:
            print("b2", i, g, dL_db2[a], g - dL_db2[a], error)

    for i in range(1000):
        a = np.random.randint(0, b3.shape[0])
        epsilon = np.zeros(b3.shape)
        epsilon[a] = 1e-5
        a1_test1, a2_test1, P_test1 = forward_pass_2HL(Mn, Mp, x, w1, b1, w2, b2, w3, b3 + epsilon)
        L_test1 = np.mean(loss(Y, P_test1))
        a1_test2, a2_test2, P_test2 = forward_pass_2HL(Mn, Mp, x, w1, b1, w2, b2, w3, b3 - epsilon)
        L_test2 = np.mean(loss(Y, P_test2))
        g = (L_test1 - L_test2)/(2*1e-5)
        error = np.absolute(g - dL_db3[a])/max(np.absolute(g) + np.absolute(dL_db3[a]), 1e-12)
        if error >= 1e-7:
            print("b3", i, g, dL_db3[a], g - dL_db3[a], error)
