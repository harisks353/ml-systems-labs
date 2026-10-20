\# Lab 2: A Neural Network from Scratch



\## 1. Goal

Design and implement a two-hidden-layer feedforward neural network from scratch using NumPy, validate analytical gradients using numerical gradient checking, train the model on the `load\_digits` dataset across multiple hyperparameters, and analyze computational timing.



\## 2. Method

\- \*\*Dataset\*\*: `load\_digits` (8x8 grayscale images, 64 features) scaled by 1/16, stratified 70/30 train/test split.

\- \*\*Architecture\*\*: 64 -> W -> ReLU -> W -> ReLU -> 10 Softmax (tested for W=16 and W=64).

\- \*\*Optimization\*\*: Mini-batch gradient descent (batch size 32, 50 epochs) tested for learning rates \[0.001, 0.01, 0.1].

\- \*\*Gradient Check\*\*: Centered difference approximation with epsilon=1e-5 compared against analytical chain-rule derivatives on 10 randomly selected weights.



\## 3. Results

\- \*\*Gradient Checking\*\*: 10/10 weights passed with relative error < 1e-6 (actual relative errors \~ 1e-8).

\- \*\*Training Performance\*\*:

&#x20; - W=16, lr=0.1: Test Accuracy = 76.11%

&#x20; - W=64, lr=0.1: Test Accuracy = 94.07%

&#x20; - Lower learning rates (0.001, 0.01) remained around baseline random guess (\~10.19%) within 50 epochs.

\- \*\*Timing Breakdown (Median of 100 runs)\*\*:

&#x20; - Median Forward Pass: 0.1253 ms

&#x20; - Median Backward Pass: 0.1633 ms

&#x20; - Ratio (Backward / Forward): 1.30x



\## 4. Conclusions

1\. \*\*Numerical Gradient Checking Validation\*\*: Achieving a relative error well below 1e-6 confirms the exact analytical derivation and implementation of the backpropagation chain rule.

2\. \*\*Impact of Learning Rate and Capacity\*\*: With standard normal initialization (std=0.01), higher learning rates (0.1) and increased hidden layer capacity (W=64) are essential for rapid convergence and high classification accuracy (94.07%).

3\. \*\*Computational Asymmetry in Matrix Multiplication\*\*: The backward pass takes longer than the forward pass because backpropagation requires two matrix multiplications per layer (one for weight gradients, one for propagating error backward), whereas forward propagation requires only one.

