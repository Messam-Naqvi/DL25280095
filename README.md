# Deep learning assignment 1: neural networks from scratch

Coursework. The notebook `25280095.ipynb` and the written report `25280095_DL_Assign1_Report.pdf`.

The task is a 4-class classification problem on a tabular listings dataset (neighbourhood group, room type, minimum nights, an amenity score, review count, availability, and a `price_class` label from 0 to 3). About 56% of rows are in class 1, so a model that always predicts class 1 scores 0.563.

What the notebook does:

- A `ManualMLP` in NumPy with two hidden layers, hand-written forward pass, backprop, softmax and cross-entropy, trained with plain gradient descent (200 epochs, learning rate 0.1) using sigmoid and then ReLU activations.
- A comparison of mean gradient magnitudes per layer over training for the two activations, to look at vanishing gradients.
- A PyTorch network (`MyNet`, 64 and 32 hidden units) on the same features, with a feature-importance printout.
- A small `SharedBiasNet` used to inspect the gradient of a bias shared across outputs.

## State of the results

The saved outputs show the NumPy MLP's validation accuracy staying at 0.563 (the majority-class rate) for both activations, and the final test accuracy printed for the PyTorch model is 0.1307. I have not changed the notebook, so these are the outputs as they were submitted. The notebook also reads `test.csv` for both the train and test frames in its first cell, which may explain the odd test number and is worth checking before reusing the code.

## Running it

The CSV files were loaded from `/content` in Colab and are not in this repository. Needs NumPy, pandas, seaborn, scikit-learn, matplotlib and PyTorch.
