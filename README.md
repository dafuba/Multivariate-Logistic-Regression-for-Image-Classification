#Logistic-Regression
The file will contain the PDF file for the project, MNIST 0-1 dataset, Python implementation in LaTeX form, as well as an additional Cats and Dogs Classification file.

The C program will only use the MNIST dataset as input, whereas for Python, it can use both MNIST and the animal classification.

Explanation on the C program:
The header files and constants section includes necessary C standard libraries and defines two important constants,which are ’LEARNING RATE’ and ’MAX ITER’. The ’LEARNING RATE (learning rate) is used in gradient descent during model training and the ’MAX ITER’ (maximum number of interations) is used for the gradientdescent loop.

 #include <stdio.h>
#include <stdlib.h> // exit
#include <math.h>

#define LEARNING_RATE 0.01
#define MAX_ITER 10000

’read csv’ function is also implemented so that the program can read data from MNIST csv file. It takes the filename, the numberofdata points n, dimensionality of datapoints d, and two arrays (x for data, y for classes).The program includes a sigmoid function that implements the sigmoid activation function used in logisitc regression.

In the ’train model’ function, the logistic regression model is trained using gradient descent. It takes the size of the training set, the number of data points, dimensionality, training data, training classes, and weights. The weights are updated using the logistic regression gradient descent formula

The ’predict’ function makes predictions using thetrained logistic regression model on test data. It takesnumber of data points, dimensionality, weights, and test data. It returns the sigmoid of the predicted value. In ’logistic regression’ function, the k-fold cross validation for logistic regression is implemented. It initializes weights, seperates data into training and testing  sets for each fold, trains the model, and evaluates accuracy. The average accuracy across folds is then printed.

The program will also print out all the weights and bias at the end of the Cross-validation to output the overall model.


