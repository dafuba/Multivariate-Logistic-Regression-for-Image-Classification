#include <assert.h>
#include <stdio.h>
#include <stdlib.h> // exit
#include <string.h>
#include <stdbool.h>
#include <math.h>
#include <limits.h>

#define LEARNING_RATE 0.01
#define MAX_ITER 10000

int read_csv(char* filename, int n, int d, double x[n][d], double y[d]) {
    FILE* f = fopen(filename, "r");
    if (f == NULL) {
        printf("%s cannot be found", filename);
        exit(2);
    } // let's now continue as if f is not NULL (otherwise we have already aborted)
    // discard the first line (let's hope that it's not longer than that)
    // BUG ALERT: do not write this in production code but find out how to safely read a full line.
    char line[65536];
    fgets(line, 65536, f);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < d; j++) {
            int ret = fscanf(f, "%lf,", &x[i][j]);
            if (ret == EOF) {
                fclose(f);
                return i;
            }
        }
        int ret = fscanf(f, "%lf", &y[i]);
        if (ret == EOF) {
            fclose(f);
            return i;
        }
    }
    fclose(f);
    return n;
}

void check_usage(int argc, char **argv) {
    if (argc != 5) {
        printf("usage: %s <n> <d> <filename.csv> <k> <distance-metric>\n", argv[0]);
        printf("<n> number of data points to be read\n");
        printf("<d> dimensionality of data points\n");
        printf("<filename.csv> contains the data to be classified (1st line will be ignored)\n");
        printf("<k> number of cross-validation\n");
        exit(1);
    }
}

double sigmoid(double x){
    return 1.0 / (1.0 + exp(-x));
}

void train_model(int size, int n, int d, double train_x[size][d], double train_y[size], double weights[d+1]){
    double h;

    // Reset sum for each iteration
    for (int iter=0; iter<MAX_ITER; iter++){
        for (int b=0; b<size; b++){
            double sum = 0;  // Reset sum for each data point

            for (int c=0; c<=d; c++){
                sum += weights[c] * train_x[b][c];
            }

            h = sigmoid(sum);

            //gradient descent
            for (int c=0; c<=d; c++){
                weights[c] -= LEARNING_RATE * (h - train_y[b]) * train_x[b][c] / size;
            }
        }
    }
}

//predict using the trained logistic regression model
double predict(int n, int d, int k, double weights[d+1], double test_x[d]){
    double prediction = weights[0];

    for (int i=0; i<d; i++){
        prediction += weights[i+1] * test_x[i];
    }
    return sigmoid(prediction);
}

void logistic_regression(int n, int d, int k, double x[n][d], double y[n]) {
    int k_fold;
    double weights[d + 1]; //bias included in the weights
    int size = n - n / k;
    double train_x[size][d];
    double test_x[n / k][d];
    double test_y[size];
    double train_y[n / k];
    double accuracy_sum = 0.0;
    for (int fold = 0; fold < k; fold++) {
        k_fold = n / k;
        for (int a = 0; a < d+1; a++) {
            weights[a] = 0.0;
        }

        // Separate training and testing data correctly
        int train_index = 0;
        int test_index = 0;
        for (int data = 0; data < n; data++) {
            if (data >= fold * k_fold && data < (fold + 1) * k_fold) {
                for (int a = 0; a < d; a++) {
                    test_x[test_index][a] = x[data][a];
                }
                test_y[test_index] = y[data];
                test_index++;
            } else {
                for (int a = 0; a < d; a++) {
                    train_x[train_index][a] = x[data][a];
                }
                train_y[train_index] = y[data];
                train_index++;
            }
        }

        train_model(size,n,d,train_x,train_y,weights);

        //evaluate model on testing part
        double accuracy;

        int correct_predictions = 0;
        double instance_x[d];
        for (int i = 0; i < n / k; i++) {
            for (int j=0; j<d; j++){
                instance_x[j] = test_x[i][j];
            }
            double probability = predict(n,d,k,weights,instance_x);
            int predicted_class = (probability >= 0.5) ? 1 : 0;
            if (predicted_class == test_y[i]){
                correct_predictions++;
            }
        }
        accuracy = (double) correct_predictions / (n/k);
        accuracy_sum += accuracy;
        printf("Fold %d Accuracy = %.2lf%%\n", fold+1, accuracy * 100);
    }
    accuracy_sum /= k;
    printf("Average accuracy = %lf", accuracy_sum * 100.0);
    train_model(n, n, d, x,y, weights);
    for (int a=0; a<d+1; a++){
        printf("x%d = %.2lf\n", a+1, weights[a]);
    }
}


int main(int argc, char **argv) {
    check_usage(argc, argv);
    int n = atoi(argv[1]);
    int d = atoi(argv[2]);
    char *filename = argv[3];
    int k = atoi(argv[4]);
    double x[n][d];
    double y[n];
    n = read_csv(filename, n, d, x, y);
    logistic_regression(n, d, k, x, y);
    return 0;
}