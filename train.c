#include <stdio.h>
#include <math.h>
#include "network.h"

// -----------------------------------------------
// Evaluate accuracy on a dataset
// -----------------------------------------------
double evaluate(Network *net, Dataset *data) {
    int correct = 0;

    for (int n = 0; n < data->num_samples; n++) {
        double *input = &data->X[n * data->input_size];
        forward(net, input);

        // Pick argmax from output layer
        double *out   = net->layers[net->num_layers - 1].out;
        int     pred  = 0;
        for (int i = 1; i < NUM_CLASSES; i++)
            if (out[i] > out[pred]) pred = i;

        if (pred == data->Y[n]) correct++;
    }

    return (double)correct / data->num_samples * 100.0;
}

// -----------------------------------------------
// Training loop
// -----------------------------------------------
void train(Network *net, Dataset *train_data, Dataset *test_data) {
    int input_size = train_data->input_size;

    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        double total_loss = 0.0;

        for (int n = 0; n < train_data->num_samples; n++) {
            double *input  = &train_data->X[n * input_size];
            int     target = train_data->Y[n];

            forward(net, input);

            // Cross-entropy loss
            double prob = net->layers[net->num_layers - 1].out[target];
            if (prob > 1e-10)
                total_loss -= log(prob);

            backward(net, input, target);
        }

        double train_acc = evaluate(net, train_data);
        double test_acc  = evaluate(net, test_data);

        printf("Epoch %2d | Loss: %8.4f | Train Acc: %.2f%% | Test Acc: %.2f%%\n",
               epoch + 1, total_loss, train_acc, test_acc);
    }
}
