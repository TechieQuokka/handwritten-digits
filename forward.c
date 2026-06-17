#include <math.h>
#include "network.h"

// -----------------------------------------------
// Softmax (in-place)
// -----------------------------------------------
void softmax(double *x, int n) {
    double max = x[0];
    for (int i = 1; i < n; i++)
        if (x[i] > max) max = x[i];

    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        x[i] = exp(x[i] - max);
        sum  += x[i];
    }
    for (int i = 0; i < n; i++)
        x[i] /= sum;
}

// -----------------------------------------------
// Sigmoid
// -----------------------------------------------
static double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

// -----------------------------------------------
// Forward pass
// Hidden layers: sigmoid
// Output layer:  softmax
// -----------------------------------------------
void forward(Network *net, double *input) {
    double *prev_out = input;

    for (int l = 0; l < net->num_layers; l++) {
        Layer *lay = &net->layers[l];

        for (int i = 0; i < lay->out_size; i++) {
            double z = lay->b[i];
            for (int j = 0; j < lay->in_size; j++)
                z += lay->w[i * lay->in_size + j] * prev_out[j];
            lay->out[i] = z;
        }

        // Output layer: softmax / Hidden layers: sigmoid
        if (l == net->num_layers - 1)
            softmax(lay->out, lay->out_size);
        else
            for (int i = 0; i < lay->out_size; i++)
                lay->out[i] = sigmoid(lay->out[i]);

        prev_out = lay->out;
    }
}
