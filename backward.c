#include <math.h>
#include "network.h"

// -----------------------------------------------
// Sigmoid derivative (from output value)
// -----------------------------------------------
static double sigmoid_deriv(double s) {
    return s * (1.0 - s);
}

// -----------------------------------------------
// Backward pass
// Loss: cross-entropy
// Output gradient: softmax + cross-entropy combined → (out - one_hot)
// -----------------------------------------------
void backward(Network *net, double *input, int target) {
    int last = net->num_layers - 1;

    // Output layer delta: (out - one_hot)
    Layer *out_lay = &net->layers[last];
    for (int i = 0; i < out_lay->out_size; i++)
        out_lay->delta[i] = out_lay->out[i] - (i == target ? 1.0 : 0.0);

    // Hidden layers delta (reverse)
    for (int l = last - 1; l >= 0; l--) {
        Layer *cur  = &net->layers[l];
        Layer *next = &net->layers[l + 1];

        for (int i = 0; i < cur->out_size; i++) {
            double sum = 0.0;
            for (int k = 0; k < next->out_size; k++)
                sum += next->delta[k] * next->w[k * next->in_size + i];
            cur->delta[i] = sum * sigmoid_deriv(cur->out[i]);
        }
    }

    // Update weights & biases
    for (int l = 0; l < net->num_layers; l++) {
        Layer  *lay      = &net->layers[l];
        double *prev_out = (l == 0) ? input : net->layers[l - 1].out;

        for (int i = 0; i < lay->out_size; i++) {
            lay->b[i] -= LR * lay->delta[i];
            for (int j = 0; j < lay->in_size; j++)
                lay->w[i * lay->in_size + j] -= LR * lay->delta[i] * prev_out[j];
        }
    }
}
