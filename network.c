#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "network.h"

// -----------------------------------------------
// Random weight initialization (Xavier)
// -----------------------------------------------
double rand_weight(int in_size) {
    double limit = sqrt(2.0 / in_size);
    return ((double)rand() / RAND_MAX) * 2.0 * limit - limit;
}

// -----------------------------------------------
// Create network with dynamic allocation
// sizes[] = {784, 128, 64, 10}, num_layers = 4
// -----------------------------------------------
Network *network_create(int *sizes, int num_layers) {
    Network *net = malloc(sizeof(Network));
    net->num_layers = num_layers - 1;
    net->layers     = malloc(sizeof(Layer) * net->num_layers);

    for (int l = 0; l < net->num_layers; l++) {
        Layer *lay    = &net->layers[l];
        lay->in_size  = sizes[l];
        lay->out_size = sizes[l + 1];

        lay->w     = malloc(sizeof(double) * lay->out_size * lay->in_size);
        lay->b     = calloc(lay->out_size, sizeof(double));
        lay->out   = malloc(sizeof(double) * lay->out_size);
        lay->delta = malloc(sizeof(double) * lay->out_size);

        // Xavier initialization
        for (int i = 0; i < lay->out_size * lay->in_size; i++)
            lay->w[i] = rand_weight(lay->in_size);
    }

    return net;
}

// -----------------------------------------------
// Free network memory
// -----------------------------------------------
void network_free(Network *net) {
    for (int l = 0; l < net->num_layers; l++) {
        Layer *lay = &net->layers[l];
        free(lay->w);
        free(lay->b);
        free(lay->out);
        free(lay->delta);
    }
    free(net->layers);
    free(net);
}
