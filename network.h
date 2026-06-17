#ifndef NETWORK_H
#define NETWORK_H

#include <stddef.h>

// -----------------------------------------------
// Hyperparameters
// -----------------------------------------------
#define LR          0.01
#define EPOCHS      20
#define BATCH_SIZE  1
#define NUM_CLASSES 10

// -----------------------------------------------
// Layer struct (dynamic allocation)
// -----------------------------------------------
typedef struct {
    int     in_size;
    int     out_size;
    double *w;       // [out_size * in_size]
    double *b;       // [out_size]
    double *out;     // [out_size]  - forward output
    double *delta;   // [out_size]  - backward delta
} Layer;

// -----------------------------------------------
// Network struct
// -----------------------------------------------
typedef struct {
    int    num_layers;
    Layer *layers;
} Network;

// -----------------------------------------------
// Dataset struct
// -----------------------------------------------
typedef struct {
    int     num_samples;
    int     input_size;
    double *X;    // [num_samples * input_size]
    int    *Y;    // [num_samples]
} Dataset;

// --- network.c ---
Network *network_create(int *sizes, int num_layers);
void     network_free(Network *net);
double   rand_weight();

// --- forward.c ---
void     forward(Network *net, double *input);
void     softmax(double *x, int n);

// --- backward.c ---
void     backward(Network *net, double *input, int target);

// --- data.c ---
Dataset *data_load(const char *path, int num_samples, int input_size);
void     data_free(Dataset *data);

// --- train.c ---
void     train(Network *net, Dataset *train_data, Dataset *test_data);
double   evaluate(Network *net, Dataset *data);

#endif
