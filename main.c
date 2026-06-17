#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "network.h"

#define TRAIN_SAMPLES 60000
#define TEST_SAMPLES  10000
#define INPUT_SIZE    784   // 28x28

int main(int argc, char *argv[]) {
    srand(time(NULL));

    // Default CSV paths
    const char *train_path = "mnist_data/train.csv";
    const char *test_path  = "mnist_data/test.csv";

    if (argc == 3) {
        train_path = argv[1];
        test_path  = argv[2];
    }

    // Load dataset
    printf("[1] Loading dataset...\n");
    Dataset *train_data = data_load(train_path, TRAIN_SAMPLES, INPUT_SIZE);
    Dataset *test_data  = data_load(test_path,  TEST_SAMPLES,  INPUT_SIZE);
    if (!train_data || !test_data) return 1;

    // Build network: 784 -> 128 -> 64 -> 10
    printf("\n[2] Building network: 784 -> 128 -> 64 -> 10\n");
    int sizes[] = {INPUT_SIZE, 128, 64, NUM_CLASSES};
    Network *net = network_create(sizes, 4);

    // Train
    printf("\n[3] Training...\n");
    train(net, train_data, test_data);

    // Cleanup
    network_free(net);
    data_free(train_data);
    data_free(test_data);

    return 0;
}
