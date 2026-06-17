#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "network.h"

// -----------------------------------------------
// Load MNIST CSV file
// Format: label, pixel0, pixel1, ..., pixel783
// -----------------------------------------------
Dataset *data_load(const char *path, int num_samples, int input_size) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "Error: cannot open %s\n", path);
        return NULL;
    }

    Dataset *data    = malloc(sizeof(Dataset));
    data->num_samples = num_samples;
    data->input_size  = input_size;
    data->X           = malloc(sizeof(double) * num_samples * input_size);
    data->Y           = malloc(sizeof(int)    * num_samples);

    char line[1024 * 16];
    int  n = 0;

    while (fgets(line, sizeof(line), fp) && n < num_samples) {
        char *token = strtok(line, ",");

        // First token: label
        data->Y[n] = atoi(token);
        token = strtok(NULL, ",");

        // Remaining tokens: pixels
        for (int i = 0; i < input_size && token != NULL; i++) {
            data->X[n * input_size + i] = atof(token);
            token = strtok(NULL, ",");
        }

        n++;
        if (n % 10000 == 0)
            printf("  Loaded %d / %d samples\n", n, num_samples);
    }

    fclose(fp);
    printf("  Done: %d samples loaded from %s\n", n, path);
    return data;
}

// -----------------------------------------------
// Free dataset memory
// -----------------------------------------------
void data_free(Dataset *data) {
    free(data->X);
    free(data->Y);
    free(data);
}
