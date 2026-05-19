#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "nn.h"

int main() {
    srand(time(NULL));

    size_t arch[] = {10, 1};
    nn_t NN = nn_alloc(arch, 2);
    nn_randomize(NN, -1, 1);

    nn_free(NN);
    return 0;
}