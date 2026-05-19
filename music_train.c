#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "nn.h"
#include "training/music-token/training_data.h"

int sample_next_token(mtx_t output_probs) {
    // Generate a random double between 0.0 and 1.0
    double r = (double)rand() / (double)RAND_MAX;
    double cumulative_probability = 0.0;

    for (int i = 0; i < output_probs.cols; i++) {
        cumulative_probability += mat_index(output_probs, 0, i);
        if (r <= cumulative_probability) {
            return i; // Return the chosen note index (0 to 36)
        }
    }
    return output_probs.cols - 1; // Fallback to EOS if rounding errors occur
}

void generate_music(nn_t nn, int *seed_prompt_100_notes, int max_new_notes) {
    // 1. Maintain a local history buffer of the last 100 note indices
    int current_context[100];
    for(int i = 0; i < 100; i++) {
        current_context[i] = seed_prompt_100_notes[i];
    }

    // Allocate an input vector array for the network (100 notes * 37 states)
    double *input_one_hot = calloc(3700, sizeof(double));
    
    printf("Generated Note Indices: ");

    for (int step = 0; step < max_new_notes; step++) {
        // 2. Prepare the input: Flatten and One-Hot encode the current_context
        // Clear old tracking values from previous loop step
        for (int i = 0; i < 3700; i++) input_one_hot[i] = 0.0;
        
        for (int i = 0; i < 100; i++) {
            int note_idx = current_context[i];
            // Vocabulary size is 37
            int flat_index = (i * 37) + note_idx; 
            input_one_hot[flat_index] = 1.0;
        }

        // 3. Forward pass using your custom classification setup
        mat_copy_vec_from_arr(nn.z[0], input_one_hot);
        nn_ff_softmax(nn);

        // 4. Sample the next token from the resulting probabilities
        int next_note = sample_next_token(nn.z[nn.lc]);

        // 5. Check for the Stopping Condition (EOS Token is Index 36)
        if (next_note == 36) {
            printf(" [EOS] (Stopping naturally)\n");
            break;
        }

        // Output the generated note integer
        printf("%d ", next_note);

        // 6. Slide the Context Window Left
        // Shift elements 1-99 down to indices 0-98
        for (int i = 0; i < 99; i++) {
            current_context[i] = current_context[i + 1];
        }
        // Append the brand new note to position 99
        current_context[99] = next_note;
    }
    
    printf("\nGeneration complete.\n");
    free(input_one_hot);
}

int main() {
    srand(time(NULL));

    size_t arch[] = {3700, 128, 37};
    nn_t NN = nn_alloc(arch, 3);
    nn_randomize(NN, -0.1, 0.1);

    nn_data_t music_data = nn_make_dataset(
        musical_training_data,
        100,
        3701
    );

    nn_train_tokens(NN, music_data, 1e-2, 2000);

    int my_seed_prompt[100];
    for(int i = 0; i < 100; i++) {
        my_seed_prompt[i] = i % 12; // A clean ascending pattern to prime the pump
    }

    // Generate up to 200 notes or stop early if EOS is found
    generate_music(NN, my_seed_prompt, 200);

    nn_free(NN);
    return 0;
}