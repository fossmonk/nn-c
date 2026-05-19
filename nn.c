#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include "nn.h"

double rand_double_lim(double low, double high) {
    double r = (double)rand() / (double)RAND_MAX;
    r = (r * (high - low)) + low;
    return r;
}

double rand_int_lim(int low, int high) {
    int r = rand() % (high - low + 1) + low;
    return (double)r;
}

mtx_t mat_alloc(size_t rows, size_t cols) {
    assert(rows > 0);
    assert(cols > 0);
    mtx_t m;
    m.rows = rows;
    m.cols = cols;
    m.data = malloc(sizeof(*m.data)*rows*cols);
    return m;
}

void mat_free(mtx_t m) {
    free(m.data);
}

void mat_randomize(mtx_t m, double low, double high) {
    for(int i = 0; i < m.rows; i++) {
        for(int j = 0; j < m.cols; j++) {
            mat_index(m, i, j) = rand_double_lim(low, high);
        }
    }
}

void mat_randomize_int(mtx_t m, int low, int high) {
    for(int i = 0; i < m.rows; i++) {
        for(int j = 0; j < m.cols; j++) {
            mat_index(m, i, j) = rand_int_lim(low, high);
        }
    }
}

void mat_fill(mtx_t m, double val) {
    for(int i = 0; i < m.rows; i++) {
        for(int j = 0; j < m.cols; j++) {
            mat_index(m, i, j) = val;
        }
    }
}

void mat_print(mtx_t m) {
    printf("[\n");
    for(int i = 0; i < m.rows; i++) {
        printf(" ");
        for(int j = 0; j < m.cols; j++) {
            printf("%lf ", mat_index(m, i, j));
        }
        printf("\n");
    }
    printf("]\n");
}

void mat_muls(mtx_t m, double s) {
    for(int i = 0; i < m.rows; i++) {
        for(int j = 0; j < m.cols; j++) {
            mat_index(m, i, j) *= s;
        }
    }
}

double mat_dot(mtx_t m1, mtx_t m2, size_t row, size_t col) {
    assert(m1.cols == m2.rows);
    double dotp = 0;
    for(int i = 0; i < m1.cols; i++) {
        dotp += mat_index(m1, row, i) * mat_index(m2, i, col);
    }
    return dotp;
}

void mat_mulm(mtx_t res, mtx_t m1, mtx_t m2) {
    assert(m1.cols == m2.rows);
    assert(res.rows == m1.rows);
    assert(res.cols == m2.cols);

    for(int i = 0; i < res.rows; i++) {
        for(int j = 0; j < res.cols; j++) {
            mat_index(res, i, j) = mat_dot(m1, m2, i, j);
        }
    }
}

/* Computes res = m1 * (m2^T) */
void mat_mulm_m2t(mtx_t res, mtx_t m1, mtx_t m2) {
    assert(m1.cols == m2.cols); 
    assert(res.rows == m1.rows);
    assert(res.cols == m2.rows);

    for (int i = 0; i < res.rows; i++) {
        for (int j = 0; j < res.cols; j++) {
            double dotp = 0;
            for (int k = 0; k < m1.cols; k++) {
                // we read m2 at (j, k) instead of (k, j) to simulate transpose of m2
                dotp += mat_index(m1, i, k) * mat_index(m2, j, k);
            }
            mat_index(res, i, j) = dotp;
        }
    }
}

/* Computes res = (m1^T) * m2 */
void mat_mulm_m1t(mtx_t res, mtx_t m1, mtx_t m2) {
    assert(m1.rows == m2.rows);
    assert(res.rows == m1.cols);
    assert(res.cols == m2.cols);

    for (int i = 0; i < res.rows; i++) {
        for (int j = 0; j < res.cols; j++) {
            double dotp = 0;
            for (int k = 0; k < m1.rows; k++) {
                // we read m1 at (k, i) instead of (i, k) to simulate transpose of m1
                dotp += mat_index(m1, k, i) * mat_index(m2, k, j);
            }
            mat_index(res, i, j) = dotp;
        }
    }
}

void mat_add(mtx_t dst, mtx_t src) {
    assert(dst.rows == src.rows);
    assert(dst.cols == src.cols);

    for(int i = 0; i < dst.rows; i++) {
        for(int j = 0; j < dst.cols; j++) {
            mat_index(dst, i, j) += mat_index(src, i, j);
        }
    }
}

void mat_sub(mtx_t dst, mtx_t src) {
    assert(dst.rows == src.rows);
    assert(dst.cols == src.cols);

    for (int i = 0; i < dst.rows; i++) {
        for (int j = 0; j < dst.cols; j++) {
            mat_index(dst, i, j) -= mat_index(src, i, j);
        }
    }
}

void mat_mms(mtx_t dst, mtx_t gradient, double scalar) {
    assert(dst.rows == gradient.rows);
    assert(dst.cols == gradient.cols);

    for (size_t i = 0; i < dst.rows; i++) {
        for (size_t j = 0; j < dst.cols; j++) {
            double grad = mat_index(gradient, i, j);
            mat_index(dst, i, j) -= scalar * grad;
        }
    }
}

void mat_hadamard(mtx_t res, mtx_t m1, mtx_t m2) {
    assert(m1.rows == m2.rows && m1.cols == m2.cols);
    assert(res.rows == m1.rows && res.cols == m1.cols);

    for (int i = 0; i < res.rows; i++) {
        for (int j = 0; j < res.cols; j++) {
            double x = mat_index(m1, i, j);
            double y = mat_index(m2, i, j);
            mat_index(res, i, j) = x * y;
        }
    }
}

void mat_softmax(mtx_t m) {
    // Sigma(e^(x-max))/N
    assert(m.rows == 1); // row vector
    
    double max_val = mat_index(m, 0, 0);
    for (size_t j = 1; j < m.cols; j++) {
        if (mat_index(m, 0, j) > max_val) max_val = mat_index(m, 0, j);
    }

    double sum = 0.0;
    for (size_t j = 0; j < m.cols; j++) {
        double val = mat_index(m, 0, j);
        mat_index(m, 0, j) = exp(val - max_val);
        sum += mat_index(m, 0, j);
    }

    for (size_t j = 0; j < m.cols; j++) {
        mat_index(m, 0, j) /= sum;
    }
}

void mat_mac(mtx_t res, mtx_t x, mtx_t w, mtx_t b) {
    mat_mulm(res, x, w);
    mat_add(res, b);
}

void mat_f(mtx_t m, fn_elem f) {
    for(int i = 0; i < m.rows; i++) {
        for(int j = 0; j < m.cols; j++) {
            double elem = mat_index(m, i, j);
            mat_index(m, i, j) = f(elem);
        }
    }
}

void mat_copy(mtx_t dst, mtx_t src) {
    assert(dst.rows == src.rows);
    assert(dst.cols == src.cols);

    for(int i = 0; i < dst.rows; i++) {
        for(int j = 0; j < dst.cols; j++) {
            mat_index(dst, i, j) = mat_index(src, i, j);
        }
    }
}

void mat_copy_vec_from_arr(mtx_t dst, double* arr) {
    assert(dst.rows == 1);
    for(int i = 0; i < dst.cols; i++) mat_index(dst, 0, i) = arr[i];
}

//============================================================================



//============================================================================

nn_data_t nn_make_dataset(double *data, size_t num, size_t stride) {
    nn_data_t d = {
        .data = data,
        .num = num,
        .stride = stride,
    };
    return d;
}

double nn_relu(double x) {
    if(x < 0) return 0;
    return x;
}

double nn_sigmoid(double x) {
    double ans = 1.0/(1 + exp(-x));
    return ans;
}

double nn_dsigmoid(double x) {
    return x*(1.0 - x);
}

nn_t nn_alloc(size_t *arch, int archlen) {
    nn_t nn;

    nn.lc = archlen - 1;

    nn.w = malloc((sizeof(*nn.w)) * nn.lc);
    nn.b = malloc((sizeof(*nn.w)) * nn.lc);
    nn.z = malloc((sizeof(*nn.w)) * archlen);

    nn.delta   = malloc((sizeof(*nn.delta)) * archlen);
    nn.scratch = malloc((sizeof(*nn.scratch)) * archlen);
    nn.dw      = malloc((sizeof(*nn.dw)) * archlen);

    nn.z[0] = mat_alloc(1, arch[0]);

    for(int i = 1; i < archlen; i++) {
        nn.w[i-1]       = mat_alloc(arch[i-1], arch[i]);
        nn.dw[i-1]      = mat_alloc(arch[i-1], arch[i]);
        nn.b[i-1]       = mat_alloc(1, arch[i]);
        nn.delta[i-1]   = mat_alloc(1, arch[i]);
        nn.scratch[i-1] = mat_alloc(1, arch[i]);
        nn.z[i]         = mat_alloc(1, arch[i]);
    }

    nn.actf = nn_sigmoid;

    return nn;
}

void nn_free(nn_t nn) {
    mat_free(nn.z[0]);
    for(int i = 0; i < nn.lc; i++) {
        mat_free(nn.w[i]);
        mat_free(nn.dw[i]);
        mat_free(nn.b[i]);
        mat_free(nn.z[i+1]);
        mat_free(nn.delta[i]);
        mat_free(nn.scratch[i]);
    }
    free(nn.w);
    free(nn.b);
    free(nn.z);
    free(nn.delta);
    free(nn.scratch);
    free(nn.dw);
}

void nn_randomize(nn_t nn, double low, double high) {
    for(int i = 0; i < nn.lc; i++) {
        mat_randomize(nn.w[i], low, high);
        mat_randomize(nn.b[i], low, high);
    }
}

void nn_print(nn_t nn) {
    for(int i = 0; i < nn.lc; i++) {
        printf("w_%d = \n", i);
        mat_print(nn.w[i]);
        printf("b_%d = \n", i);
        mat_print(nn.b[i]);
    }
}

void nn_get_ydims(nn_t nn, size_t *rows, size_t *cols) {
    *rows = nn.z[nn.lc].rows;
    *cols = nn.z[nn.lc].cols;
}

void nn_ff(nn_t nn) {
    // feed forward for hidden layer activation functions
    for(int i = 0; i < nn.lc; i++) {
        mat_mac(nn.z[i+1], nn.z[i], nn.w[i], nn.b[i]);
        mat_f(nn.z[i+1], nn.actf);
    }
}

void nn_ff_softmax(nn_t nn) {
    // feed forward for hidden layer actf + softmax on output.
    // hidden layers
    for (int i = 0; i < nn.lc - 1; i++) {
        mat_mac(nn.z[i+1], nn.z[i], nn.w[i], nn.b[i]);
        mat_f(nn.z[i+1], nn.actf);
    }
    // Compute last layer 
    int last = nn.lc - 1;
    mat_mac(nn.z[last+1], nn.z[last], nn.w[last], nn.b[last]);
    
    // Apply vector softmax
    mat_softmax(nn.z[nn.lc]);
}

void nn_backprop(nn_t nn, double err, double rate) {
    size_t layers = nn.lc;
    
    // Assumed loss function C = 0.5 * (Z_L - Z_actual)^2
    // Y_L = Z_(L-1)*W_L + B_L
    // deltaC_L = (Z_L - Z_actual)*dZ_L/dY_L
    //          = err * dsigmoid(Z_L)
    // compute gradient on output after copying it from z
    mat_copy(nn.delta[layers-1], nn.z[layers]);
    mat_f(nn.delta[layers-1], nn_dsigmoid);
    mat_muls(nn.delta[layers-1], -err);

    // Now backprop delta through hidden layers (layers-2 to 0)
    // deltaC_(L-1) = deltaC_L * W_L^T x Z_(L-1)(1 - Z(L-1)) 
    for(int i = layers-2; i >= 0; i--) {
        // deltaC_(L-1) = deltaC_L * W_L^T
        mat_mulm_m2t(nn.delta[i], nn.delta[i+1], nn.w[i+1]);
        // copy Z_(L-1) to scratch
        mat_copy(nn.scratch[i], nn.z[i+1]);
        // apply dsigmoid
        mat_f(nn.scratch[i], nn_dsigmoid);
        // Use hadamard product to distribute error correctly
        mat_hadamard(nn.delta[i], nn.delta[i], nn.scratch[i]);
    }

    // Update weights and biases (SGD)
    for(int i = 0; i < layers; i++) {
        // dw = Z_L^T * deltaC_L
        mat_mulm_m1t(nn.dw[i], nn.z[i], nn.delta[i]);
        // w = w - rate * dw
        mat_mms(nn.w[i], nn.dw[i], rate);
        // for biases, db = deltaC_L
        // b = b - rate * delta
        mat_mms(nn.b[i], nn.delta[i], rate);
    }
}

void nn_backprop_cross_entropy(nn_t nn, int target_token_idx, double rate) {
    size_t layers = nn.lc;

    // since activation is softmax, delta simplifies to difference
    mat_copy(nn.delta[layers-1], nn.z[layers]);
    
    // Subtract 1.0 from correct token because of one hot embedding
    // delta = P(x) - y because of cross entropy loss function
    mat_index(nn.delta[layers-1], 0, target_token_idx) -= 1.0;

    // normal backprop
    for (int i = layers-2; i >= 0; i--) {
        mat_mulm_m2t(nn.delta[i], nn.delta[i+1], nn.w[i+1]);
        mat_copy(nn.scratch[i], nn.z[i+1]);
        mat_f(nn.scratch[i], nn_dsigmoid);
        mat_hadamard(nn.delta[i], nn.delta[i], nn.scratch[i]);
    }

    // normal gradient descent
    for (int i = 0; i < layers; i++) {
        mat_mulm_m1t(nn.dw[i], nn.z[i], nn.delta[i]);
        mat_mms(nn.w[i], nn.dw[i], rate);
        mat_mms(nn.b[i], nn.delta[i], rate);
    }
}

void nn_train(nn_t nn, nn_data_t d, double rate, size_t epoch) {
    // Assume that the data set dimensions match the architecture
    double cf = 10;
    for(size_t e = 0; e < epoch; e++) {
        for(int itr = 0; itr < d.num; itr++) {
            // copy itr-th input
            double *rowvec = (d.data + itr * d.stride);
            mat_copy_vec_from_arr(nn.z[0], rowvec);
            nn_ff(nn);
            // calc error
            double act_o = rowvec[d.stride - 1];
            double cal_o = nn.z[nn.lc].data[0];
            double err = act_o - cal_o;
            // backpropagate error
            nn_backprop(nn, err, rate);
            cf = 0.5 * err * err;
        }
        printf("Epoch: %zu, Loss Function: %lf\n", e, cf);
    }
}

void nn_train_tokens(nn_t nn, nn_data_t d, double rate, size_t epoch) {
    for (size_t e = 0; e < epoch; e++) {
        double total_loss = 0.0;
        
        for (int itr = 0; itr < d.num; itr++) {
            double *rowvec = (d.data + itr * d.stride);
            
            // Lot one hot embedded vectors
            mat_copy_vec_from_arr(nn.z[0], rowvec);
            
            nn_ff_softmax(nn);
            
            // target token index stored at end
            int target_token_idx = (int)rowvec[d.stride - 1];
            
            // cross-entropy Loss: -ln(P(target))
            double p_target = mat_index(nn.z[nn.lc], 0, target_token_idx);
            if (p_target < 1e-15) p_target = 1e-15; // Prevent log(0) crash
            total_loss += -log(p_target);
            
            // backprop for cross-entopy at output
            nn_backprop_cross_entropy(nn, target_token_idx, rate);
        }
        printf("Epoch: %zu, Average Loss Function: %lf\n", e, total_loss / d.num);
    }
}

mtx_t nn_infer(nn_t nn, double *inp) {
    mat_copy_vec_from_arr(nn.z[0], inp);
    nn_ff(nn);
    size_t rows, cols;
    nn_get_ydims(nn, &rows, &cols);
    mtx_t op = mat_alloc(rows, cols);
    mat_copy(op, nn.z[nn.lc]);
    return op;
}