#ifndef _NN_H_
#define _NN_H_

#include <stddef.h>

#define mat_index(m, row, col) m.data[(row)*m.cols + col]

typedef double (*fn_elem)(double);

typedef struct {
    size_t rows;
    size_t cols;
    double *data;
} mtx_t;

typedef struct {
    size_t lc; /* layer count */
    mtx_t *w; /* weight matrices */
    mtx_t *b; /* bias matrices */
    mtx_t *z; /* inputs, initial and intermediate */
    fn_elem actf; /* activation function */

    /* Backprop related */
    mtx_t *dw;
    mtx_t *delta;
    mtx_t *scratch;
} nn_t;

typedef struct {
    size_t num;
    size_t stride;
    double *data;
} nn_data_t;

// Matrix functions
// ================
mtx_t mat_alloc(size_t rows, size_t cols);
void mat_randomize(mtx_t m, double low, double high);
void mat_print(mtx_t m);
void mat_fill(mtx_t m, double val);
void mat_muls(mtx_t m, double s);
double mat_dot(mtx_t m1, mtx_t m2, size_t row, size_t col);
void mat_mulm(mtx_t m1, mtx_t m2, mtx_t res);
void mat_randomize_int(mtx_t m, int low, int high);
void mat_f(mtx_t m, fn_elem f);
void mat_add(mtx_t dst, mtx_t src);
void mat_mac(mtx_t res, mtx_t x, mtx_t w, mtx_t b);
void mat_copy(mtx_t dst, mtx_t src);
void mat_copy_vec_from_arr(mtx_t dst, double* arr);
void mat_free(mtx_t m);

// NN functions
//==============
nn_data_t nn_make_dataset(double *data, size_t num, size_t stride);
double nn_relu(double x);
double nn_sigmoid(double x);

nn_t nn_alloc(size_t *arch, int archlen);
void nn_randomize(nn_t nn, double low, double high);
void nn_print(nn_t nn);
void nn_get_ydims(nn_t nn, size_t *rows, size_t *cols);
void nn_ff(nn_t nn);
void nn_ff_softmax(nn_t nn);
void nn_train(nn_t nn, nn_data_t d, double rate, size_t epoch);
void nn_train_tokens(nn_t nn, nn_data_t d, double rate, size_t epoch);
void nn_backprop(nn_t nn, double err, double rate);
void nn_free(nn_t nn);
mtx_t nn_infer(nn_t nn, double *inp);

#endif /* _NN_H_ */