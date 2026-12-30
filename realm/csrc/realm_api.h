#pragma once
#include <cstdint>
enum RealmLayout { REALM_ROW_F64, REALM_COL_F64, REALM_ROW_F32, REALM_INPLACE_F32 };
extern "C" {
void *realm_fit_run(int mode, int n, int g, const void *x, int layout, const int32_t *rows,
                    const int32_t *cols, int ndim, const double *coords, int count,
                    const char **keys, const double *values, char *error, int capacity);
void realm_fit_free(void *handle);
const double *realm_fit_array(void *handle, int index, int *rows, int *cols);
const double *realm_fit_graph(void *handle, int index, const int64_t **ip, const int64_t **ix);
}
