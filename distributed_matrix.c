#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Multiply a block of rows of A (rows_a x n) with the full matrix B (n x n).
 * Matrices are stored row-major in contiguous 1D arrays. */
static void multiply_matrices(const int *A_part, const int *B, int *result,
                            int rows_a, int n)
{
    memset(result, 0, (size_t)rows_a * n * sizeof(int));

    for (int i = 0; i < rows_a; i++) {
        for (int k = 0; k < n; k++) {
            int a_ik = A_part[(size_t)i * n + k];
            for (int j = 0; j < n; j++) {
                result[(size_t)i * n + j] += a_ik * B[(size_t)k * n + j];
            }
        }
    }
}

static int *alloc_matrix(int rows, int cols)
{
    size_t count = (size_t)rows * cols;
    int *m = malloc((count ? count : 1) * sizeof(int));
    if (m == NULL) {
        fprintf(stderr, "Error: memory allocation failed.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return m;
}

int main(int argc, char **argv)
{
    int rank, size, host_len;
    char host[MPI_MAX_PROCESSOR_NAME];

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Get_processor_name(host, &host_len);

    /* Default to 20x20 */
    int N = (argc > 1) ? atoi(argv[1]) : 20;

    /* Upper limit keeps N * N within the int count used by MPI */
    if (size != 2 || N < 1 || N > 46340) {
        if (rank == 0) {
            printf("Error: run with exactly 2 processes and a size from 1 to 46340.\n");
            printf("Usage: mpirun -np 2 ./distributed_matrix [matrix_size]\n");
        }
        MPI_Finalize();
        return 1;
    }

    int mid = N / 2;        /* rows handled by process 0 */
    int rest = N - mid;     /* rows handled by process 1 */

    int *A = NULL, *B = NULL, *C_single = NULL, *C_dist = NULL;
    double single_time = 0.0;

    /* 1. Single-system run */
    if (rank == 0) {
        A = alloc_matrix(N, N);
        B = alloc_matrix(N, N);
        C_single = alloc_matrix(N, N);
        C_dist = alloc_matrix(N, N);

        srand(42);
        for (size_t i = 0; i < (size_t)N * N; i++) A[i] = rand() % 9 + 1;
        for (size_t i = 0; i < (size_t)N * N; i++) B[i] = rand() % 9 + 1;

        double start_single = MPI_Wtime();
        multiply_matrices(A, B, C_single, N, N);
        single_time = MPI_Wtime() - start_single;
    }

    MPI_Barrier(MPI_COMM_WORLD);

    /* 2. Distributed run across 2 processes */
    if (rank == 0) {
        double start_dist = MPI_Wtime();

        MPI_Send(A + (size_t)mid * N, rest * N, MPI_INT, 1, 1, MPI_COMM_WORLD);
        MPI_Send(B, N * N, MPI_INT, 1, 1, MPI_COMM_WORLD);

        /* Process 0 writes its rows directly into the top of C_dist */
        multiply_matrices(A, B, C_dist, mid, N);

        /* Rows from process 1 land in the bottom, which merges the result */
        MPI_Recv(C_dist + (size_t)mid * N, rest * N, MPI_INT, 1, 2,
                MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        double dist_time = MPI_Wtime() - start_dist;

        /* 3. Verify correctness and display time comparison */
        int match = memcmp(C_single, C_dist, (size_t)N * N * sizeof(int)) == 0;

        printf("=== Matrix Multiplication Comparison (%d x %d) ===\n", N, N);
        printf("Work split              : %d rows on Process 0 (%s) + %d rows on Process 1\n",
            mid, host, rest);
        printf("Single-system time      : %.4f ms\n", single_time * 1000);
        printf("Distributed + merge time: %.4f ms\n", dist_time * 1000);
        printf("Results match exactly   : %s\n", match ? "True" : "False");

        printf("\nSample output (top-left 3x3 of merged result):\n");
        int show = N < 3 ? N : 3;
        for (int i = 0; i < show; i++) {
            printf("  [");
            for (int j = 0; j < show; j++) {
                printf("%s%d", j ? ", " : "", C_dist[(size_t)i * N + j]);
            }
            printf("]\n");
        }
    } else {
        int *A_part = alloc_matrix(rest, N);
        int *C_part = alloc_matrix(rest, N);
        B = alloc_matrix(N, N);

        MPI_Recv(A_part, rest * N, MPI_INT, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(B, N * N, MPI_INT, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        multiply_matrices(A_part, B, C_part, rest, N);
        MPI_Send(C_part, rest * N, MPI_INT, 0, 2, MPI_COMM_WORLD);

        free(A_part);
        free(C_part);
    }

    free(A);
    free(B);
    free(C_single);
    free(C_dist);

    MPI_Finalize();
    return 0;
}
