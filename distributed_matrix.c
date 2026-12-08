#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Function to multiply a block of rows of A with matrix B
void multiply_matrices(int *A, int *B, int *C, int rows, int N)
{
    memset(C, 0, rows * N * sizeof(int));

    for (int i = 0; i < rows; i++) {
        for (int k = 0; k < N; k++) {
            for (int j = 0; j < N; j++) {
                C[i * N + j] += A[i * N + k] * B[k * N + j];
            }
        }
    }
}

// Function to allocate memory for a matrix
int *allocate_matrix(int rows, int cols)
{
    int *matrix = malloc((size_t)rows * cols * sizeof(int));

    if (matrix == NULL) {
        fprintf(stderr, "Memory allocation failed.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    return matrix;
}

int main(int argc, char *argv[])
{
    int rank, size;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int N = (argc > 1) ? atoi(argv[1]) : 20;

    if (size != 2 || N < 1 || N > 46340) {
        if (rank == 0) {
            printf("Error: Run with exactly 2 processes and a matrix size from 1 to 46340.\n");
            printf("Usage: mpirun -np 2 ./distributed_matrix [matrix_size]\n");
        }

        MPI_Finalize();
        return 1;
    }

    // Divide rows between the two processes
    int mid = N / 2;
    int rest = N - mid;

    int *A = NULL, *B = NULL;
    int *C_single = NULL, *C_dist = NULL;

    double single_time = 0.0, dist_time = 0.0;

    // Process 0 initializes matrices and performs sequential multiplication
    if (rank == 0) {
        A = allocate_matrix(N, N);
        B = allocate_matrix(N, N);
        C_single = allocate_matrix(N, N);
        C_dist = allocate_matrix(N, N);

        srand(42);

        for (int i = 0; i < N * N; i++) {
            A[i] = rand() % 9 + 1;
            B[i] = rand() % 9 + 1;
        }

        double start = MPI_Wtime();

        multiply_matrices(A, B, C_single, N, N);

        single_time = MPI_Wtime() - start;
    }

    // Distributed matrix multiplication
    if (rank == 0) {
        double start = MPI_Wtime();

        // Send remaining rows of A and the complete matrix B to Process 1
        MPI_Send(A + mid * N, rest * N, MPI_INT, 1, 1, MPI_COMM_WORLD);
        MPI_Send(B, N * N, MPI_INT, 1, 2, MPI_COMM_WORLD);

        // Process 0 calculates its assigned rows
        multiply_matrices(A, B, C_dist, mid, N);

        // Receive the partial result from Process 1
        MPI_Recv(C_dist + mid * N, rest * N, MPI_INT,
                 1, 3, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        dist_time = MPI_Wtime() - start;

        // Verify distributed result against sequential result
        int match = memcmp(C_single, C_dist,
                           (size_t)N * N * sizeof(int)) == 0;

        printf("\n=== Matrix Multiplication Comparison (%d x %d) ===\n", N, N);
        printf("Rows handled by Process 0: %d\n", mid);
        printf("Rows handled by Process 1: %d\n", rest);
        printf("Single-system time      : %.4f ms\n", single_time * 1000);
        printf("Distributed + merge time: %.4f ms\n", dist_time * 1000);
        printf("Results match exactly   : %s\n", match ? "True" : "False");

        printf("\nSample output (top-left 3x3):\n");

        int show = (N < 3) ? N : 3;

        for (int i = 0; i < show; i++) {
            printf("[");
            for (int j = 0; j < show; j++) {
                printf("%s%d", j ? ", " : "", C_dist[i * N + j]);
            }
            printf("]\n");
        }
    }
    else {
        int *A_part = allocate_matrix(rest, N);
        int *B_part = allocate_matrix(N, N);
        int *C_part = allocate_matrix(rest, N);

        // Receive assigned rows of A and complete matrix B
        MPI_Recv(A_part, rest * N, MPI_INT, 0, 1,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        MPI_Recv(B_part, N * N, MPI_INT, 0, 2,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        // Calculate partial result
        multiply_matrices(A_part, B_part, C_part, rest, N);

        // Send partial result back to Process 0
        MPI_Send(C_part, rest * N, MPI_INT, 0, 3, MPI_COMM_WORLD);

        free(A_part);
        free(B_part);
        free(C_part);
    }

    free(A);
    free(B);
    free(C_single);
    free(C_dist);

    MPI_Finalize();

    return 0;
}
