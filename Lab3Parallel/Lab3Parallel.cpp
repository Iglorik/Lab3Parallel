#include <iostream>
#include <random>
#include <vector>
#include <stdexcept>
#include <omp.h>
#include <functional>

#define N1 5
#define N2 10
#define N3 50
#define N4 100
#define N5 200
#define N6 500

using Matrix = std::vector<std::vector<double>>;
using MultiplyFunc = std::function<Matrix(const Matrix&, const Matrix&)>;

Matrix ParallelMultiplyMatrix_Alg1(const Matrix& left, const Matrix& right) {
    if (left.size() != right.size()) {
        throw std::invalid_argument("Error: dimensions of matrix must be equal!");
    }

    int len = static_cast<int>(left.size());
    Matrix res(len, std::vector<double>(len, 0.0));

    for (int i = 0; i < len; ++i) {
        for (int j = 0; j < len; ++j) {
            double sum = 0.0;
#pragma omp parallel for num_threads(12) reduction(+:sum) schedule(dynamic)
            for (int k = 0; k < len; ++k) {
                sum += left[i][k] * right[k][j];
            }
            res[i][j] = sum;
        }
    }
    return res;
}


Matrix ParallelMultiplyMatrix_Alg2(const Matrix& left, const Matrix& right) {
    if (left.size() != right.size()) {
        throw std::invalid_argument("Error: dimensions of matrix must be equal!");
    }

    int len = static_cast<int>(left.size());
    Matrix res(len, std::vector<double>(len, 0.0));

    for (int i = 0; i < len; ++i) {
#pragma omp parallel for num_threads(12) schedule(dynamic)
        for (int j = 0; j < len; ++j) {
            double sum = 0.0;
            for (int k = 0; k < len; ++k) {
                sum += left[i][k] * right[k][j];
            }
            res[i][j] = sum;
        }

    }

    return res;
}


Matrix ParallelMultiplyMatrix_Alg3(const Matrix& left, const Matrix& right) {
    if (left.size() != right.size()) {
        throw std::invalid_argument("Error: dimensions of matrix must be equal!");
    }

    int len = static_cast<int>(left.size());
    Matrix res(len, std::vector<double>(len, 0.0));

#pragma omp parallel for if(len > 40) num_threads(12) schedule(dynamic)
    for (int i = 0; i < len; ++i) {
        for (int k = 0; k < len; ++k) {
            for (int j = 0; j < len; ++j) {
                res[i][j] += left[i][k] * right[k][j];
            }
        }
    }

    return res;
}

Matrix SequentialMultiplyMatrixFastest(const Matrix& left, const Matrix& right) {
    if (left.size() != right.size()) {
        throw std::invalid_argument("Error: dimensions of matrix must be equal!");
    }

    int len = static_cast<int>(left.size());
    Matrix res(len, std::vector<double>(len, 0.0));

    for (int i = 0; i < len; ++i) {
        for (int k = 0; k < len; ++k) {
            for (int j = 0; j < len; ++j) {
                res[i][j] += left[i][k] * right[k][j];
            }
        }
    }

    return res;
}


double SquaredEuclideanNorm(const Matrix& matrix) {
    double res = 0;
    int len = static_cast<int>(matrix.size());

    for (int i = 0; i < len; ++i) {
        for (int j = 0; j < len; ++j) {
            res += matrix[i][j] * matrix[i][j];
        }
    }
    return res;
}


Matrix GenerateRandomMatrix(int n, double min_val = -0.5, double max_val = 0.5) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> dist(min_val, max_val);

    Matrix matrix(n, std::vector<double>(n));

    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            matrix[i][j] = dist(gen);
        }
    }

    return matrix;
}

void PrintMatrix(const Matrix& matrix) {
    int len = static_cast<int>(matrix.size());

    for (int i = 0; i < len; ++i) {
        for (int j = 0; j < len; ++j) {
            std::cout << matrix[i][j] << " ";
        }
        std::cout << "\n";
    }
    std::cout << "\n";
}

void RunBenchmark(int q, MultiplyFunc multiply_func, const Matrix& A, const Matrix& B) {
    double start_time = omp_get_wtime();

    Matrix C;
    int N = static_cast<int>(A.size());

    for (int i = 0; i < q; ++i) {
        C = multiply_func(A, B);
    }

    double squared_euclidean_norm = SquaredEuclideanNorm(C);

    double end_time = omp_get_wtime();
    double duration = end_time - start_time;

    std::cout << "Execution time = " << duration << " sec for q = " << q << ", N = " << N << "\n";
    std::cout << "Squared euclidean norm of matrix C = AB: " << squared_euclidean_norm << "\n";
}

int main() {
    int q;
    std::cin >> q;

    Matrix A = GenerateRandomMatrix(50);
    Matrix B = GenerateRandomMatrix(50);

    //std::cout << "Alghorithm 1:" << "\n";
    //RunBenchmark(q, MultiplyMatrix_Alg1, A, B);
    //std::cout << "Alghorithm 2:" << "\n";
    //RunBenchmark(q, MultiplyMatrix_Alg2, A, B);
    std::cout << "Alghorithm 3:" << "\n";
    RunBenchmark(q, ParallelMultiplyMatrix_Alg3, A, B);

    std::cout << "Sequential fastest alghorithm:" << "\n";
    RunBenchmark(q, SequentialMultiplyMatrixFastest, A, B);

    //PrintMatrix(A);
    //PrintMatrix(B);
    //PrintMatrix(C);

    return 0;
}

// Запуск программы: CTRL+F5 или меню "Отладка" > "Запуск без отладки"
// Отладка программы: F5 или меню "Отладка" > "Запустить отладку"

// Советы по началу работы 
//   1. В окне обозревателя решений можно добавлять файлы и управлять ими.
//   2. В окне Team Explorer можно подключиться к системе управления версиями.
//   3. В окне "Выходные данные" можно просматривать выходные данные сборки и другие сообщения.
//   4. В окне "Список ошибок" можно просматривать ошибки.
//   5. Последовательно выберите пункты меню "Проект" > "Добавить новый элемент", чтобы создать файлы кода, или "Проект" > "Добавить существующий элемент", чтобы добавить в проект существующие файлы кода.
//   6. Чтобы снова открыть этот проект позже, выберите пункты меню "Файл" > "Открыть" > "Проект" и выберите SLN-файл.