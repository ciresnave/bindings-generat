#include "math_utils.h"

int add_integers(int a, int b) {
    return a + b;
}

float multiply_floats(float a, float b) {
    return a * b;
}

int factorial(int n) {
    if (n <= 1) return 1;
    return n * factorial(n - 1);
}
