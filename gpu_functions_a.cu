#include <cuda_runtime.h>
#include <cuda_fp16.h>

#pragma once

// Функция для проверки ошибок CUDA
#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error in %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
}

// Функция бинаризации пикселя для каждого ядра
// Получает на вход 3 канала, выдает на выходе 1 канал
// Сравнивает среднее значение по каналам с пороговым значением (threshold)
// Заменяет на 1 значение больше или равное пороговому (threshold)
// Заменяет на 0 в противном случае
__global__ void binarize_kernel(const unsigned char *input,
                                uint8_t *binary, unsigned char *interim,
                                int width, int height, int threshold) {
    // Определяем индексы
    int x = blockIdx.x * blockDim.x + threadIdx.x;      // Индекс столбца
    int y = blockIdx.y * blockDim.y + threadIdx.y;      // Индекс строки

    // Проверка выхода за границы изображения
    if (x < width && y < height) {
        int idx = y * width + x;
        uint8_t r = input[idx * 3 + 0];             // Red (красный)
        uint8_t g = input[idx * 3 + 1];             // Green (зеленый)
        uint8_t b = input[idx * 3 + 2];             // Blue (синий)
        int intensity = (r + g + b) / 3;            // Интенсивность (среднее по каналам)

        // Сравнение интенсивности с порогом, перевод в бинарный формат (0 и 1)
        // 1 для true, 0 для false
        binary[idx] = (intensity >= threshold);
        uint8_t colorValue = binary[idx] * 255;
        interim[idx * 3 + 0] = colorValue;
        interim[idx * 3 + 1] = colorValue;
        interim[idx * 3 + 2] = colorValue;
    }
}

__global__ void binarize_kernel_uint8(const uint8_t *input,
                                      uint8_t *binary, uint8_t *interim,
                                      int width, int height, uint8_t threshold) {
    // Определяем индексы
    int x = blockIdx.x * blockDim.x + threadIdx.x;      // Индекс столбца
    int y = blockIdx.y * blockDim.y + threadIdx.y;      // Индекс строки

    // Проверка выхода за границы изображения
    if (x < width && y < height) {
        int idx = y * width + x;
        uint8_t r = input[idx * 3 + 0];             // Red (красный)
        uint8_t g = input[idx * 3 + 1];             // Green (зеленый)
        uint8_t b = input[idx * 3 + 2];             // Blue (синий)
        uint8_t intensity = (r + g + b) / 3;            // Интенсивность (среднее по каналам)

        // Сравнение интенсивности с порогом, перевод в бинарный формат (0 и 1)
        // 1 для true, 0 для false
        binary[idx] = (intensity >= threshold);
        uint8_t colorValue = binary[idx] * 255;
        interim[idx * 3 + 0] = colorValue;
        interim[idx * 3 + 1] = colorValue;
        interim[idx * 3 + 2] = colorValue;
    }
}

__global__ void binarize_kernel_int16(const int16_t *input,
                                      uint8_t *binary, int16_t *interim,
                                      int width, int height, int16_t threshold) {
    // Определяем индексы
    int x = blockIdx.x * blockDim.x + threadIdx.x;      // Индекс столбца
    int y = blockIdx.y * blockDim.y + threadIdx.y;      // Индекс строки

    // Проверка выхода за границы изображения
    if (x < width && y < height) {
        int idx = y * width + x;
        int16_t r = input[idx * 3 + 0];             // Red (красный)
        int16_t g = input[idx * 3 + 1];             // Green (зеленый)
        int16_t b = input[idx * 3 + 2];             // Blue (синий)
        int16_t intensity = (r + g + b) / 3;            // Интенсивность (среднее по каналам)

        // Сравнение интенсивности с порогом, перевод в бинарный формат (0 и 1)
        // 1 для true, 0 для false
        binary[idx] = (intensity >= threshold);
        int16_t colorValue = binary[idx] * 255;
        interim[idx * 3 + 0] = colorValue;
        interim[idx * 3 + 1] = colorValue;
        interim[idx * 3 + 2] = colorValue;
    }
}

__global__ void binarize_kernel_int32(const int32_t *input,
                                      uint8_t *binary, int32_t *interim,
                                      int width, int height, int32_t threshold) {
    // Определяем индексы
    int x = blockIdx.x * blockDim.x + threadIdx.x;      // Индекс столбца
    int y = blockIdx.y * blockDim.y + threadIdx.y;      // Индекс строки

    // Проверка выхода за границы изображения
    if (x < width && y < height) {
        int idx = y * width + x;
        int32_t r = input[idx * 3 + 0];             // Red (красный)
        int32_t g = input[idx * 3 + 1];             // Green (зеленый)
        int32_t b = input[idx * 3 + 2];             // Blue (синий)
        int32_t intensity = (r + g + b) / 3;            // Интенсивность (среднее по каналам)

        // Сравнение интенсивности с порогом, перевод в бинарный формат (0 и 1)
        // 1 для true, 0 для false
        binary[idx] = (intensity >= threshold);
        int32_t colorValue = binary[idx] * 255;
        interim[idx * 3 + 0] = colorValue;
        interim[idx * 3 + 1] = colorValue;
        interim[idx * 3 + 2] = colorValue;
    }
}

__global__ void binarize_kernel_float16(const __half *input,
                                        uint8_t *binary, __half *interim,
                                        int width, int height, __half threshold) {
    // Определяем индексы
    int x = blockIdx.x * blockDim.x + threadIdx.x;      // Индекс столбца
    int y = blockIdx.y * blockDim.y + threadIdx.y;      // Индекс строки

    // Проверка выхода за границы изображения
    if (x < width && y < height) {
        int idx = y * width + x;
        __half r = input[idx * 3 + 0];             // Red (красный)
        __half g = input[idx * 3 + 1];             // Green (зеленый)
        __half b = input[idx * 3 + 2];             // Blue (синий)
        __half intensity = __hdiv((r + g + b), 3);            // Интенсивность (среднее по каналам)

        // Сравнение интенсивности с порогом, перевод в бинарный формат (0 и 1)
        // 1 для true, 0 для false
        //binary[idx] = (intensity >= threshold);
        binary[idx] = (intensity >= threshold);
        __half colorValue = __int2half_rn(binary[idx] * 255);
        interim[idx * 3 + 0] = colorValue;
        interim[idx * 3 + 1] = colorValue;
        interim[idx * 3 + 2] = colorValue;
    }
}

__global__ void binarize_kernel_float32(const float *input,
                                        uint8_t *binary, float *interim,
                                        int width, int height, float threshold) {
    // Определяем индексы
    int x = blockIdx.x * blockDim.x + threadIdx.x;      // Индекс столбца
    int y = blockIdx.y * blockDim.y + threadIdx.y;      // Индекс строки

    // Проверка выхода за границы изображения
    if (x < width && y < height) {
        int idx = y * width + x;
        float r = input[idx * 3 + 0];             // Red (красный)
        float g = input[idx * 3 + 1];             // Green (зеленый)
        float b = input[idx * 3 + 2];             // Blue (синий)
        float intensity = (r + g + b) / 3.0;            // Интенсивность (среднее по каналам)

        // Сравнение интенсивности с порогом, перевод в бинарный формат (0 и 1)
        // 1 для true, 0 для false
        binary[idx] = (intensity >= threshold);
        float colorValue = binary[idx] * 255;
        interim[idx * 3 + 0] = colorValue;
        interim[idx * 3 + 1] = colorValue;
        interim[idx * 3 + 2] = colorValue;
    }
}

// Функция эрозии пикселя для каждого ядра GPU
// Проводит для всех соседних пикселей логическое умножение (AND)
// Заменяет значение пикселя на полученный результат
// Радиус поиска соседей определяется шагом эрозии (step)
__global__ void erode_kernel(const uint8_t *binary,
                             unsigned char *output,
                             int width, int height, int step) {
    // Определяем индексы
    int x = blockIdx.x * blockDim.x + threadIdx.x;      // Индекс столбца
    int y = blockIdx.y * blockDim.y + threadIdx.y;      // Индекс строки

    // Проверка выхода за границы изображения
    if (x < width && y < height) {
        // Определяем соседей с учетом граничных пикселей
        int up = max(0, y - step);                  // Строка сверху
        int left = max(0, x - step);                // Столбец слева
        int down = min(height - 1, y + step);       // Строка снизу
        int right = min(width - 1, x + step);       // Столбец справа

        // Переменная для хранения результата
        // Имеет начальное значение 1 для операции AND
        uint8_t result = 1;

        // Проводим операцию AND для всех соседей
        for(int row = up; row <= down; row++) {
            for(int col = left; col <= right; col++) {
                result &= binary[row * width + col];
            }
        }

        // Возвращаем результат
        int idx = y * width + x;
        uint8_t colorValue = result * 255;
        output[idx * 3 + 0] = colorValue;
        output[idx * 3 + 1] = colorValue;
        output[idx * 3 + 2] = colorValue;
    }
}

__global__ void erode_kernel_uint8(const uint8_t *binary,
                                   uint8_t *output,
                                   int width, int height, int step) {
    // Определяем индексы
    int x = blockIdx.x * blockDim.x + threadIdx.x;      // Индекс столбца
    int y = blockIdx.y * blockDim.y + threadIdx.y;      // Индекс строки

    // Проверка выхода за границы изображения
    if (x < width && y < height) {
        // Определяем соседей с учетом граничных пикселей
        int up = max(0, y - step);                  // Строка сверху
        int left = max(0, x - step);                // Столбец слева
        int down = min(height - 1, y + step);       // Строка снизу
        int right = min(width - 1, x + step);       // Столбец справа

        // Переменная для хранения результата
        // Имеет начальное значение 1 для операции AND
        uint8_t result = 1;

        // Проводим операцию AND для всех соседей
        for(int row = up; row <= down; row++) {
            for(int col = left; col <= right; col++) {
                result &= binary[row * width + col];
            }
        }

        // Возвращаем результат
        int idx = y * width + x;
        uint8_t colorValue = result * 255;
        output[idx * 3 + 0] = colorValue;
        output[idx * 3 + 1] = colorValue;
        output[idx * 3 + 2] = colorValue;
    }
}

__global__ void erode_kernel_int16(const uint8_t *binary,
                                   int16_t *output,
                                   int width, int height, int step) {
    // Определяем индексы
    int x = blockIdx.x * blockDim.x + threadIdx.x;      // Индекс столбца
    int y = blockIdx.y * blockDim.y + threadIdx.y;      // Индекс строки

    // Проверка выхода за границы изображения
    if (x < width && y < height) {
        // Определяем соседей с учетом граничных пикселей
        int up = max(0, y - step);                  // Строка сверху
        int left = max(0, x - step);                // Столбец слева
        int down = min(height - 1, y + step);       // Строка снизу
        int right = min(width - 1, x + step);       // Столбец справа

        // Переменная для хранения результата
        // Имеет начальное значение 1 для операции AND
        uint8_t result = 1;

        // Проводим операцию AND для всех соседей
        for(int row = up; row <= down; row++) {
            for(int col = left; col <= right; col++) {
                result &= binary[row * width + col];
            }
        }

        // Возвращаем результат
        int idx = y * width + x;
        int16_t colorValue = result * 255;
        output[idx * 3 + 0] = colorValue;
        output[idx * 3 + 1] = colorValue;
        output[idx * 3 + 2] = colorValue;
    }
}

__global__ void erode_kernel_int32(const uint8_t *binary,
                                   int32_t *output,
                                   int width, int height, int step) {
    // Определяем индексы
    int x = blockIdx.x * blockDim.x + threadIdx.x;      // Индекс столбца
    int y = blockIdx.y * blockDim.y + threadIdx.y;      // Индекс строки

    // Проверка выхода за границы изображения
    if (x < width && y < height) {
        // Определяем соседей с учетом граничных пикселей
        int up = max(0, y - step);                  // Строка сверху
        int left = max(0, x - step);                // Столбец слева
        int down = min(height - 1, y + step);       // Строка снизу
        int right = min(width - 1, x + step);       // Столбец справа

        // Переменная для хранения результата
        // Имеет начальное значение 1 для операции AND
        uint8_t result = 1;

        // Проводим операцию AND для всех соседей
        for(int row = up; row <= down; row++) {
            for(int col = left; col <= right; col++) {
                result &= binary[row * width + col];
            }
        }

        // Возвращаем результат
        int idx = y * width + x;
        int32_t colorValue = result * 255;
        output[idx * 3 + 0] = colorValue;
        output[idx * 3 + 1] = colorValue;
        output[idx * 3 + 2] = colorValue;
    }
}

__global__ void erode_kernel_float16(const uint8_t *binary,
                                     __half *output,
                                     int width, int height, int step) {
    // Определяем индексы
    int x = blockIdx.x * blockDim.x + threadIdx.x;      // Индекс столбца
    int y = blockIdx.y * blockDim.y + threadIdx.y;      // Индекс строки

    // Проверка выхода за границы изображения
    if (x < width && y < height) {
        // Определяем соседей с учетом граничных пикселей
        int up = max(0, y - step);                  // Строка сверху
        int left = max(0, x - step);                // Столбец слева
        int down = min(height - 1, y + step);       // Строка снизу
        int right = min(width - 1, x + step);       // Столбец справа

        // Переменная для хранения результата
        // Имеет начальное значение 1 для операции AND
        uint8_t result = 1;

        // Проводим операцию AND для всех соседей
        for(int row = up; row <= down; row++) {
            for(int col = left; col <= right; col++) {
                result *= binary[row * width + col];
            }
        }

        // Возвращаем результат
        int idx = y * width + x;
        __half colorValue = __int2half_rn(result * 255);
        output[idx * 3 + 0] = colorValue;
        output[idx * 3 + 1] = colorValue;
        output[idx * 3 + 2] = colorValue;
    }
}

__global__ void erode_kernel_float32(const uint8_t *binary,
                                     float *output,
                                     int width, int height, int step) {
    // Определяем индексы
    int x = blockIdx.x * blockDim.x + threadIdx.x;      // Индекс столбца
    int y = blockIdx.y * blockDim.y + threadIdx.y;      // Индекс строки

    // Проверка выхода за границы изображения
    if (x < width && y < height) {
        // Определяем соседей с учетом граничных пикселей
        int up = max(0, y - step);                  // Строка сверху
        int left = max(0, x - step);                // Столбец слева
        int down = min(height - 1, y + step);       // Строка снизу
        int right = min(width - 1, x + step);       // Столбец справа

        // Переменная для хранения результата
        // Имеет начальное значение 1 для операции AND
        uint8_t result = 1;

        // Проводим операцию AND для всех соседей
        for(int row = up; row <= down; row++) {
            for(int col = left; col <= right; col++) {
                result *= binary[row * width + col];
            }
        }

        // Возвращаем результат
        int idx = y * width + x;
        float colorValue = (float) (result * 255);
        output[idx * 3 + 0] = colorValue;
        output[idx * 3 + 1] = colorValue;
        output[idx * 3 + 2] = colorValue;
    }
}