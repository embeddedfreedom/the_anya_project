/*
 * ANYA: Amodal Non-Neural Yield Architecture
 * Copyright (C) 2026 Diptopal Basu (embeddedfreedom)
 * License: GPL v2
 */



#include <fftw3.h>
#include "anya_core.h"

// Pre-allocated plans to maintain 1kHz/20kHz timing
static fftw_plan g_plan;
static double *g_in;
static fftw_complex *g_out;

void anya_resonance_init() {
    int n = VOXEL_DIM;
    g_in = (double*) fftw_malloc(sizeof(double) * n * n * n);
    g_out = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * n * n * (n/2 + 1));
    // Create plan for 3D Real-to-Complex FFT
    g_plan = fftw_plan_dft_r2c_3d(n, n, n, g_in, g_out, FFTW_MEASURE);
}

void anya_calculate_vibration(anya_shm_t *shm) {
    int n = VOXEL_DIM;
    // 1. Copy Stage to FFT Input (Vibrate the spatial data)
    for(int i = 0; i < n*n*n; i++) {
        g_in[i] = (double)((uint8_t*)shm->stage)[i];
    }

    // 2. Execute FFT
    fftw_execute(g_plan);

    // 3. Calculate Resonance Gradient (Magnitude of first harmonic)
    // This is the "Amodal Yield" - how much the scene 'rings' true
    double mag = 0;
    for(int i = 0; i < 10; i++) { // Sample low-frequency resonance
        mag += g_out[i][0] * g_out[i][0] + g_out[i][1] * g_out[i][1];
    }
    shm->resonance_gradient = (float)mag;
}
