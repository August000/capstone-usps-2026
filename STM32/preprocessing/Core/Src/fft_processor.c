/**
  ******************************************************************************
  * @file    fft_processor.c
  * @brief   CMSIS-DSP real FFT pipeline.
  ******************************************************************************
  */

#include "fft_processor.h"
#include <math.h>

int fft_processor_init(fft_processor_t *fp)
{
    if (arm_rfft_fast_init_f32(&fp->rfft, FFT_SIZE) != ARM_MATH_SUCCESS) {
        return -1;
    }

    /* Periodic Hann window: w[n] = 0.5 * (1 - cos(2*pi*n/N)).
     * Periodic (N, not N-1) is the correct form for FFT analysis. */
    const float k = 2.0f * 3.14159265358979323846f / (float)FFT_SIZE;
    for (uint32_t n = 0; n < FFT_SIZE; n++) {
        fp->hann[n] = 0.5f * (1.0f - cosf(k * (float)n));
    }
    return 0;
}

void fft_processor_run(fft_processor_t *fp,
                       float *input,
                       float *scratch,
                       float *mag)
{
    /* 1. Remove DC (strong g-component from gravity otherwise swamps bin 0). */
    float mean = 0.0f;
    arm_mean_f32(input, FFT_SIZE, &mean);
    for (uint32_t n = 0; n < FFT_SIZE; n++) {
        input[n] -= mean;
    }

    /* 2. Apply Hann window in place. */
    arm_mult_f32(input, fp->hann, input, FFT_SIZE);

    /* 3. Real FFT -> packed complex in `scratch`.
     *    Layout: scratch[0] = Re{X[0]}, scratch[1] = Re{X[N/2]},
     *            then (Re, Im) interleaved for k = 1 .. N/2-1. */
    arm_rfft_fast_f32(&fp->rfft, input, scratch, 0 /* forward */);

    /* 4. Compute single-sided magnitude spectrum, bins 0..N/2 inclusive.
     *    Trick: zero out scratch[1] so arm_cmplx_mag treats bin 0 as
     *    (Re, 0); patch up bin 0 and bin N/2 explicitly. */
    const float dc  = scratch[0];
    const float nyq = scratch[1];
    scratch[1] = 0.0f;

    arm_cmplx_mag_f32(scratch, mag, FFT_SIZE / 2u);
    mag[0]              = fabsf(dc);
    mag[FFT_SIZE / 2u]  = fabsf(nyq);
}
