/**
  ******************************************************************************
  * @file    fft_processor.h
  * @brief   High-definition real-FFT processor built on CMSIS-DSP
  *          (arm_rfft_fast_f32). Applies DC removal + Hann window and returns
  *          the single-sided magnitude spectrum.
  ******************************************************************************
  */

#ifndef FFT_PROCESSOR_H
#define FFT_PROCESSOR_H

#ifdef __cplusplus
extern "C" {
#endif

#include "arm_math.h"
#include <stdint.h>

/* Override with -DFFT_SIZE=1024 or larger in the build for finer resolution.
 * Supported sizes (arm_rfft_fast_f32): 32, 64, 128, 256, 512, 1024, 2048, 4096. */
#ifndef FFT_SIZE
#define FFT_SIZE 1024u
#endif

#define FFT_BINS (FFT_SIZE / 2u + 1u)   /* bins 0..N/2 inclusive */

typedef struct {
    arm_rfft_fast_instance_f32 rfft;
    float hann[FFT_SIZE];
} fft_processor_t;

/** Pre-computes the Hann window and initialises the CMSIS-DSP RFFT tables. */
int fft_processor_init(fft_processor_t *fp);

/** Run one FFT frame.
 *  @param input   length FFT_SIZE. DC-removed and windowed in place.
 *  @param scratch length FFT_SIZE. Holds the packed complex output of RFFT.
 *  @param mag     length FFT_BINS. Receives single-sided |X[k]| for k=0..N/2.
 */
void fft_processor_run(fft_processor_t *fp,
                       float *input,
                       float *scratch,
                       float *mag);

#ifdef __cplusplus
}
#endif

#endif /* FFT_PROCESSOR_H */
