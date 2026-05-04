/**
  ******************************************************************************
  * @file    iis3dwb.h
  * @brief   Minimal SPI driver for the IIS3DWB 3-axis ultra-wide bandwidth
  *          vibration sensor (STEVAL-MKI252KA breakout).
  *
  *          Datasheet: IIS3DWB - 3-axis, digital output, low-noise,
  *          high-bandwidth (6 kHz) MEMS vibration sensor.
  *          Fixed ODR = 26.667 kHz, SPI max 10 MHz, 16-bit signed output.
  ******************************************************************************
  */

#ifndef IIS3DWB_H
#define IIS3DWB_H

#ifdef __cplusplus
extern "C" {
#endif

#include "stm32h7xx_hal.h"
#include <stdint.h>

/* --- Register map ---------------------------------------------------------*/
#define IIS3DWB_REG_WHO_AM_I     0x0F
#define IIS3DWB_REG_CTRL1_XL     0x10
#define IIS3DWB_REG_CTRL3_C      0x12
#define IIS3DWB_REG_STATUS_REG   0x1E
#define IIS3DWB_REG_OUTX_L_XL    0x28

#define IIS3DWB_WHO_AM_I_VAL     0x7B

/* CTRL1_XL: [7:4]=ODR_XL, [3:2]=FS_XL, [1]=LPF2_XL_EN */
#define IIS3DWB_ODR_XL_26K7      (0x5u << 4)   /* 26.667 kHz (only active ODR) */
#define IIS3DWB_LPF2_XL_EN       (0x1u << 1)

/* CTRL3_C: [6]=BDU, [2]=IF_INC (auto-increment on multi-byte SPI reads) */
#define IIS3DWB_CTRL3_C_BDU      (0x1u << 6)
#define IIS3DWB_CTRL3_C_IF_INC   (0x1u << 2)

/* STATUS_REG */
#define IIS3DWB_STATUS_XLDA      (0x1u << 0)

/* Fixed sensor ODR in Hz */
#define IIS3DWB_SAMPLE_RATE_HZ   26667.0f

/* --- Types ----------------------------------------------------------------*/
typedef enum {
    IIS3DWB_FS_2G  = (0x0u << 2),
    IIS3DWB_FS_16G = (0x1u << 2),
    IIS3DWB_FS_4G  = (0x2u << 2),
    IIS3DWB_FS_8G  = (0x3u << 2)
} iis3dwb_fs_t;

typedef struct {
    SPI_HandleTypeDef *hspi;
    GPIO_TypeDef      *cs_port;
    uint16_t           cs_pin;
    float              sensitivity_g_per_lsb;  /* cached from full-scale */
} iis3dwb_t;

/* --- API ------------------------------------------------------------------*/

/** Initialise sensor: verifies WHO_AM_I and programs ODR / full-scale / BDU. */
HAL_StatusTypeDef iis3dwb_init(iis3dwb_t *dev,
                               SPI_HandleTypeDef *hspi,
                               GPIO_TypeDef *cs_port,
                               uint16_t cs_pin,
                               iis3dwb_fs_t full_scale);

/** Read an arbitrary register block (uses IF_INC auto-increment). */
HAL_StatusTypeDef iis3dwb_read_reg(iis3dwb_t *dev,
                                   uint8_t reg,
                                   uint8_t *data,
                                   uint16_t len);

/** Write a single register. */
HAL_StatusTypeDef iis3dwb_write_reg(iis3dwb_t *dev,
                                    uint8_t reg,
                                    uint8_t value);

/** Non-blocking: returns 1 if a new XL sample is available, 0 otherwise. */
uint8_t iis3dwb_data_ready(iis3dwb_t *dev);

/** Read the 3 raw int16 acceleration samples (little-endian on the wire). */
HAL_StatusTypeDef iis3dwb_read_accel_raw(iis3dwb_t *dev, int16_t raw_xyz[3]);

/** Read the 3 acceleration samples scaled to g units (float). */
HAL_StatusTypeDef iis3dwb_read_accel_g(iis3dwb_t *dev, float xyz_g[3]);

#ifdef __cplusplus
}
#endif

#endif /* IIS3DWB_H */
