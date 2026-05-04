/**
  ******************************************************************************
  * @file    iis3dwb.c
  * @brief   IIS3DWB SPI driver implementation.
  ******************************************************************************
  */

#include "iis3dwb.h"
#include "main.h"

#define IIS3DWB_READ_BIT        0x80u
#define IIS3DWB_SPI_TIMEOUT_MS  100u

static inline void cs_low(iis3dwb_t *dev)
{
    app_spi_activity_led_set(1u);
    HAL_GPIO_WritePin(dev->cs_port, dev->cs_pin, GPIO_PIN_RESET);
}

static inline void cs_high(iis3dwb_t *dev)
{
    HAL_GPIO_WritePin(dev->cs_port, dev->cs_pin, GPIO_PIN_SET);
    app_spi_activity_led_set(0u);
}

HAL_StatusTypeDef iis3dwb_read_reg(iis3dwb_t *dev,
                                   uint8_t reg,
                                   uint8_t *data,
                                   uint16_t len)
{
    uint8_t cmd = (uint8_t)(reg | IIS3DWB_READ_BIT);
    HAL_StatusTypeDef st;

    cs_low(dev);
    st = HAL_SPI_Transmit(dev->hspi, &cmd, 1, IIS3DWB_SPI_TIMEOUT_MS);
    if (st == HAL_OK) {
        st = HAL_SPI_Receive(dev->hspi, data, len, IIS3DWB_SPI_TIMEOUT_MS);
    }
    cs_high(dev);
    return st;
}

HAL_StatusTypeDef iis3dwb_write_reg(iis3dwb_t *dev,
                                    uint8_t reg,
                                    uint8_t value)
{
    uint8_t buf[2] = { (uint8_t)(reg & 0x7Fu), value };
    HAL_StatusTypeDef st;

    cs_low(dev);
    st = HAL_SPI_Transmit(dev->hspi, buf, 2, IIS3DWB_SPI_TIMEOUT_MS);
    cs_high(dev);
    return st;
}

HAL_StatusTypeDef iis3dwb_init(iis3dwb_t *dev,
                               SPI_HandleTypeDef *hspi,
                               GPIO_TypeDef *cs_port,
                               uint16_t cs_pin,
                               iis3dwb_fs_t full_scale)
{
    uint8_t whoami = 0;

    dev->hspi    = hspi;
    dev->cs_port = cs_port;
    dev->cs_pin  = cs_pin;

    /* Deassert CS; sensor needs ~10 ms boot time after power-up. */
    cs_high(dev);
    HAL_Delay(20);

    if (iis3dwb_read_reg(dev, IIS3DWB_REG_WHO_AM_I, &whoami, 1) != HAL_OK) {
        return HAL_ERROR;
    }
    if (whoami != IIS3DWB_WHO_AM_I_VAL) {
        return HAL_ERROR;
    }

    /* BDU=1 ensures MSB/LSB of each axis belong to the same sample; IF_INC is
     * required so a 6-byte burst read of OUTX_L..OUTZ_H walks through regs. */
    if (iis3dwb_write_reg(dev, IIS3DWB_REG_CTRL3_C,
                          IIS3DWB_CTRL3_C_BDU | IIS3DWB_CTRL3_C_IF_INC) != HAL_OK) {
        return HAL_ERROR;
    }

    /* Turn on the XL at 26.667 kHz with the selected full-scale. LPF2 stays
     * off so the full 6 kHz bandwidth reaches the FFT. */
    if (iis3dwb_write_reg(dev, IIS3DWB_REG_CTRL1_XL,
                          IIS3DWB_ODR_XL_26K7 | (uint8_t)full_scale) != HAL_OK) {
        return HAL_ERROR;
    }

    /* Datasheet sensitivities (mg/LSB) -> cache as g/LSB. */
    float mg_per_lsb;
    switch (full_scale) {
        case IIS3DWB_FS_2G:  mg_per_lsb = 0.061f; break;
        case IIS3DWB_FS_4G:  mg_per_lsb = 0.122f; break;
        case IIS3DWB_FS_8G:  mg_per_lsb = 0.244f; break;
        case IIS3DWB_FS_16G: mg_per_lsb = 0.488f; break;
        default:             mg_per_lsb = 0.061f; break;
    }
    dev->sensitivity_g_per_lsb = mg_per_lsb * 0.001f;

    /* Discard first few samples while the sensor settles. */
    HAL_Delay(5);
    int16_t discard[3];
    for (int i = 0; i < 8; i++) {
        (void)iis3dwb_read_accel_raw(dev, discard);
    }

    return HAL_OK;
}

uint8_t iis3dwb_data_ready(iis3dwb_t *dev)
{
    uint8_t status = 0;
    if (iis3dwb_read_reg(dev, IIS3DWB_REG_STATUS_REG, &status, 1) != HAL_OK) {
        return 0;
    }
    return (status & IIS3DWB_STATUS_XLDA) ? 1u : 0u;
}

HAL_StatusTypeDef iis3dwb_read_accel_raw(iis3dwb_t *dev, int16_t raw_xyz[3])
{
    uint8_t buf[6];
    HAL_StatusTypeDef st = iis3dwb_read_reg(dev, IIS3DWB_REG_OUTX_L_XL, buf, 6);
    if (st != HAL_OK) return st;

    raw_xyz[0] = (int16_t)((uint16_t)buf[0] | ((uint16_t)buf[1] << 8));
    raw_xyz[1] = (int16_t)((uint16_t)buf[2] | ((uint16_t)buf[3] << 8));
    raw_xyz[2] = (int16_t)((uint16_t)buf[4] | ((uint16_t)buf[5] << 8));
    return HAL_OK;
}

HAL_StatusTypeDef iis3dwb_read_accel_g(iis3dwb_t *dev, float xyz_g[3])
{
    int16_t raw[3];
    HAL_StatusTypeDef st = iis3dwb_read_accel_raw(dev, raw);
    if (st != HAL_OK) return st;

    xyz_g[0] = (float)raw[0] * dev->sensitivity_g_per_lsb;
    xyz_g[1] = (float)raw[1] * dev->sensitivity_g_per_lsb;
    xyz_g[2] = (float)raw[2] * dev->sensitivity_g_per_lsb;
    return HAL_OK;
}
