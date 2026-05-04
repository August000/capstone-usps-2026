/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.h
  * @brief          : Header for main.c file.
  *                   This file contains the common defines of the application.
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* USER CODE END Header */

/* Define to prevent recursive inclusion -------------------------------------*/
#ifndef __MAIN_H
#define __MAIN_H

#ifdef __cplusplus
extern "C" {
#endif

/* Includes ------------------------------------------------------------------*/
#include "stm32h7xx_hal.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */

/* USER CODE END Includes */

/* Exported types ------------------------------------------------------------*/
/* USER CODE BEGIN ET */

/* USER CODE END ET */

/* Exported constants --------------------------------------------------------*/
/* USER CODE BEGIN EC */

/* USER CODE END EC */

/* Exported macro ------------------------------------------------------------*/
/* USER CODE BEGIN EM */
#define APP_ERROR_UNKNOWN                  1u
#define APP_ERROR_RCC_OSC                  2u
#define APP_ERROR_RCC_CLOCK                3u
#define APP_ERROR_SPI4_PERIPHCLK           4u
#define APP_ERROR_SPI4_INIT                5u
#define APP_ERROR_USART6_PERIPHCLK         6u
#define APP_ERROR_USART6_INIT              7u
#define APP_ERROR_USART6_TXFIFO            8u
#define APP_ERROR_USART6_RXFIFO            9u
#define APP_ERROR_USART6_FIFO_DISABLE      10u
#define APP_ERROR_IIS3DWB_WHOAMI_READ      11u
#define APP_ERROR_IIS3DWB_WHOAMI_VALUE     12u
#define APP_ERROR_IIS3DWB_CONFIG           13u
#define APP_ERROR_FFT_INIT                 14u
#define APP_ERROR_IIS3DWB_SAMPLE_READ      15u
#define APP_ERROR_IIS3DWB_WHOAMI_ZERO      16u
#define APP_ERROR_IIS3DWB_WHOAMI_FLOATING  17u

#define APP_FATAL(CODE) do { app_error_code = (uint8_t)(CODE); Error_Handler(); } while (0)
#define APP_FATAL_DETAIL(CODE, DETAIL) do { \
  app_error_code = (uint8_t)(CODE); \
  app_error_detail = (uint8_t)(DETAIL); \
  Error_Handler(); \
} while (0)

/* USER CODE END EM */

/* Exported functions prototypes ---------------------------------------------*/
void Error_Handler(void);

/* USER CODE BEGIN EFP */
extern volatile uint8_t app_error_code;
extern volatile uint8_t app_error_detail;
void app_spi_activity_led_set(uint8_t active);

/* USER CODE END EFP */

/* Private defines -----------------------------------------------------------*/
#define OSC32_IN_Pin GPIO_PIN_14
#define OSC32_IN_GPIO_Port GPIOC
#define OSC32_OUT_Pin GPIO_PIN_15
#define OSC32_OUT_GPIO_Port GPIOC
#define PH0_MCU_Pin GPIO_PIN_0
#define PH0_MCU_GPIO_Port GPIOH
#define PH1_MCU_Pin GPIO_PIN_1
#define PH1_MCU_GPIO_Port GPIOH

/* USER CODE BEGIN Private defines */
/* IIS3DWB chip-select (software NSS) — PE4, pin labelled SPI4_CS on the ZIO header. */
#define SENSOR_CS_Pin        GPIO_PIN_4
#define SENSOR_CS_GPIO_Port  GPIOE

/* PC_0 push-pull output — transfer LED. Off while collecting data, blinking
 * during RAW4 transmission, and solid during FFT4 transmission. */
#define LED_SPI_ACTIVE_Pin        GPIO_PIN_0
#define LED_SPI_ACTIVE_GPIO_Port  GPIOC

/* PC_3 push-pull output — link-fail LED. High when the firmware has not
 * heard a Pi heartbeat (POL2 ping) within LINK_HEARTBEAT_TIMEOUT_MS. The
 * Pi-side observer infers the reverse direction (STM32 → Pi) by watching
 * for STA1/FFT4 frames; the two together cover both UART6 wire halves. */
#define LED_LINK_BAD_Pin          GPIO_PIN_3
#define LED_LINK_BAD_GPIO_Port    GPIOC

/* PC_12 digital input — TSSP58038 IR-receiver trigger. OUT is active-low, so
 * a falling edge while the firmware is ARMED starts a single 3 s X/Y/Z
 * capture; afterwards the firmware enters a 10 s cool-down and ignores PC_12
 * until it re-arms. */
#define TSSP_TRIGGER_Pin          GPIO_PIN_12
#define TSSP_TRIGGER_GPIO_Port    GPIOC
/* USER CODE END Private defines */

#ifdef __cplusplus
}
#endif

#endif /* __MAIN_H */
