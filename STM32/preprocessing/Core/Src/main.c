/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body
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
/* Includes ------------------------------------------------------------------*/
#include "main.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include "iis3dwb.h"
#include "fft_processor.h"
#include <string.h>
#include <stdio.h>
/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */
/* Binary frame headers sent over UART.
 * FFT4 uses the second uint32 as `bins`.
 * RAW4 uses the same 40-byte layout, interpreting the first uint32 as
 * `sample_count` and the second as `payload_bytes`.
 * Host (Raspberry Pi) can parse via struct.unpack("<4sBBBBIIfI12sBxxx", ...). */
#define FFT_FRAME_MAGIC       "FFT4"
#define FFT_PROTOCOL_VERSION  4u
#define FFT_TRAILER_MAGIC     "END4"
#define RAW_FRAME_MAGIC       "RAW4"
#define RAW_PROTOCOL_VERSION  1u
#define RAW_TRAILER_MAGIC     "RND4"
#define UART_BAUD_RATE        921600
#define UART_TX_CHUNK_BYTES   256u
#define UART_TX_CHUNK_GAP_MS  1u

/* Configure each board on the shared bus with a unique slot from 0..6.
 * The Pi pings slots in order with POL2 to verify the UART link, and
 * learns the immutable 96-bit STM32 UID from the FFT4 / STA1 headers. */
#define MAX_MICROCONTROLLERS  7u
#define BOARD_SLOT            6u
#define EXPECTED_BOARD_COUNT  7u
#define UART_TEXT_DEBUG_ENABLED 0u

/* POL2 is the Pi -> STM32 bus-control frame. Capture is still gated on PC_12.
 * POLL_COMMAND_STATUS is a heartbeat/status request. POLL_COMMAND_SEND grants
 * the addressed board exclusive permission to transmit its stored capture. */
#define POLL_FRAME_MAGIC      "POL2"
#define POLL_PROTOCOL_VERSION 1u
#define POLL_AXIS_X_MASK      0x01u
#define POLL_AXIS_Y_MASK      0x02u
#define POLL_AXIS_Z_MASK      0x04u
#define POLL_AXIS_ALL_MASK    (POLL_AXIS_X_MASK | POLL_AXIS_Y_MASK | POLL_AXIS_Z_MASK)
#define POLL_COMMAND_STATUS   0u
#define POLL_COMMAND_SEND     1u
#define POLL_REST_TIMEOUT_MS  100u

/* TSSP58038-driven capture trigger. Each NUCLEO-H7A3ZI-Q has its own
 * TSSP58038 IR receiver wired into PC_12. The receiver output is active-low:
 * while the firmware is ARMED and PC_12 falls low, one 3 s raw capture burst
 * is stored in RAM. The board then waits in READY until the Pi sends POL2
 * command SEND for this BOARD_SLOT. That prevents multiple boards from
 * transmitting over the shared UART/RS485 bus at the same time. */
#define CAPTURE_WINDOW_MS         3000u
#define CAPTURE_COOLDOWN_MS      10000u
#define CAPTURE_RAW_SAMPLE_COUNT  80001u
#define CAPTURE_FFT_FRAMES        (CAPTURE_RAW_SAMPLE_COUNT / FFT_SIZE)
#define RAW_BYTES_PER_SAMPLE      2u
#define RAW_FNV1A_OFFSET          2166136261u
#define RAW_FNV1A_PRIME           16777619u

/* Link-health heartbeat. The Pi sends a POL2 ping every couple of seconds.
 * If the STM32 has not seen a valid POL2 within LINK_HEARTBEAT_TIMEOUT_MS
 * the link-bad LED on PC_3 lights up and the next STA1 reports link_ok=0.
 * The Pi infers the reverse direction (STM32 → Pi) from the absence of
 * STA1 / FFT4 frames within a comparable window. */
#define LINK_HEARTBEAT_TIMEOUT_MS 5000u
#define LED_BOOT_SELFTEST_ENABLED 0u

/* STA1 status frame — small (24 byte) binary message the firmware emits
 * only as the immediate reply to an addressed Pi POL2 command. Keeping STA1
 * request/response-only prevents status frames from colliding on the shared
 * bus. The flags field carries the simple binary
 * indicators the Pi-side LEDs / log line consume. */
#define STATUS_FRAME_MAGIC        "STA1"
#define STATUS_PROTOCOL_VERSION   1u
#define STATUS_FLAG_SENSOR_ACTIVE       0x0001u
#define STATUS_FLAG_LINK_OK             0x0002u
#define STATUS_FLAG_TRIGGER_ARMED       0x0004u
#define STATUS_FLAG_COOLDOWN            0x0008u
#define STATUS_FLAG_CAPTURE_IN_PROGRESS 0x0010u
#define STATUS_FLAG_TSSP_HIGH           0x0020u
#define STATUS_FLAG_SPI_BUSY            0x0040u
#define STATUS_FLAG_CAPTURE_READY       0x0080u
#define STATUS_FLAG_TRANSMITTING        0x0100u

#if BOARD_SLOT >= MAX_MICROCONTROLLERS
#error "BOARD_SLOT must be in the range 0..6"
#endif
#if EXPECTED_BOARD_COUNT < 1 || EXPECTED_BOARD_COUNT > MAX_MICROCONTROLLERS
#error "EXPECTED_BOARD_COUNT must be in the range 1..7"
#endif
/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/

SPI_HandleTypeDef hspi4;

UART_HandleTypeDef huart6;

/* USER CODE BEGIN PV */
static iis3dwb_t       g_sensor;
static fft_processor_t g_fft;

/* Big buffers live in .bss (zero-initialised) in the default SRAM region.
 *   raw_capture[][][] : 3 s worth of complete FFT windows, int16 sensor counts
 *   samples[]         : one axis converted to g before FFT processing
 *   fft_work[]        : scratch for arm_rfft_fast_f32 packed output (reused)
 *   mag[]             : resulting single-sided magnitude spectrum (reused)
 * For FFT_SIZE=1024 and a 3 s IIS3DWB burst, raw_capture is ~479 KiB. */
static int16_t raw_capture[CAPTURE_FFT_FRAMES][3u][FFT_SIZE];
static float samples[FFT_SIZE];
static float fft_work[FFT_SIZE];
static float mag[FFT_BINS];
static uint16_t mag_wire[FFT_BINS];
static uint8_t board_uid[12];
static uint32_t frame_sequence = 0u;

/* Axis indices used in the UART header (must match the host-side parser). */
#define AXIS_X 0u
#define AXIS_Y 1u
#define AXIS_Z 2u

/* Binary header packet (40 bytes, little-endian) transmitted before each mag
 * block. Layout: magic(4) | version(1) | board_slot(1) | board_count(1) |
 * axis(1) | fft_size(4) | bins(4) | sample_rate(4) | sequence(4) |
 * board_uid(12) | fs_g(1) | reserved(3).
 * FFT4 appends a trailer after magnitudes: trailer_magic(4) | sequence(4). */
typedef struct __attribute__((packed)) {
    char     magic[4];
    uint8_t  protocol_version;
    uint8_t  board_slot;
    uint8_t  board_count;
    uint8_t  axis;
    uint32_t fft_size;
    uint32_t bins;
    float    sample_rate_hz;
    uint32_t sequence;
    uint8_t  board_uid[12];
    uint8_t  fs_g;
    uint8_t  reserved[3];
} fft_frame_header_t;

typedef struct __attribute__((packed)) {
    char     magic[4];
    uint32_t sequence;
} fft_frame_trailer_t;

typedef struct __attribute__((packed)) {
    char     magic[4];
    uint8_t  protocol_version;
    uint8_t  board_slot;
    uint8_t  board_count;
    uint8_t  axis;
    uint32_t sample_count;
    uint32_t payload_bytes;
    float    sample_rate_hz;
    uint32_t sequence;
    uint8_t  board_uid[12];
    uint8_t  fs_g;
    uint8_t  reserved[3];
} raw_frame_header_t;

typedef struct __attribute__((packed)) {
    char     magic[4];
    uint32_t sequence;
    uint32_t payload_checksum;
} raw_frame_trailer_t;

/* STA1 status frame (24 bytes, little-endian).
 * Layout: magic(4) | protocol_version(1) | board_slot(1) | flags(2) |
 * board_uid(12) | captures_completed(4).
 * The Pi parses with struct.unpack("<4sBBH12sI", ...). */
typedef struct __attribute__((packed)) {
    char     magic[4];
    uint8_t  protocol_version;
    uint8_t  board_slot;
    uint16_t flags;
    uint8_t  board_uid[12];
    uint32_t captures_completed;
} status_frame_t;

typedef enum {
    CAP_STATE_ARMED,
    CAP_STATE_CAPTURING,
    CAP_STATE_READY,
    CAP_STATE_TRANSMITTING,
    CAP_STATE_COOLDOWN
} capture_state_t;

typedef enum {
    LED_TRANSFER_IDLE,
    LED_TRANSFER_RAW_BLINK,
    LED_TRANSFER_FFT_SOLID
} led_transfer_mode_t;

_Static_assert(sizeof(fft_frame_header_t) == 40u,
               "FFT4 header wire size must stay 40 bytes");
_Static_assert(sizeof(fft_frame_trailer_t) == 8u,
               "FFT4 trailer wire size must stay 8 bytes");
_Static_assert(sizeof(raw_frame_header_t) == 40u,
               "RAW4 header wire size must stay 40 bytes");
_Static_assert(sizeof(raw_frame_trailer_t) == 12u,
               "RAW4 trailer wire size must stay 12 bytes");
_Static_assert(sizeof(status_frame_t) == 24u,
               "STA1 status frame wire size must stay 24 bytes");
_Static_assert(CAPTURE_FFT_FRAMES > 0u,
               "3 s capture must contain at least one FFT frame");

static capture_state_t cap_state = CAP_STATE_ARMED;
static uint32_t state_entered_ms = 0u;
static uint32_t last_pi_ping_ms = 0u;
static uint32_t captures_completed = 0u;
static uint8_t  poll_window[4] = {0};
static uint8_t  spi_busy = 0u;
static uint8_t  tx_request_pending = 0u;
static uint8_t  tx_axis_mask_pending = POLL_AXIS_ALL_MASK;
static led_transfer_mode_t led_transfer_mode = LED_TRANSFER_IDLE;
static uint32_t led_last_toggle_ms = 0u;
static GPIO_PinState led_raw_blink_state = GPIO_PIN_RESET;
static volatile uint8_t tssp_trigger_latched = 0u;
volatile uint8_t app_error_code = APP_ERROR_UNKNOWN;
volatile uint8_t app_error_detail = 0u;
/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
static void MPU_Config(void);
static void MX_GPIO_Init(void);
static void MX_SPI4_Init(void);
static void MX_USART6_UART_Init(void);
/* USER CODE BEGIN PFP */
static void uart_debug_write(const char *msg);
static void read_board_uid(void);
static void format_board_uid(char *dst, size_t dst_len);
static int  drain_pi_heartbeat(void);
static void service_pi_heartbeat(uint32_t now, uint8_t tssp_high,
                                 uint8_t allow_status_reply);
static void capture_raw_burst_xyz(void);
static void load_axis_samples_from_raw(uint32_t frame_index, uint8_t axis);
static void process_and_send_axis(const float *src, uint8_t axis, uint8_t fs_g);
static uint16_t float32_to_float16_bits(float value);
static uint32_t fnv1a32_update(uint32_t checksum, const uint8_t *data, size_t length);
static void uart_transmit_chunked(const uint8_t *data, size_t length);
static void uart_send_raw_frame(const int16_t *src, uint8_t axis, uint8_t fs_g);
static void uart_send_fft_frame(uint8_t axis, uint8_t fs_g);
static uint8_t axis_mask_includes(uint8_t mask, uint8_t axis);
static uint8_t read_tssp_pin(void);
static uint16_t build_status_flags(uint32_t now, uint8_t tssp_high);
static void send_status_frame(uint16_t flags);
static void update_link_led(uint16_t flags);
static void update_spi_led_output(void);
static void set_transfer_led_mode(led_transfer_mode_t mode);
static void service_transfer_led(void);
static void led_boot_selftest(void);
static void recover_uart_rx_errors(void);
static void run_capture_cycle(void);
static void transmit_capture_cycle(uint8_t axis_mask);
/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */

/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MPU Configuration--------------------------------------------------------*/
  MPU_Config();

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_SPI4_Init();
  MX_USART6_UART_Init();
  /* USER CODE BEGIN 2 */
  led_boot_selftest();
  read_board_uid();
  uart_debug_write("STM32 UART boot OK\r\n");
  {
    char uid_line[96];
    char uid_hex[25];
    format_board_uid(uid_hex, sizeof(uid_hex));
    snprintf(uid_line, sizeof(uid_line),
             "Board slot=%u expected_boards=%u uid=%s\r\n",
             (unsigned)BOARD_SLOT, (unsigned)EXPECTED_BOARD_COUNT, uid_hex);
    uart_debug_write(uid_line);
  }

  /* Bring up the vibration sensor at 26.667 kHz, ±2 g. */
  uart_debug_write("Sensor init start\r\n");

  /* Diagnostic: probe WHO_AM_I directly so we can see the actual byte on the
   * wire. 0x7B = sensor OK, 0x00 = MISO stuck low / no power, 0xFF = MISO
   * floating, other = wrong chip or SPI mode mismatch. */
  {
    g_sensor.hspi    = &hspi4;
    g_sensor.cs_port = SENSOR_CS_GPIO_Port;
    g_sensor.cs_pin  = SENSOR_CS_Pin;
    HAL_GPIO_WritePin(SENSOR_CS_GPIO_Port, SENSOR_CS_Pin, GPIO_PIN_SET);
    HAL_Delay(20);

    uint8_t whoami = 0xA5;
    HAL_StatusTypeDef st = iis3dwb_read_reg(&g_sensor, IIS3DWB_REG_WHO_AM_I,
                                            &whoami, 1);
    char line[64];
    snprintf(line, sizeof(line),
             "WHO_AM_I read: spi_status=%d whoami=0x%02X (expect 0x7B)\r\n",
             (int)st, whoami);
    uart_debug_write(line);
    if (st != HAL_OK)
    {
      APP_FATAL(APP_ERROR_IIS3DWB_WHOAMI_READ);
    }
    if (whoami != IIS3DWB_WHO_AM_I_VAL)
    {
      if (whoami == 0x00u)
      {
        APP_FATAL_DETAIL(APP_ERROR_IIS3DWB_WHOAMI_ZERO, whoami);
      }
      if (whoami == 0xFFu)
      {
        APP_FATAL_DETAIL(APP_ERROR_IIS3DWB_WHOAMI_FLOATING, whoami);
      }
      APP_FATAL_DETAIL(APP_ERROR_IIS3DWB_WHOAMI_VALUE, whoami);
    }
  }

  if (iis3dwb_init(&g_sensor, &hspi4,
                   SENSOR_CS_GPIO_Port, SENSOR_CS_Pin,
                   IIS3DWB_FS_2G) != HAL_OK)
  {
    uart_debug_write("Sensor init FAIL\r\n");
    APP_FATAL(APP_ERROR_IIS3DWB_CONFIG);
  }
  uart_debug_write("Sensor init OK\r\n");

  /* Pre-compute Hann window + CMSIS-DSP RFFT twiddle tables once. */
  uart_debug_write("FFT init start\r\n");
  if (fft_processor_init(&g_fft) != 0)
  {
    uart_debug_write("FFT init FAIL\r\n");
    APP_FATAL(APP_ERROR_FFT_INIT);
  }
  uart_debug_write("FFT init OK\r\n");
  uart_debug_write("Waiting for TSSP58038 trigger on PC_12\r\n");

  state_entered_ms = HAL_GetTick();
  /* Treat the link as fresh at boot so the LED is dark until the watchdog
   * actually expires; the Pi will refresh this on its next ping. */
  last_pi_ping_ms = state_entered_ms;
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  while (1)
  {
    /* USER CODE END WHILE */

    /* USER CODE BEGIN 3 */
    uint32_t now = HAL_GetTick();
    uint8_t tssp_high = read_tssp_pin();

    /* Drain any pending Pi heartbeats. A valid addressed POL2 keeps the
     * link-bad LED dark and can trigger an immediate STA1 reply. */
    service_pi_heartbeat(now, tssp_high, 1u);

    switch (cap_state)
    {
      case CAP_STATE_ARMED:
        if (tssp_high)
        {
          cap_state = CAP_STATE_CAPTURING;
          state_entered_ms = now;
          frame_sequence = 0u;
          tssp_trigger_latched = 0u;
          set_transfer_led_mode(LED_TRANSFER_IDLE);
          update_link_led(build_status_flags(now, tssp_high));
        }
        break;

      case CAP_STATE_CAPTURING:
        run_capture_cycle();
        /* Drop POL2 commands that arrived during the blocking 3 s capture.
         * A SEND grant is valid only when it arrives after the board is READY;
         * otherwise the Pi may have already granted a different slot. */
        (void)drain_pi_heartbeat();
        tx_request_pending = 0u;
        cap_state = CAP_STATE_READY;
        state_entered_ms = HAL_GetTick();
        captures_completed++;
        set_transfer_led_mode(LED_TRANSFER_IDLE);
        tssp_trigger_latched = 0u;
        update_link_led(build_status_flags(state_entered_ms, read_tssp_pin()));
        break;

      case CAP_STATE_READY:
        if (tx_request_pending)
        {
          uint8_t axis_mask = tx_axis_mask_pending & POLL_AXIS_ALL_MASK;
          if (axis_mask == 0u)
          {
            axis_mask = POLL_AXIS_ALL_MASK;
          }
          tx_request_pending = 0u;
          cap_state = CAP_STATE_TRANSMITTING;
          state_entered_ms = HAL_GetTick();
          {
            uint16_t flags = build_status_flags(state_entered_ms, read_tssp_pin());
            send_status_frame(flags);
            update_link_led(flags);
          }
          transmit_capture_cycle(axis_mask);
          cap_state = CAP_STATE_COOLDOWN;
          state_entered_ms = HAL_GetTick();
          set_transfer_led_mode(LED_TRANSFER_IDLE);
          {
            uint16_t flags = build_status_flags(state_entered_ms, read_tssp_pin());
            send_status_frame(flags);
            update_link_led(flags);
          }
        }
        break;

      case CAP_STATE_COOLDOWN:
        if ((now - state_entered_ms) >= CAPTURE_COOLDOWN_MS)
        {
          cap_state = CAP_STATE_ARMED;
          state_entered_ms = now;
          tssp_trigger_latched = 0u;
          update_link_led(build_status_flags(now, tssp_high));
        }
        break;
    }

    /* The link LED is refreshed on every tick so PC_3 follows the heartbeat
     * watchdog. STA1 is only transmitted in response to an addressed POL2,
     * which keeps the shared bus collision-free across multiple boards. */
    uint16_t flags_now = build_status_flags(now, tssp_high);
    update_link_led(flags_now);
  }
  /* USER CODE END 3 */
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /*AXI clock gating */
  RCC->CKGAENR = 0xE003FFFF;

  /** Supply configuration update enable
  */
  HAL_PWREx_ConfigSupply(PWR_DIRECT_SMPS_SUPPLY);

  /** Configure the main internal regulator output voltage
  */
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE0);

  while(!__HAL_PWR_GET_FLAG(PWR_FLAG_VOSRDY)) {}

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI;
  RCC_OscInitStruct.HSIState = RCC_HSI_DIV1;
  RCC_OscInitStruct.HSICalibrationValue = 64;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL.PLLM = 4;
  RCC_OscInitStruct.PLL.PLLN = 8;
  RCC_OscInitStruct.PLL.PLLP = 2;
  RCC_OscInitStruct.PLL.PLLQ = 4;
  RCC_OscInitStruct.PLL.PLLR = 2;
  RCC_OscInitStruct.PLL.PLLRGE = RCC_PLL1VCIRANGE_3;
  RCC_OscInitStruct.PLL.PLLVCOSEL = RCC_PLL1VCOWIDE;
  RCC_OscInitStruct.PLL.PLLFRACN = 0;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2
                              |RCC_CLOCKTYPE_D3PCLK1|RCC_CLOCKTYPE_D1PCLK1;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.SYSCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_HCLK_DIV1;
  RCC_ClkInitStruct.APB3CLKDivider = RCC_APB3_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_APB1_DIV1;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_APB2_DIV1;
  RCC_ClkInitStruct.APB4CLKDivider = RCC_APB4_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_1) != HAL_OK)
  {
    Error_Handler();
  }
}

/**
  * @brief SPI4 Initialization Function
  * @param None
  * @retval None
  */
static void MX_SPI4_Init(void)
{

  /* USER CODE BEGIN SPI4_Init 0 */

  /* USER CODE END SPI4_Init 0 */

  /* USER CODE BEGIN SPI4_Init 1 */

  /* USER CODE END SPI4_Init 1 */
  /* SPI4 parameter configuration*/
  hspi4.Instance = SPI4;
  hspi4.Init.Mode = SPI_MODE_MASTER;
  hspi4.Init.Direction = SPI_DIRECTION_2LINES;
  hspi4.Init.DataSize = SPI_DATASIZE_8BIT;
  hspi4.Init.CLKPolarity = SPI_POLARITY_LOW;
  hspi4.Init.CLKPhase = SPI_PHASE_1EDGE;
  hspi4.Init.NSS = SPI_NSS_SOFT;
  hspi4.Init.BaudRatePrescaler = SPI_BAUDRATEPRESCALER_8;
  hspi4.Init.FirstBit = SPI_FIRSTBIT_MSB;
  hspi4.Init.TIMode = SPI_TIMODE_DISABLE;
  hspi4.Init.CRCCalculation = SPI_CRCCALCULATION_DISABLE;
  hspi4.Init.CRCPolynomial = 0x0;
  hspi4.Init.NSSPMode = SPI_NSS_PULSE_ENABLE;
  hspi4.Init.NSSPolarity = SPI_NSS_POLARITY_LOW;
  hspi4.Init.FifoThreshold = SPI_FIFO_THRESHOLD_01DATA;
  hspi4.Init.TxCRCInitializationPattern = SPI_CRC_INITIALIZATION_ALL_ZERO_PATTERN;
  hspi4.Init.RxCRCInitializationPattern = SPI_CRC_INITIALIZATION_ALL_ZERO_PATTERN;
  hspi4.Init.MasterSSIdleness = SPI_MASTER_SS_IDLENESS_00CYCLE;
  hspi4.Init.MasterInterDataIdleness = SPI_MASTER_INTERDATA_IDLENESS_00CYCLE;
  hspi4.Init.MasterReceiverAutoSusp = SPI_MASTER_RX_AUTOSUSP_DISABLE;
  hspi4.Init.MasterKeepIOState = SPI_MASTER_KEEP_IO_STATE_DISABLE;
  hspi4.Init.IOSwap = SPI_IO_SWAP_DISABLE;
  if (HAL_SPI_Init(&hspi4) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN SPI4_Init 2 */

  /* USER CODE END SPI4_Init 2 */

}

/**
  * @brief USART6 Initialization Function
  * @param None
  * @retval None
  */
static void MX_USART6_UART_Init(void)
{

  /* USER CODE BEGIN USART6_Init 0 */

  /* USER CODE END USART6_Init 0 */

  /* USER CODE BEGIN USART6_Init 1 */

  /* USER CODE END USART6_Init 1 */
  huart6.Instance = USART6;
  huart6.Init.BaudRate = UART_BAUD_RATE;
  huart6.Init.WordLength = UART_WORDLENGTH_8B;
  huart6.Init.StopBits = UART_STOPBITS_1;
  huart6.Init.Parity = UART_PARITY_NONE;
  huart6.Init.Mode = UART_MODE_TX_RX;
  huart6.Init.HwFlowCtl = UART_HWCONTROL_NONE;
  huart6.Init.OverSampling = UART_OVERSAMPLING_16;
  huart6.Init.OneBitSampling = UART_ONE_BIT_SAMPLE_DISABLE;
  huart6.Init.ClockPrescaler = UART_PRESCALER_DIV1;
  huart6.AdvancedInit.AdvFeatureInit = UART_ADVFEATURE_NO_INIT;
  if (HAL_UART_Init(&huart6) != HAL_OK)
  {
    Error_Handler();
  }
  if (HAL_UARTEx_SetTxFifoThreshold(&huart6, UART_TXFIFO_THRESHOLD_1_8) != HAL_OK)
  {
    Error_Handler();
  }
  if (HAL_UARTEx_SetRxFifoThreshold(&huart6, UART_RXFIFO_THRESHOLD_1_8) != HAL_OK)
  {
    Error_Handler();
  }
  if (HAL_UARTEx_DisableFifoMode(&huart6) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN USART6_Init 2 */

  /* USER CODE END USART6_Init 2 */

}

/**
  * @brief GPIO Initialization Function
  * @param None
  * @retval None
  */
static void MX_GPIO_Init(void)
{
  GPIO_InitTypeDef GPIO_InitStruct = {0};
  /* USER CODE BEGIN MX_GPIO_Init_1 */

  /* USER CODE END MX_GPIO_Init_1 */

  /* GPIO Ports Clock Enable */
  __HAL_RCC_GPIOE_CLK_ENABLE();
  __HAL_RCC_GPIOC_CLK_ENABLE();
  __HAL_RCC_GPIOH_CLK_ENABLE();
  __HAL_RCC_GPIOG_CLK_ENABLE();

  /*Configure GPIO pin Output Level */
  HAL_GPIO_WritePin(GPIOC, GPIO_PIN_0|GPIO_PIN_3, GPIO_PIN_RESET);

  /*Configure GPIO pins : PC0 PC3 */
  GPIO_InitStruct.Pin = GPIO_PIN_0|GPIO_PIN_3;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOC, &GPIO_InitStruct);

  /*Configure GPIO pin : PC12 */
  GPIO_InitStruct.Pin = GPIO_PIN_12;
  GPIO_InitStruct.Mode = GPIO_MODE_INPUT;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  HAL_GPIO_Init(GPIOC, &GPIO_InitStruct);

  /*AnalogSwitch Config */
  HAL_SYSCFG_AnalogSwitchConfig(SYSCFG_SWITCH_PC3, SYSCFG_SWITCH_PC3_CLOSE);

  /* USER CODE BEGIN MX_GPIO_Init_2 */
  /* IIS3DWB chip-select on PE4 (software NSS). Idle high; driver pulses low
   * per transaction. Set the level BEFORE enabling output to avoid a glitch. */
  HAL_GPIO_WritePin(SENSOR_CS_GPIO_Port, SENSOR_CS_Pin, GPIO_PIN_SET);
  GPIO_InitStruct.Pin   = SENSOR_CS_Pin;
  GPIO_InitStruct.Mode  = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull  = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_HIGH;
  HAL_GPIO_Init(SENSOR_CS_GPIO_Port, &GPIO_InitStruct);

  /* PC_0 (LED_SPI_ACTIVE) + PC_3 (LED_LINK_BAD) push-pull outputs. Idle low
   * so the indicator LEDs are off until the firmware asserts them. */
  HAL_GPIO_WritePin(LED_SPI_ACTIVE_GPIO_Port, LED_SPI_ACTIVE_Pin, GPIO_PIN_RESET);
  HAL_GPIO_WritePin(LED_LINK_BAD_GPIO_Port, LED_LINK_BAD_Pin, GPIO_PIN_RESET);
  GPIO_InitStruct.Pin   = LED_SPI_ACTIVE_Pin | LED_LINK_BAD_Pin;
  GPIO_InitStruct.Mode  = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull  = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOC, &GPIO_InitStruct);

  /* PC_12 — TSSP58038 IR-receiver output. The receiver output is active-low,
   * so keep the line high when disconnected/idle and latch falling edges from
   * short remote-control bursts. */
  GPIO_InitStruct.Pin   = TSSP_TRIGGER_Pin;
  GPIO_InitStruct.Mode  = GPIO_MODE_IT_FALLING;
  GPIO_InitStruct.Pull  = GPIO_PULLUP;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(TSSP_TRIGGER_GPIO_Port, &GPIO_InitStruct);
  __HAL_GPIO_EXTI_CLEAR_IT(TSSP_TRIGGER_Pin);
  HAL_NVIC_SetPriority(EXTI15_10_IRQn, 5, 0);
  HAL_NVIC_EnableIRQ(EXTI15_10_IRQn);
  /* USER CODE END MX_GPIO_Init_2 */
}

/* USER CODE BEGIN 4 */

static void uart_debug_write(const char *msg)
{
#if UART_TEXT_DEBUG_ENABLED
    HAL_UART_Transmit(&huart6, (uint8_t *)msg, (uint16_t)strlen(msg), HAL_MAX_DELAY);
#else
    (void)msg;
#endif
}

static void read_board_uid(void)
{
  uint32_t words[3];
  words[0] = HAL_GetUIDw0();
  words[1] = HAL_GetUIDw1();
  words[2] = HAL_GetUIDw2();
  memcpy(board_uid, words, sizeof(board_uid));
}

static void format_board_uid(char *dst, size_t dst_len)
{
  static const char hex[] = "0123456789ABCDEF";

  if (dst_len < 25u)
  {
    if (dst_len > 0u)
    {
      dst[0] = '\0';
    }
    return;
  }

  for (uint32_t i = 0; i < sizeof(board_uid); i++)
  {
    dst[i * 2u] = hex[(board_uid[i] >> 4) & 0x0Fu];
    dst[i * 2u + 1u] = hex[board_uid[i] & 0x0Fu];
  }
  dst[24] = '\0';
}

void HAL_GPIO_EXTI_Callback(uint16_t GPIO_Pin)
{
  if (GPIO_Pin == TSSP_TRIGGER_Pin && cap_state == CAP_STATE_ARMED)
  {
    tssp_trigger_latched = 1u;
  }
}

/**
  * @brief Non-blocking drain of the UART RX FIFO looking for Pi POL2 pings.
  *        Returns 1 when at least one valid POL2 was processed during this
  *        call, 0 otherwise. Maintains a rolling 4-byte magic window across
  *        invocations so a magic split across two drains is still matched.
  */
static int drain_pi_heartbeat(void)
{
  uint8_t b = 0u;
  int ping_received = 0;
  const uint8_t poll_magic[4] = POLL_FRAME_MAGIC;
  HAL_StatusTypeDef rx_status;

  recover_uart_rx_errors();
  while ((rx_status = HAL_UART_Receive(&huart6, &b, 1u, 0u)) == HAL_OK)
  {
    poll_window[0] = poll_window[1];
    poll_window[1] = poll_window[2];
    poll_window[2] = poll_window[3];
    poll_window[3] = b;

    if (memcmp(poll_window, poll_magic, sizeof(poll_window)) != 0)
    {
      continue;
    }

    uint8_t rest[4] = {0};
    if (HAL_UART_Receive(&huart6, rest, sizeof(rest), POLL_REST_TIMEOUT_MS) != HAL_OK)
    {
      recover_uart_rx_errors();
      memset(poll_window, 0, sizeof(poll_window));
      continue;
    }

    const uint8_t version = rest[0];
    const uint8_t target_slot = rest[1];
    const uint8_t axis_mask = rest[2] & POLL_AXIS_ALL_MASK;
    const uint8_t command = rest[3];
    if (version == POLL_PROTOCOL_VERSION && target_slot == BOARD_SLOT)
    {
      ping_received = 1;
      if (command == POLL_COMMAND_SEND && cap_state == CAP_STATE_READY)
      {
        tx_axis_mask_pending = (axis_mask == 0u) ? POLL_AXIS_ALL_MASK : axis_mask;
        tx_request_pending = 1u;
      }
    }
    /* Either way clear the window so a follow-on byte stream cannot be
     * misread as a magic prefix from the previous frame. */
    memset(poll_window, 0, sizeof(poll_window));
  }
  if (rx_status == HAL_ERROR)
  {
    recover_uart_rx_errors();
  }
  return ping_received;
}

static void service_pi_heartbeat(uint32_t now, uint8_t tssp_high,
                                 uint8_t allow_status_reply)
{
  uint16_t flags = build_status_flags(now, tssp_high);
  update_link_led(flags);

  if (drain_pi_heartbeat())
  {
    now = HAL_GetTick();
    last_pi_ping_ms = now;
    flags = build_status_flags(now, tssp_high);
    update_link_led(flags);

    if (allow_status_reply)
    {
      send_status_frame(flags);
    }
  }
}

/**
  * @brief Read the TSSP58038 trigger line. Returns 1 when the active-low
  *        receiver output is low or a falling edge was latched by EXTI.
  */
static uint8_t read_tssp_pin(void)
{
  if (tssp_trigger_latched)
  {
    return 1u;
  }
  return (HAL_GPIO_ReadPin(TSSP_TRIGGER_GPIO_Port, TSSP_TRIGGER_Pin) == GPIO_PIN_RESET)
           ? 1u : 0u;
}

/**
  * @brief Build the STA1 flags bitmask from the current capture state and
  *        the freshness of the Pi heartbeat watchdog.
  */
static uint16_t build_status_flags(uint32_t now, uint8_t tssp_high)
{
  uint16_t flags = 0u;
  if ((uint32_t)(now - last_pi_ping_ms) <= LINK_HEARTBEAT_TIMEOUT_MS)
  {
    flags |= STATUS_FLAG_LINK_OK;
  }
  if (tssp_high)
  {
    flags |= STATUS_FLAG_TSSP_HIGH;
  }
  if (spi_busy)
  {
    flags |= STATUS_FLAG_SPI_BUSY;
  }
  switch (cap_state)
  {
    case CAP_STATE_ARMED:
      flags |= STATUS_FLAG_TRIGGER_ARMED;
      break;
    case CAP_STATE_CAPTURING:
      flags |= STATUS_FLAG_CAPTURE_IN_PROGRESS;
      flags |= STATUS_FLAG_SENSOR_ACTIVE;
      break;
    case CAP_STATE_READY:
      flags |= STATUS_FLAG_CAPTURE_READY;
      break;
    case CAP_STATE_TRANSMITTING:
      flags |= STATUS_FLAG_TRANSMITTING;
      break;
    case CAP_STATE_COOLDOWN:
      flags |= STATUS_FLAG_COOLDOWN;
      break;
  }
  return flags;
}

/**
  * @brief Emit one STA1 status frame. The Pi parses every STA1 it sees,
  *        regardless of whether it asked for one (POL2-triggered) or it
 *        arrived in response to a status or send command.
  */
static void send_status_frame(uint16_t flags)
{
  status_frame_t s;
  memcpy(s.magic, STATUS_FRAME_MAGIC, 4);
  s.protocol_version    = STATUS_PROTOCOL_VERSION;
  s.board_slot          = BOARD_SLOT;
  s.flags               = flags;
  memcpy(s.board_uid, board_uid, sizeof(s.board_uid));
  s.captures_completed  = captures_completed;
  uart_transmit_chunked((uint8_t *)&s, sizeof(s));
}

/**
  * @brief Drive PC_3 from the LINK_OK flag. Called every main-loop tick so
  *        the LED tracks the heartbeat watchdog independently of the
  *        request/response status cadence. PC_0 is reserved for transfer state only:
  *        off while collecting, blinking for RAW4, solid for FFT4.
  */
static void update_link_led(uint16_t flags)
{
  HAL_GPIO_WritePin(LED_LINK_BAD_GPIO_Port, LED_LINK_BAD_Pin,
                    (flags & STATUS_FLAG_LINK_OK) ? GPIO_PIN_RESET : GPIO_PIN_SET);
}

void app_spi_activity_led_set(uint8_t active)
{
  spi_busy = active ? 1u : 0u;
  update_spi_led_output();
}

static void update_spi_led_output(void)
{
  GPIO_PinState state = GPIO_PIN_RESET;

  if (led_transfer_mode == LED_TRANSFER_FFT_SOLID)
  {
    state = GPIO_PIN_SET;
  }
  else if (led_transfer_mode == LED_TRANSFER_RAW_BLINK)
  {
    state = led_raw_blink_state;
  }

  HAL_GPIO_WritePin(LED_SPI_ACTIVE_GPIO_Port, LED_SPI_ACTIVE_Pin, state);
}

static void set_transfer_led_mode(led_transfer_mode_t mode)
{
  led_transfer_mode = mode;
  led_last_toggle_ms = HAL_GetTick();
  led_raw_blink_state = (mode == LED_TRANSFER_RAW_BLINK)
                          ? GPIO_PIN_SET
                          : GPIO_PIN_RESET;
  update_spi_led_output();
}

static void service_transfer_led(void)
{
  if (led_transfer_mode != LED_TRANSFER_RAW_BLINK)
  {
    return;
  }

  uint32_t now = HAL_GetTick();
  if ((uint32_t)(now - led_last_toggle_ms) >= 150u)
  {
    led_raw_blink_state = (led_raw_blink_state == GPIO_PIN_SET)
                            ? GPIO_PIN_RESET
                            : GPIO_PIN_SET;
    led_last_toggle_ms = now;
    update_spi_led_output();
  }
}

static void led_boot_selftest(void)
{
#if LED_BOOT_SELFTEST_ENABLED
  HAL_GPIO_WritePin(LED_SPI_ACTIVE_GPIO_Port, LED_SPI_ACTIVE_Pin, GPIO_PIN_SET);
  HAL_GPIO_WritePin(LED_LINK_BAD_GPIO_Port, LED_LINK_BAD_Pin, GPIO_PIN_SET);
  HAL_Delay(150u);
  HAL_GPIO_WritePin(LED_SPI_ACTIVE_GPIO_Port, LED_SPI_ACTIVE_Pin, GPIO_PIN_RESET);
  HAL_GPIO_WritePin(LED_LINK_BAD_GPIO_Port, LED_LINK_BAD_Pin, GPIO_PIN_RESET);
  HAL_Delay(150u);
  HAL_GPIO_WritePin(LED_SPI_ACTIVE_GPIO_Port, LED_SPI_ACTIVE_Pin, GPIO_PIN_SET);
  HAL_GPIO_WritePin(LED_LINK_BAD_GPIO_Port, LED_LINK_BAD_Pin, GPIO_PIN_SET);
  HAL_Delay(150u);
  HAL_GPIO_WritePin(LED_SPI_ACTIVE_GPIO_Port, LED_SPI_ACTIVE_Pin, GPIO_PIN_RESET);
  HAL_GPIO_WritePin(LED_LINK_BAD_GPIO_Port, LED_LINK_BAD_Pin, GPIO_PIN_RESET);
#endif
}

static void recover_uart_rx_errors(void)
{
  const uint32_t isr = huart6.Instance->ISR;

  if ((isr & USART_ISR_ORE) != 0u)
  {
    __HAL_UART_CLEAR_OREFLAG(&huart6);
  }
  if ((isr & USART_ISR_FE) != 0u)
  {
    __HAL_UART_CLEAR_FEFLAG(&huart6);
  }
  if ((isr & USART_ISR_NE) != 0u)
  {
    __HAL_UART_CLEAR_NEFLAG(&huart6);
  }
  if ((isr & USART_ISR_PE) != 0u)
  {
    __HAL_UART_CLEAR_PEFLAG(&huart6);
  }
  huart6.ErrorCode = HAL_UART_ERROR_NONE;
  huart6.RxState = HAL_UART_STATE_READY;
}

/**
  * @brief Capture the 3 s raw burst into RAM. Transmission happens later,
  *        only after the Pi grants this BOARD_SLOT the shared bus.
  */
static void run_capture_cycle(void)
{
  capture_raw_burst_xyz();
}

/**
  * @brief Transmit the stored capture after a Pi POL2 SEND grant.
  *        RAW4 frames go first while PC_0 blinks; matching FFT4 frames follow
  *        while PC_0 is solid.
  */
static void transmit_capture_cycle(uint8_t axis_mask)
{
  set_transfer_led_mode(LED_TRANSFER_RAW_BLINK);
  for (uint32_t frame = 0u; frame < CAPTURE_FFT_FRAMES; frame++)
  {
    frame_sequence = frame;
    if (axis_mask_includes(axis_mask, AXIS_X))
    {
      uart_send_raw_frame(raw_capture[frame][AXIS_X], AXIS_X, 2u);
    }
    if (axis_mask_includes(axis_mask, AXIS_Y))
    {
      uart_send_raw_frame(raw_capture[frame][AXIS_Y], AXIS_Y, 2u);
    }
    if (axis_mask_includes(axis_mask, AXIS_Z))
    {
      uart_send_raw_frame(raw_capture[frame][AXIS_Z], AXIS_Z, 2u);
    }
  }

  set_transfer_led_mode(LED_TRANSFER_IDLE);
  for (uint32_t frame = 0u; frame < CAPTURE_FFT_FRAMES; frame++)
  {
    frame_sequence = frame;

    if (axis_mask_includes(axis_mask, AXIS_X))
    {
      load_axis_samples_from_raw(frame, AXIS_X);
      process_and_send_axis(samples, AXIS_X, 2u);
    }

    if (axis_mask_includes(axis_mask, AXIS_Y))
    {
      load_axis_samples_from_raw(frame, AXIS_Y);
      process_and_send_axis(samples, AXIS_Y, 2u);
    }

    if (axis_mask_includes(axis_mask, AXIS_Z))
    {
      load_axis_samples_from_raw(frame, AXIS_Z);
      process_and_send_axis(samples, AXIS_Z, 2u);
    }
  }
}

/**
  * @brief Capture all full FFT windows that fit in the 3 s trigger period.
  *        The 6-byte burst already pulls X, Y, Z atomically (BDU=1), so Y and
  *        Z come "for free" — we demultiplex into the raw_capture buffer.
  *        Polls STATUS_REG.XLDA to pace the loop to the sensor's 26.667 kHz ODR.
  */
static void capture_raw_burst_xyz(void)
{
  int16_t raw[3];

  for (uint32_t frame = 0u; frame < CAPTURE_FFT_FRAMES; frame++)
  {
    for (uint32_t n = 0; n < FFT_SIZE; n++)
    {
      uint32_t last_notice = HAL_GetTick();
      while (!iis3dwb_data_ready(&g_sensor))
      {
        uint32_t now = HAL_GetTick();
        service_pi_heartbeat(now, read_tssp_pin(), 0u);
        if ((now - last_notice) >= 1000u)
        {
          uart_debug_write("Sensor data_ready timeout\r\n");
          last_notice = now;
        }
      }

      if (iis3dwb_read_accel_raw(&g_sensor, raw) != HAL_OK)
      {
        uart_debug_write("Sensor read FAIL\r\n");
        APP_FATAL(APP_ERROR_IIS3DWB_SAMPLE_READ);
      }
      raw_capture[frame][AXIS_X][n] = raw[0];
      raw_capture[frame][AXIS_Y][n] = raw[1];
      raw_capture[frame][AXIS_Z][n] = raw[2];
    }
  }
}

static void load_axis_samples_from_raw(uint32_t frame_index, uint8_t axis)
{
  const float s = g_sensor.sensitivity_g_per_lsb;
  const int16_t *src = raw_capture[frame_index][axis];

  for (uint32_t n = 0u; n < FFT_SIZE; n++)
  {
    samples[n] = (float)src[n] * s;
  }
}

/**
  * @brief Run the FFT pipeline on one axis buffer and send the result.
  *        fft_processor_run needs a writable input buffer (DC-removal and
  *        windowing are done in place); we copy into fft_work to keep the
  *        original sample buffer intact in case future code wants it.
  *        Actually we pass src directly since the samples_* buffers are
  *        regenerated every frame — the in-place mutation is harmless.
  */
static void process_and_send_axis(const float *src, uint8_t axis, uint8_t fs_g)
{
  fft_processor_run(&g_fft, (float *)src, fft_work, mag);
  set_transfer_led_mode(LED_TRANSFER_FFT_SOLID);
  uart_send_fft_frame(axis, fs_g);
}

/**
  * @brief Convert float32 to IEEE-754 binary16 bits for the UART payload.
  *        The Pi expands these back to float32 after decoding. This keeps the
  *        full 1024-point FFT bin count while cutting the serial payload in
  *        half compared with float32 magnitudes.
  */
static uint16_t float32_to_float16_bits(float value)
{
  union
  {
    float f;
    uint32_t u;
  } in = { .f = value };

  const uint32_t sign = (in.u >> 16) & 0x8000u;
  uint32_t mantissa = in.u & 0x007FFFFFu;
  int32_t exponent = (int32_t)((in.u >> 23) & 0xFFu) - 127 + 15;

  if (exponent <= 0)
  {
    if (exponent < -10)
    {
      return (uint16_t)sign;
    }

    mantissa = (mantissa | 0x00800000u) >> (uint32_t)(1 - exponent);
    return (uint16_t)(sign | ((mantissa + 0x00001000u) >> 13));
  }

  if (exponent >= 31)
  {
    if ((in.u & 0x7FFFFFFFu) >= 0x7F800000u)
    {
      if (mantissa == 0u)
      {
        return (uint16_t)(sign | 0x7C00u);
      }
      return (uint16_t)(sign | 0x7C00u | (mantissa >> 13) | 0x0001u);
    }
    return (uint16_t)(sign | 0x7C00u);
  }

  mantissa += 0x00001000u;
  if ((mantissa & 0x00800000u) != 0u)
  {
    mantissa = 0u;
    exponent++;
    if (exponent >= 31)
    {
      return (uint16_t)(sign | 0x7C00u);
    }
  }

  return (uint16_t)(sign | ((uint32_t)exponent << 10) | (mantissa >> 13));
}

static uint32_t fnv1a32_update(uint32_t checksum, const uint8_t *data, size_t length)
{
  for (size_t i = 0u; i < length; i++)
  {
    checksum ^= (uint32_t)data[i];
    checksum *= RAW_FNV1A_PRIME;
  }
  return checksum;
}

/**
  * @brief Transmit a binary block in modest bursts.
  *        The Pi/RS485 path can drop bytes if long UART bursts outrun the
  *        receiver. Small gaps between conservative chunks
  *        give the receiver side time to drain without changing the frame
  *        format.
  */
static void uart_transmit_chunked(const uint8_t *data, size_t length)
{
  while (length > 0u)
  {
    const size_t chunk = (length > UART_TX_CHUNK_BYTES)
                           ? UART_TX_CHUNK_BYTES
                           : length;
    HAL_UART_Transmit(&huart6, (uint8_t *)data, (uint16_t)chunk, HAL_MAX_DELAY);
    data += chunk;
    length -= chunk;
    service_transfer_led();
    service_pi_heartbeat(HAL_GetTick(), read_tssp_pin(), 0u);

#if UART_TX_CHUNK_GAP_MS > 0u
    if (length > 0u)
    {
      HAL_Delay(UART_TX_CHUNK_GAP_MS);
    }
#endif
  }
}

/**
  * @brief Send one binary RAW4 frame (header + int16 sample payload + trailer).
  *        The trailer carries a payload-only FNV-1a checksum so the Pi can
  *        reject corrupted raw bytes before using them for validation.
  */
static void uart_send_raw_frame(const int16_t *src, uint8_t axis, uint8_t fs_g)
{
  raw_frame_header_t hdr;
  raw_frame_trailer_t trailer;
  const uint32_t payload_bytes = FFT_SIZE * RAW_BYTES_PER_SAMPLE;

  memcpy(hdr.magic, RAW_FRAME_MAGIC, 4);
  hdr.protocol_version = RAW_PROTOCOL_VERSION;
  hdr.board_slot      = BOARD_SLOT;
  hdr.board_count     = EXPECTED_BOARD_COUNT;
  hdr.axis            = axis;
  hdr.sample_count    = FFT_SIZE;
  hdr.payload_bytes   = payload_bytes;
  hdr.sample_rate_hz  = IIS3DWB_SAMPLE_RATE_HZ;
  hdr.sequence        = frame_sequence;
  memcpy(hdr.board_uid, board_uid, sizeof(hdr.board_uid));
  hdr.fs_g            = fs_g;
  memset(hdr.reserved, 0, sizeof(hdr.reserved));

  memcpy(trailer.magic, RAW_TRAILER_MAGIC, 4);
  trailer.sequence = hdr.sequence;
  trailer.payload_checksum = fnv1a32_update(
      RAW_FNV1A_OFFSET,
      (const uint8_t *)src,
      payload_bytes);

  uart_transmit_chunked((uint8_t *)&hdr, sizeof(hdr));
  uart_transmit_chunked((const uint8_t *)src, payload_bytes);
  uart_transmit_chunked((uint8_t *)&trailer, sizeof(trailer));
}

/**
  * @brief Send one binary FFT frame (header + magnitude array) over USART6.
  *        Blocking polling send — simple and keeps mag[] valid across calls.
  *        Switch to HAL_UART_Transmit_DMA later if overlapping with the next
  *        FFT is needed (see the zero-gap streaming plan).
  */
static void uart_send_fft_frame(uint8_t axis, uint8_t fs_g)
{
  fft_frame_header_t hdr;
  fft_frame_trailer_t trailer;
  memcpy(hdr.magic, FFT_FRAME_MAGIC, 4);
  hdr.protocol_version = FFT_PROTOCOL_VERSION;
  hdr.board_slot      = BOARD_SLOT;
  hdr.board_count     = EXPECTED_BOARD_COUNT;
  hdr.axis            = axis;
  hdr.fft_size       = FFT_SIZE;
  hdr.bins           = FFT_BINS;
  hdr.sample_rate_hz = IIS3DWB_SAMPLE_RATE_HZ;
  hdr.sequence       = frame_sequence;
  memcpy(hdr.board_uid, board_uid, sizeof(hdr.board_uid));
  hdr.fs_g           = fs_g;
  memset(hdr.reserved, 0, sizeof(hdr.reserved));
  memcpy(trailer.magic, FFT_TRAILER_MAGIC, 4);
  trailer.sequence = hdr.sequence;

  for (uint32_t i = 0u; i < FFT_BINS; i++)
  {
    mag_wire[i] = float32_to_float16_bits(mag[i]);
  }

  uart_transmit_chunked((uint8_t *)&hdr, sizeof(hdr));
  uart_transmit_chunked((uint8_t *)mag_wire, sizeof(mag_wire));
  uart_transmit_chunked((uint8_t *)&trailer, sizeof(trailer));
}

static uint8_t axis_mask_includes(uint8_t mask, uint8_t axis)
{
  switch (axis)
  {
    case AXIS_X:
      return (mask & POLL_AXIS_X_MASK) ? 1u : 0u;
    case AXIS_Y:
      return (mask & POLL_AXIS_Y_MASK) ? 1u : 0u;
    case AXIS_Z:
      return (mask & POLL_AXIS_Z_MASK) ? 1u : 0u;
    default:
      return 0u;
  }
}

/* USER CODE END 4 */

 /* MPU Configuration */

void MPU_Config(void)
{
  MPU_Region_InitTypeDef MPU_InitStruct = {0};

  /* Disables the MPU */
  HAL_MPU_Disable();

  /** Initializes and configures the Region and the memory to be protected
  */
  MPU_InitStruct.Enable = MPU_REGION_ENABLE;
  MPU_InitStruct.Number = MPU_REGION_NUMBER0;
  MPU_InitStruct.BaseAddress = 0x0;
  MPU_InitStruct.Size = MPU_REGION_SIZE_4GB;
  MPU_InitStruct.SubRegionDisable = 0x87;
  MPU_InitStruct.TypeExtField = MPU_TEX_LEVEL0;
  MPU_InitStruct.AccessPermission = MPU_REGION_NO_ACCESS;
  MPU_InitStruct.DisableExec = MPU_INSTRUCTION_ACCESS_DISABLE;
  MPU_InitStruct.IsShareable = MPU_ACCESS_SHAREABLE;
  MPU_InitStruct.IsCacheable = MPU_ACCESS_NOT_CACHEABLE;
  MPU_InitStruct.IsBufferable = MPU_ACCESS_NOT_BUFFERABLE;

  HAL_MPU_ConfigRegion(&MPU_InitStruct);
  /* Enables the MPU */
  HAL_MPU_Enable(MPU_PRIVILEGED_DEFAULT);

}

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  __HAL_RCC_GPIOC_CLK_ENABLE();
  __HAL_RCC_SYSCFG_CLK_ENABLE();
  HAL_SYSCFG_AnalogSwitchConfig(SYSCFG_SWITCH_PC3, SYSCFG_SWITCH_PC3_CLOSE);

  GPIO_InitTypeDef GPIO_InitStruct = {0};
  GPIO_InitStruct.Pin = LED_SPI_ACTIVE_Pin | LED_LINK_BAD_Pin;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOC, &GPIO_InitStruct);

  HAL_GPIO_WritePin(LED_LINK_BAD_GPIO_Port, LED_LINK_BAD_Pin, GPIO_PIN_SET);
  HAL_GPIO_WritePin(LED_SPI_ACTIVE_GPIO_Port, LED_SPI_ACTIVE_Pin, GPIO_PIN_RESET);
  while (1)
  {
    const uint8_t blink_count = (app_error_code == 0u)
                                  ? APP_ERROR_UNKNOWN
                                  : app_error_code;
    for (uint8_t i = 0u; i < blink_count; i++)
    {
      HAL_GPIO_WritePin(LED_SPI_ACTIVE_GPIO_Port, LED_SPI_ACTIVE_Pin, GPIO_PIN_SET);
      HAL_Delay(150u);
      HAL_GPIO_WritePin(LED_SPI_ACTIVE_GPIO_Port, LED_SPI_ACTIVE_Pin, GPIO_PIN_RESET);
      HAL_Delay(150u);
    }
    HAL_Delay(1200u);

    if (app_error_code == APP_ERROR_IIS3DWB_WHOAMI_VALUE)
    {
      for (int8_t bit = 7; bit >= 0; bit--)
      {
        HAL_GPIO_WritePin(LED_SPI_ACTIVE_GPIO_Port, LED_SPI_ACTIVE_Pin, GPIO_PIN_SET);
        HAL_Delay((app_error_detail & (1u << (uint8_t)bit)) ? 600u : 150u);
        HAL_GPIO_WritePin(LED_SPI_ACTIVE_GPIO_Port, LED_SPI_ACTIVE_Pin, GPIO_PIN_RESET);
        HAL_Delay(300u);
      }
      HAL_Delay(1800u);
    }
  }
  /* USER CODE END Error_Handler_Debug */
}
#ifdef USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
