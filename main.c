/*
 * MAX30102 Heart Rate & SpO2 Test - ESP-IDF (C thuan)
 * - Tu viet driver I2C cho MAX30102
 * - Thuat toan SpO2/BPM moi, hieu qua cao (loc DC)
 * - Ghi du lieu ra SD card (SPI) dang CSV (Toc do 4MHz)
 * - Dung GPTIMER (ngat phan cung that) thay cho delay
 */

#include <stdio.h>
#include <string.h>
#include <math.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/i2c.h"
#include "driver/spi_common.h"
#include "driver/gptimer.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "esp_vfs_fat.h"
#include "sdmmc_cmd.h"
#include "driver/sdspi_host.h"

static const char *TAG = "MAX30102";

// ====================== CAU HINH CHAN ======================
#define I2C_PORT        I2C_NUM_0
#define I2C_SDA         21
#define I2C_SCL         22
#define I2C_FREQ_HZ     400000

#define SD_MOSI         23
#define SD_MISO         19
#define SD_SCK          18
#define SD_CS           5
#define MOUNT_POINT     "/sdcard"

// ====================== THANH GHI MAX30102 ======================
#define MAX30102_ADDR           0x57

#define REG_FIFO_WR_PTR         0x04
#define REG_OVF_COUNTER         0x05
#define REG_FIFO_RD_PTR         0x06
#define REG_FIFO_DATA           0x07
#define REG_FIFO_CONFIG         0x08
#define REG_MODE_CONFIG         0x09
#define REG_SPO2_CONFIG         0x0A
#define REG_LED1_PA             0x0C
#define REG_LED2_PA             0x0D
#define REG_PART_ID             0xFF

// ====================== BIEN TOAN CUC ======================
static volatile bool sample_ready = false;
static volatile bool measurement_done = false;
static int  sample_count = 0;
static int64_t start_time_us = 0;
static gptimer_handle_t gptimer = NULL;

static FILE *csv_file = NULL;
static sdmmc_card_t *sd_card = NULL;

// ==========================================================
// ===== THUAT TOAN XU LY TIN HIEU (BPM + SpO2) ============
// ==========================================================

// --- Cau hinh ---
#define BPM_AVG_SIZE           4         // trung binh 4 nhip cho muot
#define DC_ALPHA               0.995f    // he so loc DC (rat cham, giu nguyen song nhip tim)
#define BEAT_THRESHOLD         500       // nguong AC toi thieu de coi la nhip that
#define BEAT_MIN_INTERVAL_US   400000    // 150 BPM toi da (400ms)
#define BEAT_MAX_INTERVAL_US   2000000   // 30 BPM toi thieu
#define REFRACTORY_SAMPLES     50        // khong phat hien nhip moi trong 50 mau (500ms) sau nhip truoc

// Bo loc trung binh truot 5 mau cho tin hieu AC (loai nhieu nho)
#define AC_SMOOTH_SIZE         5
static float ac_smooth_buf[AC_SMOOTH_SIZE] = {0};
static int   ac_smooth_idx = 0;
static bool  ac_smooth_full = false;

// --- Bien trang thai ---
static float ir_dc = 0, red_dc = 0;              // thanh phan DC (nen)
static bool  dc_initialized = false;
static float prev_ir_smooth = 0, prev2_ir_smooth = 0;  // 2 mau AC da lam muot truoc do
static int   samples_since_beat = 0;              // dem mau tu nhip cuoi (refractory)

// BPM
static int64_t last_beat_us = 0;
static float   bpm_buf[BPM_AVG_SIZE] = {0};
static int     bpm_idx = 0, bpm_count = 0;
static int     current_bpm = 0;

// SpO2 - theo doi min/max trong moi chu ky nhip
static float ir_beat_max, ir_beat_min;
static float red_beat_max, red_beat_min;
static int   current_spo2 = 0;

// --- Ham tinh trung binh truot (lam muot AC) ---
static float smooth_ac(float new_val) {
    ac_smooth_buf[ac_smooth_idx] = new_val;
    ac_smooth_idx = (ac_smooth_idx + 1) % AC_SMOOTH_SIZE;
    if (!ac_smooth_full && ac_smooth_idx == 0) ac_smooth_full = true;
    int count = ac_smooth_full ? AC_SMOOTH_SIZE : ac_smooth_idx;
    if (count == 0) return new_val;
    float sum = 0;
    for (int i = 0; i < count; i++) sum += ac_smooth_buf[i];
    return sum / count;
}

// --- Ham xu ly 1 mau (goi moi lan doc FIFO) ---
static void process_sample(uint32_t ir, uint32_t red) {
    // Khoi tao DC bang gia tri mau dau tien
    if (!dc_initialized) {
        ir_dc = (float)ir;
        red_dc = (float)red;
        ir_beat_max = (float)ir;  ir_beat_min = (float)ir;
        red_beat_max = (float)red; red_beat_min = (float)red;
        dc_initialized = true;
        return;
    }

    // Neu ngon tay vua dat xuong (IR nhay lon), cap nhat DC ngay
    if (fabsf((float)ir - ir_dc) > ir_dc * 0.3f) {
        ir_dc = (float)ir;
        red_dc = (float)red;
        ir_beat_max = (float)ir;  ir_beat_min = (float)ir;
        red_beat_max = (float)red; red_beat_min = (float)red;
    }

    // Cap nhat DC (bo loc rat cham, giu lai dao dong nhip tim)
    ir_dc = ir_dc * DC_ALPHA + (float)ir * (1.0f - DC_ALPHA);
    red_dc = red_dc * DC_ALPHA + (float)red * (1.0f - DC_ALPHA);

    // Thanh phan AC = gia tri thuc - DC
    float ir_ac_raw = (float)ir - ir_dc;

    // Lam muot AC bang trung binh truot 5 mau (loai nhieu nho)
    float ir_ac = smooth_ac(ir_ac_raw);

    // Theo doi min/max trong chu ky hien tai (de tinh SpO2)
    if ((float)ir > ir_beat_max) ir_beat_max = (float)ir;
    if ((float)ir < ir_beat_min) ir_beat_min = (float)ir;
    if ((float)red > red_beat_max) red_beat_max = (float)red;
    if ((float)red < red_beat_min) red_beat_min = (float)red;

    samples_since_beat++;

    // Tim dinh: mau truoc cao hon ca 2 ben, vuot nguong, VA qua thoi gian tro
    bool is_peak = (prev_ir_smooth > prev2_ir_smooth) &&
                   (prev_ir_smooth > ir_ac) &&
                   (prev_ir_smooth > BEAT_THRESHOLD) &&
                   (samples_since_beat > REFRACTORY_SAMPLES);

    if (is_peak) {
        samples_since_beat = 0;
        int64_t now = esp_timer_get_time();
        if (last_beat_us > 0) {
            int64_t interval = now - last_beat_us;
            if (interval > BEAT_MIN_INTERVAL_US && interval < BEAT_MAX_INTERVAL_US) {
                // === TINH BPM ===
                float bpm = 60000000.0f / (float)interval;
                bpm_buf[bpm_idx] = bpm;
                bpm_idx = (bpm_idx + 1) % BPM_AVG_SIZE;
                if (bpm_count < BPM_AVG_SIZE) bpm_count++;
                float sum = 0;
                for (int i = 0; i < bpm_count; i++) sum += bpm_buf[i];
                current_bpm = (int)(sum / bpm_count);

                // === TINH SpO2 (phuong phap AC/DC) ===
                float ir_ac_amp = ir_beat_max - ir_beat_min;
                float red_ac_amp = red_beat_max - red_beat_min;
                if (ir_ac_amp > 100 && ir_dc > 1000 && red_dc > 1000) {
                    float R = (red_ac_amp / red_dc) / (ir_ac_amp / ir_dc);
                    int spo2 = (int)(110.0f - 25.0f * R);
                    if (spo2 > 100) spo2 = 100;
                    if (spo2 < 70) spo2 = 70;
                    current_spo2 = spo2;
                }

                // Reset min/max cho chu ky nhip tiep theo
                ir_beat_max = (float)ir;  ir_beat_min = (float)ir;
                red_beat_max = (float)red; red_beat_min = (float)red;
            }
        }
        last_beat_us = now;
    }

    // Dich cua so 3 mau (dung tin hieu da lam muot)
    prev2_ir_smooth = prev_ir_smooth;
    prev_ir_smooth = ir_ac;
}

// ====================== HAM I2C CO BAN ======================
static esp_err_t max30102_write_reg(uint8_t reg, uint8_t value) {
    uint8_t buf[2] = { reg, value };
    return i2c_master_write_to_device(I2C_PORT, MAX30102_ADDR, buf, 2,
                                      1000 / portTICK_PERIOD_MS);
}

static esp_err_t max30102_read_regs(uint8_t reg, uint8_t *data, size_t len) {
    return i2c_master_write_read_device(I2C_PORT, MAX30102_ADDR,
                                        &reg, 1, data, len,
                                        1000 / portTICK_PERIOD_MS);
}

// ====================== KHOI TAO I2C ======================
static esp_err_t i2c_init(void) {
    i2c_config_t conf = {
        .mode = I2C_MODE_MASTER,
        .sda_io_num = I2C_SDA,
        .scl_io_num = I2C_SCL,
        .sda_pullup_en = GPIO_PULLUP_ENABLE,
        .scl_pullup_en = GPIO_PULLUP_ENABLE,
        .master.clk_speed = I2C_FREQ_HZ,
    };
    esp_err_t err = i2c_param_config(I2C_PORT, &conf);
    if (err != ESP_OK) return err;
    return i2c_driver_install(I2C_PORT, conf.mode, 0, 0, 0);
}

// ====================== KHOI TAO MAX30102 ======================
static esp_err_t max30102_init(void) {
    uint8_t part_id = 0;
    if (max30102_read_regs(REG_PART_ID, &part_id, 1) != ESP_OK) {
        ESP_LOGE(TAG, "Khong doc duoc Part ID (loi I2C)");
        return ESP_FAIL;
    }
    ESP_LOGI(TAG, "Part ID = 0x%02X (mong doi 0x15)", part_id);

    max30102_write_reg(REG_MODE_CONFIG, 0x40);
    vTaskDelay(100 / portTICK_PERIOD_MS);

    max30102_write_reg(REG_FIFO_WR_PTR, 0x00);
    max30102_write_reg(REG_OVF_COUNTER, 0x00);
    max30102_write_reg(REG_FIFO_RD_PTR, 0x00);

    max30102_write_reg(REG_FIFO_CONFIG, 0x10);   // avg=1 (khong trung binh), rollover on
    max30102_write_reg(REG_MODE_CONFIG, 0x03);   // SpO2 mode
    max30102_write_reg(REG_SPO2_CONFIG, 0x27);   // 4096nA, 100Hz, 411us
    max30102_write_reg(REG_LED1_PA, 0x24);       // Red LED
    max30102_write_reg(REG_LED2_PA, 0x24);       // IR LED

    ESP_LOGI(TAG, "MAX30102 da cau hinh xong");
    return ESP_OK;
}

static esp_err_t max30102_read_fifo(uint32_t *red, uint32_t *ir) {
    uint8_t data[6];
    esp_err_t err = max30102_read_regs(REG_FIFO_DATA, data, 6);
    if (err != ESP_OK) return err;
    *red = (((uint32_t)data[0] << 16) | ((uint32_t)data[1] << 8) | data[2]) & 0x03FFFF;
    *ir  = (((uint32_t)data[3] << 16) | ((uint32_t)data[4] << 8) | data[5]) & 0x03FFFF;
    return ESP_OK;
}

// ====================== KHOI TAO SD CARD ======================
static esp_err_t sd_init(void) {
    esp_err_t ret;
    esp_vfs_fat_sdmmc_mount_config_t mount_config = {
        .format_if_mount_failed = false,
        .max_files = 5,
        .allocation_unit_size = 16 * 1024
    };

    sdmmc_host_t host = SDSPI_HOST_DEFAULT();
    // GIAM TOC DO XUONG 4MHz DE CHONG NHIEU (Tranh loi 0x109)
    host.max_freq_khz = 4000; 

    spi_bus_config_t bus_cfg = {
        .mosi_io_num = SD_MOSI,
        .miso_io_num = SD_MISO,
        .sclk_io_num = SD_SCK,
        .quadwp_io_num = -1,
        .quadhd_io_num = -1,
        .max_transfer_sz = 4000,
    };
    ret = spi_bus_initialize(host.slot, &bus_cfg, SPI_DMA_CH_AUTO);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Loi khoi tao SPI bus");
        return ret;
    }

    sdspi_device_config_t slot_config = SDSPI_DEVICE_CONFIG_DEFAULT();
    slot_config.gpio_cs = SD_CS;
    slot_config.host_id = host.slot;

    ret = esp_vfs_fat_sdspi_mount(MOUNT_POINT, &host, &slot_config,
                                  &mount_config, &sd_card);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Khong mount duoc SD card (%s)", esp_err_to_name(ret));
        return ret;
    }
    ESP_LOGI(TAG, "SD card da mount tai %s", MOUNT_POINT);
    return ESP_OK;
}

// ====================== DOC LAI FILE CSV -> IN RA SERIAL ======================
static void dump_csv_to_serial(void) {
    FILE *f = fopen(MOUNT_POINT "/max30102_test_1.csv", "r");
    if (!f) {
        printf("<<<CSV_ERROR>>>\n");
        return;
    }
    printf("<<<CSV_START>>>\n");

    char line[256];
    while (fgets(line, sizeof(line), f) != NULL) {
        printf("%s", line);      
    }
    fclose(f);

    printf("<<<CSV_END>>>\n");    
    fflush(stdout);
}

// ===== ISR CALLBACK cua GPTIMER (chay TRONG ngat phan cung) =====
static bool IRAM_ATTR on_gptimer_alarm(gptimer_handle_t timer,
                                       const gptimer_alarm_event_data_t *edata,
                                       void *user_ctx) {
    sample_ready = true;
    return false;
}

// ====================== KIEM TRA FIFO CO MAU MOI ======================
static int max30102_fifo_available(void) {
    uint8_t wr_ptr = 0, rd_ptr = 0;
    max30102_read_regs(REG_FIFO_WR_PTR, &wr_ptr, 1);
    max30102_read_regs(REG_FIFO_RD_PTR, &rd_ptr, 1);
    int count = (int)wr_ptr - (int)rd_ptr;
    if (count < 0) count += 32;
    return count;
}

// ====================== XU LY 1 MAU ======================
static void do_one_sample(void) {
    // Chi doc khi FIFO co mau moi, tranh doc trung du lieu cu
    if (max30102_fifo_available() == 0) {
        return;
    }

    uint32_t red = 0, ir = 0;
    if (max30102_read_fifo(&red, &ir) != ESP_OK) {
        return;
    }

    int valid = (ir > 50000) ? 1 : 0;

    if (valid) {
        // Goi ham xu ly tin hieu moi (tinh ca BPM va SpO2)
        process_sample(ir, red);
    } else {
        // Bo ngon tay ra -> reset tat ca
        current_bpm = 0;
        current_spo2 = 0;
        last_beat_us = 0;
        bpm_count = 0;
        dc_initialized = false;
    }

    int64_t now_us = esp_timer_get_time();
    unsigned long t_ms = (unsigned long)((now_us - start_time_us) / 1000);
    sample_count++;

    // Ghi CSV vao the SD thay vi in truc tiep ra Serial
    if (csv_file) {
        fprintf(csv_file, "%lu,%u,%u,%d,%d,%d\n",
                t_ms, (unsigned)ir, (unsigned)red, valid, current_bpm, current_spo2);
        if (sample_count % 10 == 0) fflush(csv_file);
    }

    // In log theo doi tren Serial
    if (sample_count % 10 == 0) {
        ESP_LOGI(TAG, "Sample %d | IR=%u | BPM=%d | SpO2=%d%% | Valid=%d",
                 sample_count, (unsigned)ir, current_bpm, current_spo2, valid);
    }

    // Dung lai sau 500 mau (~5 giay)
    if (sample_count >= 500) {
        ESP_LOGI(TAG, "=== Do xong! Tong %d mau. Da luu /sdcard/max30102_test_1.csv ===", sample_count);
        if (csv_file) {
            fclose(csv_file);
            csv_file = NULL;
        }
        measurement_done = true;
    }
}

// ====================== CAU HINH GPTIMER ======================
static void gptimer_setup(void) {
    gptimer_config_t timer_config = {
        .clk_src = GPTIMER_CLK_SRC_DEFAULT,
        .direction = GPTIMER_COUNT_UP,
        .resolution_hz = 1000000,
    };
    ESP_ERROR_CHECK(gptimer_new_timer(&timer_config, &gptimer));

    gptimer_event_callbacks_t cbs = {
        .on_alarm = on_gptimer_alarm,
    };
    ESP_ERROR_CHECK(gptimer_register_event_callbacks(gptimer, &cbs, NULL));
    ESP_ERROR_CHECK(gptimer_enable(gptimer));

    gptimer_alarm_config_t alarm_config = {
        .alarm_count = 10000,
        .reload_count = 0,
        .flags.auto_reload_on_alarm = true,
    };
    ESP_ERROR_CHECK(gptimer_set_alarm_action(gptimer, &alarm_config));
    ESP_ERROR_CHECK(gptimer_start(gptimer));
    ESP_LOGI(TAG, "GPTIMER da chay (ngat moi 10ms)");
}

// ====================== HAM CHINH ======================
void app_main(void) {
    ESP_LOGI(TAG, "========================================");
    ESP_LOGI(TAG, "  MAX30102 (ESP-IDF + GPTIMER + BPM)");
    ESP_LOGI(TAG, "  Thuat toan nang cao + Ghi the SD");
    ESP_LOGI(TAG, "========================================");

    if (i2c_init() != ESP_OK) {
        ESP_LOGE(TAG, "Loi I2C, dung lai.");
        return;
    }
    ESP_LOGI(TAG, "[1/3] I2C OK");

    if (max30102_init() != ESP_OK) {
        ESP_LOGE(TAG, "Loi MAX30102, dung lai.");
        return;
    }
    ESP_LOGI(TAG, "[2/3] MAX30102 OK");

    if (sd_init() != ESP_OK) {
        ESP_LOGE(TAG, "Loi SD card, dung lai.");
        return;
    }
    ESP_LOGI(TAG, "[3/3] SD card OK");

    // ============================================================
    // CHON CHE DO: doi nguoi dung go phim tren Serial
    //   'D' = chi DOC file cu tren the SD gui ra (khong do, khong dat tay)
    //   'M' = DO MOI (can dat ngon tay)
    // ============================================================
    ESP_LOGI(TAG, "========================================");
    ESP_LOGI(TAG, "  CHON CHE DO (go phim roi Enter):");
    ESP_LOGI(TAG, "    D = Doc lai file cu tren the SD");
    ESP_LOGI(TAG, "    M = Do moi (dat ngon tay len cam bien)");
    ESP_LOGI(TAG, "========================================");
    ESP_LOGI(TAG, "Cho phim... (mac dinh sau 10s se DO MOI)");

    char mode = 'M';   // mac dinh do moi
    int waited = 0;
    while (waited < 10000) {   // cho toi da 10 giay
        int c = fgetc(stdin);
        if (c == 'D' || c == 'd') { mode = 'D'; break; }
        if (c == 'M' || c == 'm') { mode = 'M'; break; }
        vTaskDelay(50 / portTICK_PERIOD_MS);
        waited += 50;
    }

    // ============================================================
    // CHE DO D: chi doc file cu tren the SD, gui ra Serial
    // ============================================================
    if (mode == 'D') {
        ESP_LOGI(TAG, ">>> CHE DO DOC FILE CU <<<");
        vTaskDelay(500 / portTICK_PERIOD_MS);
        dump_csv_to_serial();   // doc file tren the, gui Serial

        if (sd_card != NULL) {
            esp_vfs_fat_sdcard_unmount(MOUNT_POINT, sd_card);
            ESP_LOGI(TAG, "Da unmount SD card an toan.");
        }
        ESP_LOGI(TAG, "Hoan thanh (doc file cu).");
        return;   // xong, khong do
    }

    // ============================================================
    // CHE DO M: do moi (tao file moi, ghi de file cu)
    // ============================================================
    ESP_LOGI(TAG, ">>> CHE DO DO MOI <<<");

    // Mo the nho de ghi file (ghi de file cu)
    csv_file = fopen(MOUNT_POINT "/max30102_test_1.csv", "w");
    if (!csv_file) {
        ESP_LOGE(TAG, "Khong tao duoc file CSV");
        return;
    }
    fprintf(csv_file, "Time_ms,IR_Value,Red_Value,Valid,HR_bpm,SpO2_percent\n");
    fflush(csv_file);

    ESP_LOGI(TAG, "Dat ngon tay len cam bien! (Se bat dau sau 2s)");
    vTaskDelay(2000 / portTICK_PERIOD_MS);

    start_time_us = esp_timer_get_time();
    gptimer_setup();

    while (1) {
        if (measurement_done) {
            gptimer_stop(gptimer);
            gptimer_disable(gptimer);
            gptimer_del_timer(gptimer);
            
            ESP_LOGI(TAG, "Dang gui file CSV ra Serial...");
            vTaskDelay(500 / portTICK_PERIOD_MS);  
            dump_csv_to_serial();

            // UNMOUNT THE NHO AN TOAN TRUOC KHI KET THUC
            if (sd_card != NULL) {
                esp_vfs_fat_sdcard_unmount(MOUNT_POINT, sd_card);
                ESP_LOGI(TAG, "Da unmount SD card an toan.");
            }

            ESP_LOGI(TAG, "Hoan thanh.");
            break;
        }
        if (sample_ready) {
            sample_ready = false;
            do_one_sample();
        }
        vTaskDelay(1 / portTICK_PERIOD_MS);
    }
}