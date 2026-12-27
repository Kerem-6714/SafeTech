/*
 * SafeTech Edge OS v3.0 — Endustriyel Deneyap Kart Kamera + IMU + FreeRTOS Akustik Motoru
 * Donanim: Deneyap Kart (ESP32-WROVER-E Dual-Core, 8MB PSRAM) + Deneyap Kamera (OV2640)
 *          + Buzzer (D12) + Dahili 6-Eksen IMU (LSM6DSM) + Dahili GPKEY (BOOT)
 *
 * v3.0 Yenilikleri:
 *  - Ses/Buzzer surucusu ayri bir FreeRTOS gorevine (Core 0, 2ms periyot) alindi!
 *    Kamera JPEG seri aktarimi (90ms+) sirasinda bile ses ritmi ve notalarda SIFIR titreme/gecikme!
 *  - Aktif Buzzer (DC Darbe) ve Pasif Piezo Buzzer (PWM Frekans) donanim uyumluluk modu ('H0' / 'H1')
 *  - Ihlal tipine ozel ayristirilmis endustriyel akustik imzalar:
 *      B1 = Maske Ihlali (Yumusak ikili uyari)
 *      B2 = Ikaz Yelegi Ihlali (Orta tempo cift darbeli saha sinyali)
 *      B3 = Baret Ihlali (Kritik yuksek oncelikli uclu staccato acil siren)
 *      N  = Kullanicinin o ihlale atadigi ozel ses dosyasinin puruzsuz melodi/ritim dizisi
 */

#if __has_include("deneyap.h")
  #include "deneyap.h"
#else
  #include <Arduino.h>
#endif

#include <Wire.h>
#include "esp_camera.h"
#include "driver/ledc.h"

// ---------------- PIN VE PWM TANIMLARI ----------------
const int BUZZER_PIN = D12;        // GPIO 13 (Buzzer)
const int SERVO_PIN  = D13;        // GPIO 12 (Kapı / Turnike Servosu)
const int SERVO_MAKS_ACI = 90;     // Kapi acik konumu
const int MUTE_BTN_PIN = 0;        // GPKEY / BOOT
const int IMU_SDA_PIN = 4;         // LSM6DSM SDA
const int IMU_SCL_PIN = 15;        // LSM6DSM SCL

// Kamera TIMER_0/CH_0, Buzzer TIMER_2/CH_4, Servo TIMER_3/CH_5 kullanir -> SIFIR CAKISMA!
const ledc_mode_t BUZ_SPEED_MODE = LEDC_LOW_SPEED_MODE;
const ledc_timer_t BUZ_TIMER = LEDC_TIMER_2;
const ledc_channel_t BUZ_CHANNEL = LEDC_CHANNEL_4;

const ledc_mode_t SRV_SPEED_MODE = LEDC_LOW_SPEED_MODE;
const ledc_timer_t SRV_TIMER = LEDC_TIMER_3;
const ledc_channel_t SRV_CHANNEL = LEDC_CHANNEL_5;

// ---------------- DURUM DEGISKENLERI ----------------
bool kameraHazir = false;
bool psramAktif = false;
bool imuHazir = false;
uint8_t imuAddr = 0x6B;

// Buzzer donanim tipi: false = Pasif PWM Frekans (varsayilan), true = Aktif DC Buzzer (cizirtisiz saf DC darbe)
volatile bool aktifBuzzerDonanimi = false;

// 0=Sessiz, 1=Maske Uyari, 2=Yelek Ikaz, 3=Baret Kritik Alarm, 4=Kisa Onay, 5=Ozel Melodi/Ses
volatile uint8_t buzzerMod = 0;
volatile uint16_t aktifFrekans = 0;
volatile uint32_t sonKomutZamani = 0;
volatile uint32_t chirpBitisZamani = 0;

struct Nota {
  uint16_t freq;
  uint16_t dur_ms;
};
const uint16_t MAKS_NOTA = 512;
Nota melodiTamponu[MAKS_NOTA];
volatile uint16_t melodiUzunluk = 0;
volatile uint16_t melodiIndeks = 0;
volatile uint32_t notaBaslangicMs = 0;
volatile bool melodiDongu = false;
portMUX_TYPE sesMux = portMUX_INITIALIZER_UNLOCKED;

volatile bool butonSusturmaAktif = false;
volatile uint32_t susturmaBitisZamani = 0;

// D13 Kapı / Turnike Servo Durumu (Baslangicta kesinlikle 0 derece KILITLI!)
volatile int servoHedefAci = 0;
int servoMevcutAci = 0;
volatile uint32_t sonServoKomutMs = 0;

// IMU Verileri
int16_t imuAx = 0, imuAy = 0, imuAz = 16384;
int16_t imuGx = 0, imuGy = 0, imuGz = 0;
int16_t imuSicaklikC100 = 2500;
uint32_t sonImuOkuma = 0;

#pragma pack(push, 1)
struct SafeTechHeader {
  char magic[4];          // "STF2"
  uint32_t jpeg_len;
  int16_t ax;
  int16_t ay;
  int16_t az;
  int16_t gx;
  int16_t gy;
  int16_t gz;
  int16_t temp_c100;
  uint32_t free_psram;
  uint32_t free_heap;
  uint16_t capture_dt100;
  uint8_t flags;
  uint8_t buzzer_mode;
};
#pragma pack(pop)

// ---------------- DONANIM PWM / DC SES VE D13 SERVO CIKISI ----------------
uint32_t servoAciyiDutyYap(int aci) {
  // Mantiksal 0° (kilitli) = fiziksel 90°, 90° (acik) = fiziksel 180° (50Hz, 14-bit)
  int a = 90 + constrain(aci, 0, SERVO_MAKS_ACI);
  uint32_t darbeUs = 544 + ((uint32_t)a * (2400 - 544)) / 180;
  return (darbeUs * 16384UL) / 20000UL;
}

void servoDonanimYaz(int aci) {
  uint32_t duty = servoAciyiDutyYap(aci);
  ledc_set_duty(SRV_SPEED_MODE, SRV_CHANNEL, duty);
  ledc_update_duty(SRV_SPEED_MODE, SRV_CHANNEL);
}

void servoBaslat() {
  ledc_timer_config_t st_cfg = {};
  st_cfg.speed_mode = SRV_SPEED_MODE;
  st_cfg.duty_resolution = LEDC_TIMER_14_BIT;
  st_cfg.timer_num = SRV_TIMER;
  st_cfg.freq_hz = 50; // 50 Hz standart servo PWM
  st_cfg.clk_cfg = LEDC_AUTO_CLK;
  ledc_timer_config(&st_cfg);

  ledc_channel_config_t sc_cfg = {};
  sc_cfg.gpio_num = SERVO_PIN;
  sc_cfg.speed_mode = SRV_SPEED_MODE;
  sc_cfg.channel = SRV_CHANNEL;
  sc_cfg.intr_type = LEDC_INTR_DISABLE;
  sc_cfg.timer_sel = SRV_TIMER;
  sc_cfg.duty = servoAciyiDutyYap(0); // Baslangicta 0 derece (Kapali / Kilitli)
  sc_cfg.hpoint = 0;
  ledc_channel_config(&sc_cfg);

  servoMevcutAci = 0;
  servoHedefAci = 0;
}

void pwmSesBaslat() {
  ledc_timer_config_t timer_cfg = {};
  timer_cfg.speed_mode = BUZ_SPEED_MODE;
  timer_cfg.duty_resolution = LEDC_TIMER_10_BIT;
  timer_cfg.timer_num = BUZ_TIMER;
  timer_cfg.freq_hz = 2000;
  timer_cfg.clk_cfg = LEDC_AUTO_CLK;
  ledc_timer_config(&timer_cfg);

  ledc_channel_config_t ch_cfg = {};
  ch_cfg.gpio_num = BUZZER_PIN;
  ch_cfg.speed_mode = BUZ_SPEED_MODE;
  ch_cfg.channel = BUZ_CHANNEL;
  ch_cfg.intr_type = LEDC_INTR_DISABLE;
  ch_cfg.timer_sel = BUZ_TIMER;
  ch_cfg.duty = 0;
  ch_cfg.hpoint = 0;
  ledc_channel_config(&ch_cfg);
}

void sesCikisYaz(uint16_t freq, uint32_t pwmDuty = 512) {
  if (freq == 0 || pwmDuty == 0) {
    if (aktifFrekans != 0) {
      ledc_set_duty(BUZ_SPEED_MODE, BUZ_CHANNEL, 0);
      ledc_update_duty(BUZ_SPEED_MODE, BUZ_CHANNEL);
      aktifFrekans = 0;
    }
    return;
  }

  // Aktif Buzzer modundaysa cizirti/aliasing olmamasi icin saf %100 DC (1023) surulur!
  if (aktifBuzzerDonanimi) {
    if (aktifFrekans != 1) {
      ledc_set_duty(BUZ_SPEED_MODE, BUZ_CHANNEL, 1023);
      ledc_update_duty(BUZ_SPEED_MODE, BUZ_CHANNEL);
      aktifFrekans = 1;
    }
    return;
  }

  uint16_t f = constrain(freq, 120, 5000);
  if (f != aktifFrekans) {
    ledc_set_freq(BUZ_SPEED_MODE, BUZ_TIMER, f);
    aktifFrekans = f;
  }
  ledc_set_duty(BUZ_SPEED_MODE, BUZ_CHANNEL, pwmDuty);
  ledc_update_duty(BUZ_SPEED_MODE, BUZ_CHANNEL);
}

void melodiDurdurGuvenli() {
  portENTER_CRITICAL(&sesMux);
  melodiUzunluk = 0;
  melodiIndeks = 0;
  melodiDongu = false;
  if (buzzerMod == 5) buzzerMod = 0;
  portEXIT_CRITICAL(&sesMux);
  sesCikisYaz(0);
}

// ---------------- BAGIMSIZ FREERTOS AKUSTIK GOREVI (2ms HASSASIYET!) ----------------
void akustikMotorTask(void* pvParameters) {
  bool sonBtn = HIGH;
  uint32_t sonBtnMs = 0;
  uint32_t sonServoAdimMs = 0;

  for (;;) {
    uint32_t simdi = millis();

    // D13 Kapı Servosu Yumusak Gecis & Guvenlik Kilidi (Baglanti koparsa 5 sn sonra 0 dereceye kilitler)
    if (servoHedefAci > 0 && (simdi - sonKomutZamani) > 5000 && (simdi - sonServoKomutMs) > 5000) {
      servoHedefAci = 0;
    }
    if ((simdi - sonServoAdimMs) >= 10) {
      sonServoAdimMs = simdi;
      int hedef = servoHedefAci;
      if (servoMevcutAci != hedef) {
        int fark = hedef - servoMevcutAci;
        int adim = constrain(fark, -4, 4); // Yumusak endustriyel bariyer hareketi + USB akim korumasi
        servoMevcutAci += adim;
        servoDonanimYaz(servoMevcutAci);
      }
    }

    // Fiziksel BOOT tusu ile susturma
    bool btn = digitalRead(MUTE_BTN_PIN);
    if (btn != sonBtn && (simdi - sonBtnMs) > 60) {
      sonBtnMs = simdi;
      sonBtn = btn;
      if (btn == LOW) {
        if (buzzerMod == 5 && !melodiDongu) {
          melodiDurdurGuvenli();
        } else {
          butonSusturmaAktif = !butonSusturmaAktif;
          if (butonSusturmaAktif) susturmaBitisZamani = simdi + 15000;
        }
      }
    }
    if (butonSusturmaAktif && (int32_t)(simdi - susturmaBitisZamani) >= 0) {
      butonSusturmaAktif = false;
    }

    uint8_t mod = buzzerMod;
    uint32_t asim = (mod == 5 && !melodiDongu) ? 65000 : 3500;
    if (mod != 0 && (simdi - sonKomutZamani) > asim) {
      buzzerMod = 0;
      mod = 0;
    }

    if (butonSusturmaAktif || mod == 0) {
      sesCikisYaz(0);
      vTaskDelay(pdMS_TO_TICKS(4));
      continue;
    }

    switch (mod) {
      case 1: {
        // MASKE IHLALI: Yumusak, temiz ikili biyomedikal uyari (her 1400ms'de 95ms + 95ms)
        uint32_t faz = simdi % 1400;
        if (faz < 95) sesCikisYaz(1047, 460);              // Do6
        else if (faz >= 155 && faz < 250) sesCikisYaz(1319, 460); // Mi6
        else sesCikisYaz(0);
        break;
      }
      case 2: {
        // YELEK IHLALI: Belirgin orta-tempo saha ikaz sinyali (her 900ms'de iki guclu darbe)
        uint32_t faz = simdi % 900;
        if (faz < 150) sesCikisYaz(1568, 520);             // Sol6
        else if (faz >= 230 && faz < 380) sesCikisYaz(1397, 520); // Fa6
        else sesCikisYaz(0);
        break;
      }
      case 3: {
        // BARET IHLALI (KRITIK): Yuksek oncelikli uclu hizli taktik staccato alarm!
        uint32_t faz = simdi % 660;
        if (faz < 75) sesCikisYaz(2349, 580);              // Re7
        else if (faz >= 120 && faz < 195) sesCikisYaz(2349, 580);
        else if (faz >= 240 && faz < 330) sesCikisYaz(1976, 580); // Si6
        else sesCikisYaz(0);
        break;
      }
      case 4: {
        // Kisa onay tiklamasi
        if ((int32_t)(chirpBitisZamani - simdi) > 0) sesCikisYaz(1760, 480);
        else {
          buzzerMod = 0;
          sesCikisYaz(0);
        }
        break;
      }
      case 5: {
        // Puruzsuz Ozel Ses / Melodi Calar
        uint16_t uz, idx;
        Nota aktifNota;
        uint32_t basMs;
        bool dng;

        portENTER_CRITICAL(&sesMux);
        uz = melodiUzunluk;
        idx = melodiIndeks;
        basMs = notaBaslangicMs;
        dng = melodiDongu;
        if (idx < uz) aktifNota = melodiTamponu[idx];
        portEXIT_CRITICAL(&sesMux);

        if (uz == 0 || idx >= uz) {
          if (dng && uz > 0) {
            portENTER_CRITICAL(&sesMux);
            melodiIndeks = 0;
            notaBaslangicMs = simdi;
            portEXIT_CRITICAL(&sesMux);
          } else {
            melodiDurdurGuvenli();
          }
          break;
        }

        uint32_t gecen = simdi - basMs;
        // Notalarin birbirine bulasmamasi icin temiz 18ms artikulasyon boslugu
        uint16_t calSure = (aktifNota.dur_ms > 45) ? (aktifNota.dur_ms - 18) : aktifNota.dur_ms;
        if (gecen < calSure) {
          sesCikisYaz(aktifNota.freq, 512);
        } else if (gecen < aktifNota.dur_ms) {
          sesCikisYaz(0);
        } else {
          portENTER_CRITICAL(&sesMux);
          melodiIndeks++;
          notaBaslangicMs = simdi;
          portEXIT_CRITICAL(&sesMux);
        }
        break;
      }
      default:
        sesCikisYaz(0);
        break;
    }

    vTaskDelay(pdMS_TO_TICKS(2));
  }
}

// ---------------- LSM6DSM DAHILI IMU SURUCUSU ----------------
bool i2cYaz(uint8_t addr, uint8_t reg, uint8_t val) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  Wire.write(val);
  return (Wire.endTransmission() == 0);
}

bool imuBaslat() {
  Wire.begin(IMU_SDA_PIN, IMU_SCL_PIN, 400000);
  Wire.setTimeOut(10);

  const uint8_t adaylar[2] = {0x6B, 0x6A};
  for (int i = 0; i < 2; i++) {
    uint8_t addr = adaylar[i];
    Wire.beginTransmission(addr);
    Wire.write(0x0F);
    if (Wire.endTransmission(false) == 0 && Wire.requestFrom(addr, (uint8_t)1) == 1) {
      uint8_t who = Wire.read();
      if (who == 0x6A || who == 0x69 || who == 0x6C) {
        imuAddr = addr;
        i2cYaz(imuAddr, 0x12, 0x44);
        i2cYaz(imuAddr, 0x10, 0x40);
        i2cYaz(imuAddr, 0x11, 0x40);
        return true;
      }
    }
  }
  return false;
}

void imuGuncelle() {
  if (!imuHazir) return;
  uint32_t simdi = millis();
  if (simdi - sonImuOkuma < 35) return;
  sonImuOkuma = simdi;

  Wire.beginTransmission(imuAddr);
  Wire.write(0x20);
  if (Wire.endTransmission(false) != 0) return;
  if (Wire.requestFrom(imuAddr, (uint8_t)14) != 14) return;

  uint8_t b[14];
  for (int i = 0; i < 14; i++) b[i] = Wire.read();

  int16_t rawTemp = (int16_t)((b[1] << 8) | b[0]);
  imuSicaklikC100 = (int16_t)(2500.0f + ((float)rawTemp / 256.0f) * 100.0f);

  imuGx = (int16_t)((b[3] << 8) | b[2]);
  imuGy = (int16_t)((b[5] << 8) | b[4]);
  imuGz = (int16_t)((b[7] << 8) | b[6]);

  imuAx = (int16_t)((b[9] << 8) | b[8]);
  imuAy = (int16_t)((b[11] << 8) | b[10]);
  imuAz = (int16_t)((b[13] << 8) | b[12]);
}

// ---------------- KAMERA BASLATMA ----------------
bool kameraBaslat() {
  camera_config_t config;
  memset(&config, 0, sizeof(config));
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = CAMD2;
  config.pin_d1 = CAMD3;
  config.pin_d2 = CAMD4;
  config.pin_d3 = CAMD5;
  config.pin_d4 = CAMD6;
  config.pin_d5 = CAMD7;
  config.pin_d6 = CAMD8;
  config.pin_d7 = CAMD9;
  config.pin_xclk = CAMXC;
  config.pin_pclk = CAMPC;
  config.pin_vsync = CAMV;
  config.pin_href = CAMH;
  config.pin_sccb_sda = CAMSD;
  config.pin_sccb_scl = CAMSC;
  config.pin_pwdn = -1;
  config.pin_reset = -1;
  config.xclk_freq_hz = 16000000;
  config.pixel_format = PIXFORMAT_JPEG;

  psramAktif = psramFound();
  if (psramAktif) {
    config.frame_size = FRAMESIZE_VGA;
    config.jpeg_quality = 12;
    config.fb_count = 2;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.grab_mode = CAMERA_GRAB_LATEST;
  } else {
    config.frame_size = FRAMESIZE_QVGA;
    config.jpeg_quality = 14;
    config.fb_count = 1;
    config.fb_location = CAMERA_FB_IN_DRAM;
    config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    config.xclk_freq_hz = 12000000;
    config.frame_size = FRAMESIZE_QVGA;
    err = esp_camera_init(&config);
    if (err != ESP_OK) return false;
  }

  sensor_t* s = esp_camera_sensor_get();
  if (s != nullptr) {
    s->set_whitebal(s, 1);
    s->set_awb_gain(s, 1);
    s->set_exposure_ctrl(s, 1);
    s->set_gain_ctrl(s, 1);
    s->set_lenc(s, 1);
  }
  return true;
}

// ---------------- KOMUT YARDIMCILARI ----------------
void buzzerModAyarla(uint8_t yeniMod) {
  sonKomutZamani = millis();
  // Melodiyi yalnizca 'X' durdurur; mod sifirlama ve onay bip'i calan melodiyi kesmesin
  if (buzzerMod == 5 && (yeniMod == 0 || yeniMod == 4)) {
    return;
  }
  if (yeniMod == 4) {
    chirpBitisZamani = millis() + 75;
  }
  buzzerMod = yeniMod;
}

bool tamBaytOku(uint8_t* hedef, size_t adet, uint32_t timeoutMs = 450) {
  size_t okunan = 0;
  uint32_t t0 = millis();
  while (okunan < adet && (millis() - t0) < timeoutMs) {
    int avail = Serial.available();
    if (avail > 0) {
      size_t al = min((size_t)avail, adet - okunan);
      okunan += Serial.readBytes(hedef + okunan, al);
    } else {
      delayMicroseconds(150);
    }
  }
  return (okunan == adet);
}

void melodiPaketiAl() {
  sonKomutZamani = millis();
  uint8_t hdr[3];
  if (!tamBaytOku(hdr, 3, 200)) return;
  uint16_t adet = (uint16_t)hdr[0] | ((uint16_t)hdr[1] << 8);
  uint8_t dongu = hdr[2];
  if (adet == 0 || adet > MAKS_NOTA) {
    melodiDurdurGuvenli();
    return;
  }
  static Nota gecici[MAKS_NOTA];
  size_t toplamBayt = (size_t)adet * sizeof(Nota);
  if (!tamBaytOku((uint8_t*)gecici, toplamBayt, 900)) {
    melodiDurdurGuvenli();
    return;
  }
  portENTER_CRITICAL(&sesMux);
  memcpy(melodiTamponu, gecici, toplamBayt);
  melodiUzunluk = adet;
  melodiIndeks = 0;
  melodiDongu = (dongu != 0);
  notaBaslangicMs = millis();
  if (!dongu) butonSusturmaAktif = false; // Dongulu alarm, kullanicinin 15 sn susturmasini kaldiramaz
  buzzerMod = 5;
  portEXIT_CRITICAL(&sesMux);
}

void tekNotaAl() {
  sonKomutZamani = millis();
  uint8_t buf[4];
  if (!tamBaytOku(buf, 4, 120)) return;
  uint16_t freq = (uint16_t)buf[0] | ((uint16_t)buf[1] << 8);
  uint16_t dur = (uint16_t)buf[2] | ((uint16_t)buf[3] << 8);
  portENTER_CRITICAL(&sesMux);
  melodiTamponu[0].freq = freq;
  melodiTamponu[0].dur_ms = constrain(dur, 25, 4000);
  melodiUzunluk = 1;
  melodiIndeks = 0;
  melodiDongu = false;
  notaBaslangicMs = millis();
  butonSusturmaAktif = false;
  buzzerMod = 5;
  portEXIT_CRITICAL(&sesMux);
}

void kareGonderKlasik() {
  sonKomutZamani = millis();
  if (!kameraHazir) {
    uint32_t sifir = 0;
    Serial.write((uint8_t*)&sifir, sizeof(sifir));
    return;
  }
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb || fb->len < 4) {
    if (fb) esp_camera_fb_return(fb);
    uint32_t sifir = 0;
    Serial.write((uint8_t*)&sifir, sizeof(sifir));
    return;
  }
  uint32_t boyut = fb->len;
  Serial.write((uint8_t*)&boyut, sizeof(boyut));
  Serial.write(fb->buf, fb->len);
  esp_camera_fb_return(fb);
}

void kareGonderGelismis() {
  sonKomutZamani = millis();
  uint32_t t0 = micros();

  camera_fb_t* fb = nullptr;
  if (kameraHazir) {
    fb = esp_camera_fb_get();
    if (fb && (fb->len < 4 || fb->buf[0] != 0xFF || fb->buf[1] != 0xD8)) {
      esp_camera_fb_return(fb);
      fb = esp_camera_fb_get();
    }
  }
  uint32_t dt_us = micros() - t0;

  SafeTechHeader hdr;
  hdr.magic[0] = 'S';
  hdr.magic[1] = 'T';
  hdr.magic[2] = 'F';
  hdr.magic[3] = '2';
  hdr.jpeg_len = (fb && fb->len >= 4) ? (uint32_t)fb->len : 0;
  hdr.ax = imuAx;
  hdr.ay = imuAy;
  hdr.az = imuAz;
  hdr.gx = imuGx;
  hdr.gy = imuGy;
  hdr.gz = imuGz;
  hdr.temp_c100 = imuSicaklikC100;
  hdr.free_psram = ESP.getFreePsram();
  hdr.free_heap = ESP.getFreeHeap();
  hdr.capture_dt100 = (uint16_t)min((uint32_t)65535, dt_us / 100);
  hdr.flags = (kameraHazir ? 0x01 : 0x00)
            | (imuHazir ? 0x02 : 0x00)
            | ((aktifFrekans > 0) ? 0x04 : 0x00)
            | (butonSusturmaAktif ? 0x08 : 0x00)
            | (psramAktif ? 0x10 : 0x00)
            | ((servoHedefAci >= 45) ? 0x20 : 0x00);
  hdr.buzzer_mode = buzzerMod;

  Serial.write((const uint8_t*)&hdr, sizeof(hdr));
  if (hdr.jpeg_len > 0 && fb) {
    Serial.write(fb->buf, fb->len);
  }
  if (fb) {
    esp_camera_fb_return(fb);
  }
}

void bilgiJsonGonder() {
  sonKomutZamani = millis();
  Serial.printf(
    "{\"magic\":\"SAFETECH_DENEYAP_V2\",\"ver\":\"3.0\",\"cam\":%s,\"imu\":%s,\"psram\":%u,\"heap\":%u,\"muted\":%s}\n",
    kameraHazir ? "true" : "false",
    imuHazir ? "true" : "false",
    ESP.getFreePsram(),
    ESP.getFreeHeap(),
    butonSusturmaAktif ? "true" : "false"
  );
}

int bekleVeBaytOku(uint32_t timeoutMs = 25) {
  uint32_t t0 = millis();
  while ((millis() - t0) < timeoutMs) {
    if (Serial.available() > 0) return Serial.read();
    delayMicroseconds(200);
  }
  return -1;
}

void kameraAyarKomutu(char altKomut) {
  sonKomutZamani = millis();
  int param = bekleVeBaytOku();
  if (param < 0 || !kameraHazir) return;

  sensor_t* s = esp_camera_sensor_get();
  if (!s) return;

  if (altKomut == 'R') {
    if (param == '0') s->set_framesize(s, FRAMESIZE_QVGA);
    else if (param == '1') s->set_framesize(s, FRAMESIZE_CIF);
    else if (param == '2') s->set_framesize(s, FRAMESIZE_HVGA);
    else if (param == '3') s->set_framesize(s, FRAMESIZE_VGA);
  } else if (altKomut == 'Q') {
    int q = constrain(param, 6, 45);
    s->set_quality(s, q);
  } else if (altKomut == 'M') {
    s->set_hmirror(s, (param == '1' || param == 1) ? 1 : 0);
  } else if (altKomut == 'V') {
    s->set_vflip(s, (param == '1' || param == 1) ? 1 : 0);
  } else if (altKomut == 'L') {
    int br = constrain((int)((int8_t)param), -2, 2);
    s->set_brightness(s, br);
  }
}

void setup() {
  Serial.setRxBufferSize(4096);
  Serial.begin(921600);

  pinMode(MUTE_BTN_PIN, INPUT_PULLUP);
  servoBaslat(); // D13 Servoyu aninda 0 derecede (Kilitli) baslat!
  pwmSesBaslat();
  sesCikisYaz(0);

  delay(150);
  imuHazir = imuBaslat();
  kameraHazir = kameraBaslat();

  // Bagimsiz FreeRTOS akustik gorevini Core 0 uzerinde baslat (Kamera/Serial Core 1'de calisir -> sifir cakisma!)
  xTaskCreatePinnedToCore(
    akustikMotorTask,
    "SafeTechAudio",
    3072,
    nullptr,
    3,
    nullptr,
    0
  );

  if (kameraHazir) {
    chirpBitisZamani = millis() + 55;
    buzzerMod = 4;
  }
}

void loop() {
  imuGuncelle();

  while (Serial.available() > 0) {
    char komut = (char)Serial.read();
    switch (komut) {
      case 'F':
        kareGonderGelismis();
        break;
      case 'C':
        kareGonderKlasik();
        break;
      case 'P':
        bilgiJsonGonder();
        break;
      case 'N':
        melodiPaketiAl();
        break;
      case 'T':
        tekNotaAl();
        break;
      case 'X':
        melodiDurdurGuvenli();
        buzzerMod = 0;
        break;
      case 'G': {
        // D13 Kapı / Turnike Servo Acisi ('G' + uint8_t aci 0..90)
        int aci = bekleVeBaytOku();
        if (aci >= 0 && aci <= SERVO_MAKS_ACI) {
          servoHedefAci = aci;
          sonServoKomutMs = millis();
          sonKomutZamani = sonServoKomutMs;
        }
        break;
      }
      case 'H': {
        // Buzzer donanim tipi: '0' = Pasif PWM, '1' = Aktif DC
        int h = bekleVeBaytOku();
        if (h == '1' || h == 1) aktifBuzzerDonanimi = true;
        else if (h == '0' || h == 0) aktifBuzzerDonanimi = false;
        sesCikisYaz(0);
        break;
      }
      case '1':
        buzzerModAyarla(3);
        break;
      case '0':
        buzzerModAyarla(0);
        break;
      case 'B': {
        int m = bekleVeBaytOku();
        if (m >= '0' && m <= '4') buzzerModAyarla((uint8_t)(m - '0'));
        else if (m >= 0 && m <= 4) buzzerModAyarla((uint8_t)m);
        break;
      }
      case 'S': {
        butonSusturmaAktif = !butonSusturmaAktif;
        if (butonSusturmaAktif) susturmaBitisZamani = millis() + 15000;
        sonKomutZamani = millis();
        break;
      }
      case 'R':
      case 'Q':
      case 'M':
      case 'V':
      case 'L':
        kameraAyarKomutu(komut);
        break;
      default:
        break;
    }
  }
}
