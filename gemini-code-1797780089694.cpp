#include "deneyap.h"
#include "esp_camera.h"

const int BUZZER_PIN = D12;
bool kameraHazir = false;

void buzzerAyarla(bool acik) {
  digitalWrite(BUZZER_PIN, acik ? HIGH : LOW);
}

bool kameraBaslat() {
  camera_config_t config;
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
  config.pin_sscb_sda = CAMSD;
  config.pin_sscb_scl = CAMSC;
  config.pin_pwdn = -1;
  config.pin_reset = -1;
  config.xclk_freq_hz = 15000000;
  config.frame_size = FRAMESIZE_QVGA;
  config.pixel_format = PIXFORMAT_JPEG;
  config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.jpeg_quality = 12;
  config.fb_count = 1;

  if (!psramFound()) {
    config.fb_location = CAMERA_FB_IN_DRAM;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Kamera baslatma hatasi: 0x%x\n", err);
    return false;
  }
  return true;
}

void kareGonder() {
  if (!kameraHazir) {
    uint32_t sifir = 0;
    Serial.write((uint8_t*)&sifir, sizeof(sifir));
    return;
  }

  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    uint32_t sifir = 0;
    Serial.write((uint8_t*)&sifir, sizeof(sifir));
    return;
  }

  uint32_t boyut = fb->len;
  Serial.write((uint8_t*)&boyut, sizeof(boyut));
  Serial.write(fb->buf, fb->len);
  esp_camera_fb_return(fb);
}

void setup() {
  Serial.begin(921600);
  pinMode(BUZZER_PIN, OUTPUT);
  buzzerAyarla(false);
  delay(200);

  kameraHazir = kameraBaslat();
}

void loop() {
  if (Serial.available() > 0) {
    char komut = Serial.read();
    if (komut == 'C') {
      kareGonder();
    } else if (komut == '1') {
      buzzerAyarla(true);
    } else if (komut == '0') {
      buzzerAyarla(false);
    }
  }
}