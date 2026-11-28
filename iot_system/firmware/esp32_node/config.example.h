// Copy this file to config.h and edit it for each board. config.h is not shared (it holds the Wi-Fi password).
#pragma once

// ---- which node is this board? ------------------------------------------------
// 'A' = NodeMCU v3 (ESP8266): DHT11 #1 + OLED -> streams 0 (temperature A) and 2 (humidity A)
// 'B' = ESP32-PICO-KIT: DHT11 #2        -> streams 1 (temperature B) and 3 (humidity B)
#ifndef NODE
#define NODE 'A'
#endif

// ---- network ------------------------------------------------------------------
#define WIFI_SSID      "your-wifi-name"
#define WIFI_PASS      "your-wifi-password"
#define MQTT_HOST      "192.168.1.10"     // the laptop's IP address (ipconfig -> IPv4 Address)
#define MQTT_PORT      1883               // 8883 when MQTT_TLS is 1
#define MQTT_USER      ""                 // per-node user from secrets/mqtt_passwords.json ("" = anonymous broker)
#define MQTT_PASSWORD  ""
#define ROOM           "room1"

// ---- optional TLS (broker/mosquitto/edge.conf, port 8883) -----------------------
#define MQTT_TLS 0
// paste deploy/certs/ca.crt here when MQTT_TLS is 1
static const char *CA_CERT = R"PEM(
-----BEGIN CERTIFICATE-----
...
-----END CERTIFICATE-----
)PEM";

// ---- time -----------------------------------------------------------------------
// NTP first; if the Wi-Fi has no internet, the gateway's time message on plant/<room>/time is used.
#define NTP_SERVER     "pool.ntp.org"

// ---- sampling ---------------------------------------------------------------------
// 60 = one reading per clock minute (real deployment). 3 = fast same-day test: every "minute slot" is 3 s,
// so a 60-sample window is 3 minutes. The gateway must then use --commission-samples (see RUN_HARDWARE.md).
#define PERIOD_S 3

// ---- lab mode: lets the dashboard's attack console change what this node reports ----------
// Needed for the controlled-attack experiment (ground truth). Set 0 for a normal installation.
#define LAB_ATTACKS 1
