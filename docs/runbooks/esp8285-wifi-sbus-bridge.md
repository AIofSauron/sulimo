---
description: Generalized guide to reflash any ESP8285 ExpressLRS receiver into a Wi-Fi UDP to Fast SBUS (200k) PC-to-Betaflight bridge with LED status, RX-Rescue AP, find_rx.py discovery, and Web OTA.
---

# PC-to-Drone Control via Wi-Fi: ESP8285 ExpressLRS → Fast SBUS Bridge

!!! abstract "At a Glance"
    - **Goal:** Reflash any **ESP8285-based ExpressLRS 2.4 GHz receiver** (such as a RadioMaster ER4 or other ESP8285 serial/PWM RX) into a **Wi-Fi → UDP → Fast SBUS (200k)** bridge for direct PC-to-Betaflight control.
    - **Hardware:** ESP8285 `UART0 TX` (`GPIO 1`, e.g., `CH2` on ER4) wired to a Betaflight `SBUS` pad (`INVERT_SBUS_TX = true`) or standard UART `RX` pad (`INVERT_SBUS_TX = false`).
    - **Features:** `802.11g` / `14 dBm` router-stable STA mode, `LED_PIN` status patterns, automatic `RX-Rescue` fallback AP (`192.168.4.1`), zero-config multi-interface IP discovery (`find_rx.py` + UDP `DISCOVER`), browser `/update` OTA, 300 ms `RXLOSS` failsafe, and 100% reversible back to stock ExpressLRS.
    - **Use case:** Bench testing, tethered tests, and controlled indoor/lab flight (~5–15 ms typical raw PC → FC latency on a clean 2.4 GHz network).

This guide documents how to reflash an **ESP8285-based ExpressLRS (ELRS) receiver** (such as a RadioMaster ER4 or other ESP8285 serial/PWM receiver) into a **Wi-Fi → UDP → Fast SBUS (200k)** bridge. This allows a host PC to send live RC channel commands directly to a Betaflight flight controller over standard 2.4 GHz Wi-Fi—without requiring an RC transmitter—while preserving host internet access, onboard LED status feedback, automatic fallback AP recovery, zero-config IP discovery, and browser-based OTA updates.

```mermaid
flowchart LR
    PC["Host PC (UDP :4210)"] --> WIFI["2.4 GHz Wi-Fi (Router or Fallback AP)"]
    WIFI --> RX["ESP8285 Receiver (UART0 TX / GPIO 1)"]
    RX -->|"Fast SBUS (200k 8E2)"| FC["Flight Controller (SBUS / UART RX)"]
```

!!! danger "Safety Requirements"
    - **Physically remove all propellers** during all bench, receiver, arming, and latency tests.
    - **Controlled environments only:** Wi-Fi introduces latency jitter and drops abruptly at range. Use this link for bench testing, tethered tests, and controlled indoor/lab flight—not high-speed or long-range outdoor flight.
    - **Built-in failsafe:** If the receiver receives no UDP channel packet for **300 ms**, it stops emitting SBUS frames so the flight controller immediately triggers `RXLOSS` failsafe.

---

## Hardware Compatibility & Wiring

### Supported Receiver Hardware
- Any **ESP8285-based ExpressLRS 2.4 GHz receiver** (1 MB internal flash, `DOUT` flash mode).
    - Verify the MCU platform in the receiver's stock ExpressLRS WebUI (`http://10.0.0.1`) or the official `ExpressLRS/targets` repository before flashing. **Do not** flash an ESP8285 binary onto an ESP32/ESP32-C3 receiver.
- **Reference pinout (ESP8285):**
    - **`GPIO 1` (`UART0 TX`)**: Fixed hardware serial output used by `Serial.write()` to send SBUS frames to the flight controller.
    - **`GPIO 3` (`UART0 RX`)**: Fixed hardware serial input (unused for TX-only SBUS, used for UART recovery).
    - **Onboard Status LED:** Typically **`GPIO 16`** (active-HIGH) on generic ESP8285 ELRS receivers (confirm via `http://10.0.0.1/hardware.html` if using a different board).

### Wiring Receiver → Flight Controller

| Receiver Pin | Connects To (Flight Controller) | Notes |
| :--- | :--- | :--- |
| **`UART0 TX` (`GPIO 1`)** | **`SBUS`** pad *(or a free UART `RX` pad)* | On PWM ELRS receivers like the RadioMaster ER4, `GPIO 1` is mapped to **`CH2` Signal** *(not `CH1`, which is `GPIO 0`)* |
| **`VCC` (`+`)** | **`5V`** or **`4V5`** pad | Using a `4V5` pad powers the receiver over USB for bench testing |
| **`GND` (`-`)** | **`GND`** (`G`) pad | Common ground |

!!! note "Signal Inversion (Hardware `SBUS` Pad vs. Standard UART `RX` Pad)"
    - **Dedicated `SBUS` pad (hardware-inverted, common on STM32F4 FCs):** Leave `INVERT_SBUS_TX = true` in the firmware sketch so the ESP8285 hardware-inverts `UART0 TX`, matching the FC's hardware inverter.
    - **Standard uninverted UART `RX` pad (no hardware inverter):** Set `INVERT_SBUS_TX = false` in the firmware sketch (or enable `set serialrx_inverted = ON` on F7/H7 flight controllers).
    - Keep the receiver antenna clear of carbon fiber frames, which strongly attenuate 2.4 GHz Wi-Fi.

!!! tip "Recommended Network Topology (Full Internet + Low Latency)"
    For the lowest jitter without losing host internet access, connect the host PC via **Ethernet** to a dedicated local 2.4 GHz router (serving the drone) while keeping the host's **Wi-Fi** connected to your primary internet network. Modern OS routing tables automatically send local router subnet traffic out Ethernet and internet traffic out Wi-Fi, reducing the drone link to a single uncongested Wi-Fi hop.

---

## Part 1: Configure Betaflight

Connect the flight controller to **Betaflight Configurator**, open the **CLI** tab, and configure the UART connected to your receiver:

```text
# Replace <UART_INDEX> with (UART_number - 1), e.g., 0=UART1, 1=UART2, 2=UART3
serial <UART_INDEX> 64 115200 57600 0 115200
feature -RX_MSP
feature RX_SERIAL
set serialrx_provider = SBUS
set serialrx_inverted = OFF
set serialrx_halfduplex = OFF
set sbus_baud_fast = ON
save
```

- `serial <UART_INDEX> 64`: Assigns **Serial RX** to the target UART.
- `sbus_baud_fast = ON`: Doubles SBUS speed from `100,000` to **`200,000` baud**, halving wire serialization time from `3.0 ms` to **`1.5 ms`**.
- Verify your **Channel Map** (e.g., `AETR1234`: Roll, Pitch, Throttle, Yaw) and **Modes** tab (e.g., which `AUX` channel arms the aircraft) so your PC control scripts match your flight controller.

---

## Part 2: Access the Stock ExpressLRS WebUI

1. Power the receiver and wait **60 seconds** without a bound transmitter (or hold its `BOOT` button if equipped) until the LED blinks rapidly (= Wi-Fi mode).
2. Connect a PC or phone to the receiver's hotspot:
    - **SSID:** `ExpressLRS RX`
    - **Password:** `expresslrs`
3. Open **`http://10.0.0.1`** and confirm the target name at the top matches an **ESP8285** receiver.

!!! tip "If `http://10.0.0.1` fails to load"
    - Explicitly type `http://10.0.0.1` (not `https://`), or try Edge/Firefox/Safari if Chrome forces HTTPS upgrades.
    - Temporarily pause VPNs or disconnect other adapters that also use `10.0.0.x`.
    - On mobile devices, enable **Airplane Mode → Wi-Fi ON** so cellular data does not hijack local IP routing.

---

## Part 3: Set Up Arduino IDE for ESP8285

1. Open **Arduino IDE 2.x** → **File → Preferences** → add the ESP8266 board package URL under **Additional boards manager URLs**:
    ```text
    https://arduino.esp8266.com/stable/package_esp8266com_index.json
    ```
2. Open **Boards Manager**, search **`esp8266`**, and install **`esp8266` by ESP8266 Community**.
3. Under **Tools**, verify these **3 required settings** before compiling:

| Arduino IDE Setting | Required Value | Why |
| :--- | :--- | :--- |
| **Board** | `Generic ESP8285 Module` | Matches the ESP8285 MCU |
| **Flash Mode** | **`DOUT (compatible)`** | Other modes (`DIO`/`QIO`) cause ESP8285 boot loops |
| **Flash Size** | **`1MB (FS:none OTA:~502KB)`** | Required so OTA updates fit inside 1 MB internal flash |

---

## Part 4: Build the Wi-Fi → Fast SBUS Firmware

### Key Firmware Features
- **Router Compatibility & Stability:** Uses `802.11g` (`WIFI_PHY_MODE_11G`), `14.0 dBm` TX power (prevents 3.3V LDO brownouts during Wi-Fi TX bursts), `WiFi.persistent(false)`, `WiFi.setAutoReconnect(true)`, and a 20-second DHCP boot window.
- **Multi-Layer Discovery:**
    - Sets DHCP hostname (`sulimo-rx`) for clear identification in router client tables.
    - Registers mDNS (`sulimo-rx.local`) where multicast is permitted.
    - Responds to UDP **`DISCOVER`** probes on port `4210` with `RX_HERE <ip> <port> <rssi> <mode>`.
- **Automatic Fallback Access Point (`RX-Rescue`):** If the saved Wi-Fi network is unreachable within **20 seconds**, the receiver automatically hosts **`RX-Rescue`** (password: **`rescue1234`**, IP: **`192.168.4.1`**). Both live UDP control and `/update` work in rescue mode.
- **Browser Wi-Fi Config (EEPROM) & Web OTA (`/update`):** Change Wi-Fi credentials from any browser without recompiling, or flash updates / restore stock ExpressLRS at `/update`.
- **Low-Latency Dispatch:** Sends Fast SBUS (`200,000` baud) immediately upon UDP arrival (≥4 ms minimum frame gap / 250 Hz max, 100 Hz keepalive) and pauses HTTP/mDNS handling while live UDP packets are streaming.

### Onboard LED Status Patterns

| LED Pattern | Meaning |
| :--- | :--- |
| **Fast blink** *(5×/sec)* | Connecting or reconnecting to saved Wi-Fi |
| **Slow heartbeat** *(1 short blink/sec)* | Connected to Wi-Fi, idle (waiting for UDP) |
| **Double-blink** *(blink-blink … pause)* | Running in **`RX-Rescue`** fallback AP mode (`192.168.4.1`) |
| **Solid ON** | **Live UDP control active** *(receiving PC commands)* |

*(Manual override is also supported via UDP `LED ON` / `LED OFF` / `LED AUTO` or the web UI.)*

### Sketch (`WiFi_FastSBUS_Bridge.ino`)
Create a new sketch, set your initial 2.4 GHz Wi-Fi credentials and `INVERT_SBUS_TX` / `LED_PIN` as needed for your hardware, and paste:

```cpp
#include <Arduino.h>
#include <EEPROM.h>
#include <esp8266_peri.h>
#include <ESP8266WiFi.h>
#include <WiFiUdp.h>
#include <ESP8266WebServer.h>
#include <ESP8266HTTPUpdateServer.h>
#include <ESP8266mDNS.h>

// ====== HARDWARE & INITIAL WI-FI SETTINGS ======
const char* DEFAULT_WIFI_SSID = "YOUR_WIFI_SSID";
const char* DEFAULT_WIFI_PASS = "YOUR_WIFI_PASSWORD";
const char* RESCUE_AP_SSID    = "RX-Rescue";
const char* RESCUE_AP_PASS    = "rescue1234";
const char* DEVICE_HOSTNAME   = "sulimo-rx";

static constexpr bool INVERT_SBUS_TX = true;   // true for hardware-inverted FC SBUS pads; false for uninverted RX pads
static constexpr int  LED_PIN        = 16;     // Onboard LED GPIO (16 on most ESP8285 ELRS RXs; set -1 to disable)
// ===============================================

static constexpr uint32_t CONFIG_MAGIC       = 0x5011C0DE;
static constexpr uint16_t UDP_PORT           = 4210;
static constexpr uint32_t FAILSAFE_MS        = 300;    // Stop SBUS if no UDP for 300 ms
static constexpr uint32_t MIN_SBUS_US        = 4000;   // 4.0 ms min gap (250 Hz max; 1.5 ms frame + 2.5 ms idle)
static constexpr uint32_t KEEPALIVE_SBUS_US  = 10000;  // 100 Hz keepalive while UDP is fresh

struct WifiConfig {
  uint32_t magic;
  char ssid[33];
  char pass[65];
};

WifiConfig cfg;
WiFiUDP udp;
ESP8266WebServer server(80);
ESP8266HTTPUpdateServer httpUpdater;

uint16_t channelsUs[16] = {
  1500, 1500, 1000, 1500,  // Default AETR: Roll, Pitch, Throttle (low), Yaw
  1000, 1000, 1000, 1000,  // AUX1 (disarmed), AUX2..4
  1500, 1500, 1500, 1500,
  1500, 1500, 1500, 1500
};

uint32_t lastUdpMs = 0;
uint32_t lastSbusUs = 0;
uint32_t udpPacketCount = 0;
bool sbusPending = false;
bool fallbackAp = false;
int8_t ledOverride = -1;  // -1=Auto status, 0=Force OFF, 1=Force ON

void loadWifiConfig() {
  EEPROM.begin(sizeof(WifiConfig));
  EEPROM.get(0, cfg);
  if (cfg.magic != CONFIG_MAGIC) {
    memset(&cfg, 0, sizeof(cfg));
    cfg.magic = CONFIG_MAGIC;
    strncpy(cfg.ssid, DEFAULT_WIFI_SSID, sizeof(cfg.ssid) - 1);
    strncpy(cfg.pass, DEFAULT_WIFI_PASS, sizeof(cfg.pass) - 1);
  }
  cfg.ssid[sizeof(cfg.ssid) - 1] = '\0';
  cfg.pass[sizeof(cfg.pass) - 1] = '\0';
}

void saveWifiConfig(const String& ssid, const String& pass) {
  memset(&cfg, 0, sizeof(cfg));
  cfg.magic = CONFIG_MAGIC;
  strncpy(cfg.ssid, ssid.c_str(), sizeof(cfg.ssid) - 1);
  strncpy(cfg.pass, pass.c_str(), sizeof(cfg.pass) - 1);
  EEPROM.put(0, cfg);
  EEPROM.commit();
}

void updateLed(bool active) {
  if (LED_PIN < 0) return;
  bool on = false;
  if (ledOverride == 0) {
    on = false;
  } else if (ledOverride == 1) {
    on = true;
  } else if (active) {
    on = true;  // Solid ON = active UDP control link
  } else {
    uint32_t nowMs = millis();
    if (fallbackAp) {
      uint32_t p = nowMs % 1200;
      on = (p < 100) || (p >= 200 && p < 300);  // Double-blink = Rescue AP
    } else if (WiFi.status() != WL_CONNECTED) {
      on = ((nowMs / 100) % 2) == 0;            // Fast blink = connecting
    } else {
      on = (nowMs % 1000) < 150;                // Slow heartbeat = Wi-Fi connected, idle
    }
  }
  digitalWrite(LED_PIN, on ? HIGH : LOW);
}

uint16_t usToSbus(uint16_t us) {
  if (us < 988)  us = 988;
  if (us > 2012) us = 2012;
  int32_t v = 992 + ((int32_t)us - 1500) * 8 / 5;
  if (v < 172)  v = 172;
  if (v > 1811) v = 1811;
  return (uint16_t)v;
}

void sendSbusFrame() {
  uint8_t pkt[25];
  pkt[0] = 0x0F;  // SBUS header

  uint32_t bits = 0;
  int bitsCount = 0;
  int idx = 1;
  for (int ch = 0; ch < 16; ch++) {
    uint16_t val = usToSbus(channelsUs[ch]);
    bits |= ((uint32_t)val << bitsCount);
    bitsCount += 11;
    while (bitsCount >= 8) {
      pkt[idx++] = (uint8_t)(bits & 0xFF);
      bits >>= 8;
      bitsCount -= 8;
    }
  }
  pkt[23] = 0x00;  // Flags (OK)
  pkt[24] = 0x00;  // SBUS footer
  Serial.write(pkt, sizeof(pkt));
  lastSbusUs = micros();
  sbusPending = false;
}

String htmlEscape(const char* s) {
  String out;
  for (; *s; s++) {
    if (*s == '&') out += "&amp;";
    else if (*s == '<') out += "&lt;";
    else if (*s == '>') out += "&gt;";
    else if (*s == '"') out += "&quot;";
    else out += *s;
  }
  return out;
}

void handleRoot() {
  String ledStr = (ledOverride < 0) ? "Auto" : (ledOverride ? "Forced ON" : "Forced OFF");
  String html = "<!doctype html><html><body style='font-family:sans-serif;max-width:460px;margin:20px auto;'>";
  html += "<h2>Wi-Fi &rarr; Fast SBUS (200k) Bridge</h2>";
  html += "<p><b>Mode:</b> " + String(fallbackAp ? "Fallback AP" : "Wi-Fi STA (802.11g)") + "<br>";
  html += "<b>IP:</b> " + (fallbackAp ? WiFi.softAPIP().toString() : WiFi.localIP().toString()) + "<br>";
  if (!fallbackAp) {
    html += "<b>Signal (RSSI):</b> " + String(WiFi.RSSI()) + " dBm<br>";
  }
  html += "<b>UDP Port:</b> " + String(UDP_PORT) + " | <b>Packets:</b> " + String(udpPacketCount) + "<br>";
  html += "<b>CH1-5:</b> " + String(channelsUs[0]) + " " + String(channelsUs[1]) + " " +
          String(channelsUs[2]) + " " + String(channelsUs[3]) + " " + String(channelsUs[4]) + "<br>";
  html += "<b>LED:</b> " + ledStr + " &mdash; "
          "<a href='/led?m=auto'>Auto</a> | <a href='/led?m=on'>On</a> | <a href='/led?m=off'>Off</a></p>";

  html += "<hr><h3>Update Wi-Fi Network (2.4 GHz WPA2)</h3>";
  html += "<form method='POST' action='/wifi'>";
  html += "SSID:<br><input name='ssid' maxlength='32' value='" + htmlEscape(cfg.ssid) + "' style='width:100%'><br><br>";
  html += "Password:<br><input name='pass' type='password' maxlength='64' style='width:100%'><br><br>";
  html += "<button type='submit'>Save Wi-Fi &amp; Reboot</button>";
  html += "</form><p style='font-size:0.85em;color:#555;'>Leave SSID blank to force fallback AP mode.</p>";

  html += "<hr><p><a href='/update'><b>OTA Firmware Update (/update)</b></a><br>";
  html += "<small>Web UI pauses while live UDP packets are streaming; stop UDP for 0.3 s to access.</small></p>";
  html += "</body></html>";
  server.send(200, "text/html", html);
}

void handleLed() {
  String m = server.arg("m");
  if (m == "on")       ledOverride = 1;
  else if (m == "off") ledOverride = 0;
  else                 ledOverride = -1;
  server.sendHeader("Location", "/");
  server.send(303, "text/plain", "OK");
}

void handleSaveWifi() {
  String newSsid = server.arg("ssid");
  String newPass = server.arg("pass");
  newSsid.trim();
  saveWifiConfig(newSsid, newPass);
  server.send(200, "text/html",
              "<h3>Saved! Rebooting...</h3><p>Wait ~20 seconds, then run <b>find_rx.py</b> "
              "(or connect to the fallback AP at <b>http://192.168.4.1</b> if unreachable).</p>");
  delay(500);
  ESP.restart();
}

void setup() {
  if (LED_PIN >= 0) {
    pinMode(LED_PIN, OUTPUT);
    digitalWrite(LED_PIN, LOW);
  }

  // Fast SBUS (200,000 baud, 8E2) on UART0 TX (GPIO 1) -> Flight Controller RX/SBUS
  Serial.begin(200000, SERIAL_8E2);
  if (INVERT_SBUS_TX) {
    USC0(UART0) |= (1 << UCTXI);  // Hardware-invert TX line
  }

  loadWifiConfig();

  WiFi.persistent(false);
  WiFi.setPhyMode(WIFI_PHY_MODE_11G);  // Improves stability on modern Wi-Fi 6/7 routers
  WiFi.setOutputPower(14.0f);          // Prevents 3.3V regulator brownouts on TX bursts
  WiFi.setSleepMode(WIFI_NONE_SLEEP);

  if (strlen(cfg.ssid) > 0) {
    WiFi.mode(WIFI_STA);
    WiFi.hostname(DEVICE_HOSTNAME);
    WiFi.setAutoReconnect(true);
    WiFi.begin(cfg.ssid, cfg.pass);
    uint32_t startMs = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - startMs < 20000) {
      if (LED_PIN >= 0) {
        digitalWrite(LED_PIN, ((millis() / 100) % 2) == 0 ? HIGH : LOW);
      }
      delay(50);
    }
  }

  if (WiFi.status() != WL_CONNECTED) {
    WiFi.disconnect(true);
    fallbackAp = true;
    WiFi.mode(WIFI_AP);
    WiFi.softAP(RESCUE_AP_SSID, RESCUE_AP_PASS);
  } else {
    MDNS.begin(DEVICE_HOSTNAME);
  }

  httpUpdater.setup(&server, "/update");
  server.on("/", HTTP_GET, handleRoot);
  server.on("/led", HTTP_GET, handleLed);
  server.on("/wifi", HTTP_POST, handleSaveWifi);
  server.begin();
  udp.begin(UDP_PORT);
}

void loop() {
  int pktSize;
  while ((pktSize = udp.parsePacket()) > 0) {
    char buf[128];
    int len = udp.read(buf, sizeof(buf) - 1);
    buf[len] = '\0';

    // Zero-config IP discovery: reply directly to "DISCOVER" UDP probes
    if (strncasecmp(buf, "DISCOVER", 8) == 0) {
      IPAddress myIp = fallbackAp ? WiFi.softAPIP() : WiFi.localIP();
      String reply = "RX_HERE " + myIp.toString() + " " + String(UDP_PORT) + " " +
                     String(fallbackAp ? 0 : WiFi.RSSI()) + " " +
                     String(fallbackAp ? "AP" : "STA") + "\n";
      udp.beginPacket(udp.remoteIP(), udp.remotePort());
      udp.write((const uint8_t*)reply.c_str(), reply.length());
      udp.endPacket();
      continue;
    }

    // Optional manual LED override: "LED ON", "LED OFF", "LED AUTO"
    if (strncasecmp(buf, "LED ", 4) == 0) {
      char* arg = buf + 4;
      while (*arg == ' ') arg++;
      if (strncasecmp(arg, "ON", 2) == 0 || arg[0] == '1')       ledOverride = 1;
      else if (strncasecmp(arg, "OFF", 3) == 0 || arg[0] == '0') ledOverride = 0;
      else                                                       ledOverride = -1;
      continue;
    }

    int ch = 0;
    char* tok = strtok(buf, " ,\r\n");
    while (tok != nullptr && ch < 16) {
      int v = atoi(tok);
      if (v >= 900 && v <= 2100) channelsUs[ch] = (uint16_t)v;
      ch++;
      tok = strtok(nullptr, " ,\r\n");
    }
    if (ch > 0) {
      lastUdpMs = millis();
      udpPacketCount++;
      sbusPending = true;
    }
  }

  uint32_t nowMs = millis();
  bool active = (lastUdpMs != 0) && (nowMs - lastUdpMs < FAILSAFE_MS);
  updateLed(active);

  if (active) {
    uint32_t elapsedUs = micros() - lastSbusUs;
    if ((sbusPending && elapsedUs >= MIN_SBUS_US) || (elapsedUs >= KEEPALIVE_SBUS_US)) {
      sendSbusFrame();
    }
  } else {
    server.handleClient();
    if (!fallbackAp) MDNS.update();
  }
}
```

---

## Part 5: Compile, Flash, and Update Over Wi-Fi

### Initial Flash (Over Stock ExpressLRS WebUI)
1. In Arduino IDE, click **Sketch → Export Compiled Binary** (`Ctrl + Alt + S`).
2. Confirm the compiled binary is **under ~490 KB** *(typically ~345 KB)*.
3. Click **Sketch → Show Sketch Folder** and locate `build/esp8266.esp8266.esp8285/WiFi_FastSBUS_Bridge.ino.bin`.
4. Open the receiver's ExpressLRS WebUI (`http://10.0.0.1`) → **Update** tab → select the `.bin` → click **Update** → click **Flash Anyway** on *Target Mismatch*.
5. Wait ~20 seconds and verify via the LED:
    - **Slow heartbeat:** Connected to your Wi-Fi network.
    - **Double-blink:** Fell back to **`RX-Rescue`** (`rescue1234`, `http://192.168.4.1`).

### Subsequent Updates (Via Built-In `/update`)
1. Export a new `.bin` in Arduino IDE (`Ctrl + Alt + S`).
2. Stop any running UDP script for >0.3 s, then open **`http://<RECEIVER_IP>/update`**.
3. Under **Firmware** *(not FileSystem)*, upload the `.bin` and wait ~15 seconds.

!!! warning "EEPROM Wi-Fi Persistence"
    Once Wi-Fi credentials are saved through the web form, they persist in EEPROM across OTA updates. Editing `DEFAULT_WIFI_SSID` in the sketch will **not** overwrite existing EEPROM credentials—to change networks, update them via the web UI (or power off / move out of range of the old network for 20 s to trigger `RX-Rescue`).

---

## Part 6: Finding the Receiver's IP

Do **not** rely on `.local` mDNS hostnames as the primary discovery mechanism. Multi-interface hosts (e.g., Wi-Fi + Ethernet), VPNs, restrictive host firewalls, and routers that drop Wi-Fi multicast frequently break `.local` resolution and UDP broadcast replies. Use the multi-adapter discovery script below—or configure a **DHCP Reservation** on your router—and connect by direct IP.

### Zero-Config Discovery Script (`find_rx.py`)
Uses Python standard libraries only, checks **all local IPv4 interfaces**, and falls back to **raw TCP probing** (avoiding OS HTTP proxy/WPAD stalls):

```python
import socket
from concurrent.futures import ThreadPoolExecutor

UDP_PORT = 4210
HOSTNAMES = ("sulimo-rx.local", "sulimo-rx")

def get_local_ipv4s() -> list[str]:
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and not ip.startswith("169.254."):
                ips.add(ip)
    except OSError:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    return sorted(ips)

def discover_udp(local_ips: list[str]) -> str | None:
    for lip in local_ips:
        prefix = ".".join(lip.split(".")[:3]) + "."
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.settimeout(0.5)
        try:
            sock.bind((lip, 0))
            sock.sendto(b"DISCOVER\n", (f"{prefix}255", UDP_PORT))
            data, _ = sock.recvfrom(256)
            text = data.decode("utf-8", errors="ignore").strip()
            if text.startswith("RX_HERE"):
                print(f"[UDP Discovery via {lip}] {text}")
                return text.split()[1]
        except OSError:
            pass
        finally:
            sock.close()
    return None

def discover_hostname() -> str | None:
    for host in HOSTNAMES:
        try:
            ip = socket.gethostbyname(host)
            print(f"[Hostname] {host} -> {ip}")
            return ip
        except socket.gaierror:
            pass
    return None

def probe_http_raw(ip: str) -> str | None:
    try:
        with socket.create_connection((ip, 80), timeout=0.6) as s:
            s.settimeout(0.6)
            s.sendall(b"GET / HTTP/1.0\r\nHost: rx\r\n\r\n")
            resp = s.recv(512).decode("utf-8", errors="ignore")
            if "Fast SBUS (200k) Bridge" in resp:
                return ip
    except OSError:
        return None
    return None

def discover_http_scan(local_ips: list[str]) -> str | None:
    for lip in local_ips:
        prefix = ".".join(lip.split(".")[:3]) + "."
        print(f"Scanning {prefix}1..254 (raw TCP)...")
        with ThreadPoolExecutor(max_workers=64) as ex:
            for hit in ex.map(probe_http_raw, [f"{prefix}{i}" for i in range(1, 255)]):
                if hit:
                    return hit
    return None

def find_rx() -> str | None:
    local_ips = get_local_ipv4s()
    print("Local interfaces:", local_ips)

    return discover_udp(local_ips) or discover_hostname() or discover_http_scan(local_ips)

if __name__ == "__main__":
    rx_ip = find_rx()
    if rx_ip:
        print(f"\n--> FOUND receiver at: http://{rx_ip} (UDP {rx_ip}:{UDP_PORT})")
    else:
        print("\nReceiver not found. Check LED (double-blink = Rescue AP) or router AP/Client Isolation.")
```

!!! tip "Router Configuration Best Practices"
    - **Permanent IP:** Add a **DHCP Reservation** (Static Lease) for `sulimo-rx` on your router so it always gets the same IP on that network while keeping DHCP active elsewhere.
    - **Stability on Wi-Fi 6/7 routers:** Use a **2.4 GHz-only SSID** with **WPA2-PSK (AES)** only—avoid WPA2/WPA3 Mixed mode and Band Steering.
    - **Connected (slow heartbeat LED) but unreachable from host:** Check for **AP / Client Isolation** (commonly enabled by default on Guest networks) or verify that the host firewall allows local subnet traffic on that adapter.

---

## Part 7: Sending Commands & Measuring Latency

### UDP Control Protocol (`<RECEIVER_IP>:4210`)
Stream UTF-8 lines at **30–100 Hz** containing up to 16 space-separated channel pulse widths in microseconds (`1000` = min, `1500` = center, `2000` = max), ordered to match your flight controller's channel map (e.g., `AETR1234`):

```text
<CH1> <CH2> <CH3> <CH4> <CH5_AUX1> [CH6..CH16]\n
```

### Channel Sweep Verification (`test_udp_sweep.py`) *(Props OFF!)*
```python
import socket
import time

TARGET = ("<RECEIVER_IP>", 4210)  # IP returned by find_rx.py
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

for _ in range(5):
    for ch1 in list(range(1200, 1801, 20)) + list(range(1800, 1199, -20)):
        sock.sendto(f"{ch1} 1500 1000 1500 1000\n".encode(), TARGET)
        time.sleep(0.03)
```

### Safe 2-Second Idle Arm Test (`test_arm_2s.py`) *(Props OFF, USB Unplugged, Battery Connected!)*
```python
import socket
import time

TARGET  = ("<RECEIVER_IP>", 4210)  # IP returned by find_rx.py
RATE_HZ = 50
DISARM  = b"1500 1500 1000 1500 1000\n"
ARM     = b"1500 1500 1000 1500 1800\n"  # Assumes AUX1 (CH5) arms between 1700-2100

def send_for(sock, msg, seconds):
    end_t = time.perf_counter() + seconds
    while time.perf_counter() < end_t:
        sock.sendto(msg, TARGET)
        time.sleep(1.0 / RATE_HZ)

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
    send_for(sock, DISARM, 1.0)  # Establish link with arm switch LOW first
    send_for(sock, ARM, 2.0)     # Arm at idle throttle (1000) for 2 s
finally:
    send_for(sock, DISARM, 1.0)  # Always disarm even on Ctrl+C
    sock.close()
```

### Typical Latency Breakdown (`Host PC → Betaflight RC Input`)
- **Wi-Fi (one-way, ½ of `ping` RTT):** ~2–4 ms on a dedicated local router; ~6–10 ms typical on shared networks *(mobile hotspots often introduce ~100 ms periodic beacon power-save spikes)*.
- **ESP8285 parse + Fast SBUS wire (`200,000` baud, 25 bytes):** ~2 ms.
- **Flight controller SBUS decode:** ~1–2 ms.
- **Estimated true PC → FC raw arrival latency:** **~5–15 ms** on a clean 2.4 GHz network *(note that polling `MSP_RC` over USB adds USB poll quantization plus Betaflight `rc_smoothing` filter delay on step changes)*.

---

## Part 8: Restoring Stock ExpressLRS (Reversible)

1. Open **ExpressLRS Configurator** on your PC.
2. Select your receiver's exact **Device Category** and **Device** target (e.g., `RadioMaster ER4 2.4GHz PWM RX`), set **Flashing Method** to **`WiFi`**, and click **Build** (`firmware.bin`).
3. Open **`http://<RECEIVER_IP>/update`** *(or `http://192.168.4.1/update` in `RX-Rescue` mode)*, upload `firmware.bin` under **Firmware**, and wait ~15 seconds.

!!! note "Hard Recovery"
    If Wi-Fi is ever unreachable (e.g., interrupted OTA or wrong Flash Mode), put the ESP8285 into ROM bootloader mode (hold the `BOOT` button or ground `GPIO 0` at power-up) and flash directly over `UART0` (`GPIO 1` TX / `GPIO 3` RX) using any 3.3V USB-to-UART adapter with ExpressLRS Configurator (`UART` mode) or Arduino IDE.

---

## Related Guides

- [The FC Link (Jetson MSP UART Architecture)](../architecture/fc-link.md)
- [Add a Drone](add-a-drone.md) · [Calibrate a Drone](calibrate-a-drone.md)
- [How to Fly a Flight Test](flight-test.md)
