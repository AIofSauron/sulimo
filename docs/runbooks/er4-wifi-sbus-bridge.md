---
description: Reflash a RadioMaster ER4 (ESP8285) receiver into a Wi-Fi UDP to Inverted Fast SBUS (200k) PC-to-drone bridge for SpeedyBee F405 Mini Betaflight bench and indoor flight.
---

# PC-to-Drone Control: RadioMaster ER4 Wi-Fi → Fast SBUS Bridge

!!! abstract "At a Glance"
    - **Goal:** Reflash a RadioMaster ER4 (`ESP8285`) ExpressLRS receiver into a **Wi-Fi → UDP → Inverted Fast SBUS (200k)** bridge for direct PC-to-Betaflight control.
    - **Hardware:** RadioMaster ER4 (`CH2 / GPIO 1`) wired to SpeedyBee F405 Mini (`SBUS(R2)` / UART2, Betaflight 4.4.2).
    - **Features:** 2.4 GHz home Wi-Fi (`http://er4.local`), automatic `ER4-Rescue` fallback AP (`192.168.4.1`), browser `/update` OTA, 300 ms `RXLOSS` failsafe, and 100% reversible back to stock ExpressLRS.
    - **Use case:** Bench testing, tethered tests, and controlled indoor/lab flight (~6–15 ms typical raw PC → Betaflight latency).

This guide documents how to reflash a **RadioMaster ER4 (`ESP8285`)** ExpressLRS receiver into a **Wi-Fi → UDP → Inverted Fast SBUS (200k)** bridge so a PC can send live RC channel commands to a **SpeedyBee F405 Mini** flight controller over a regular 2.4 GHz Wi-Fi network (while keeping PC internet access), with automatic fallback AP recovery and browser-based OTA updates.

```mermaid
flowchart LR
    PC["PC (Python UDP :4210)"] --> WIFI["2.4 GHz Wi-Fi (Home Router or ER4-Rescue AP)"]
    WIFI --> ER4["RadioMaster ER4 (ESP8285, CH2 / GPIO 1)"]
    ER4 -->|"Inverted Fast SBUS (200k 8E2)"| FC["SpeedyBee F405 Mini (SBUS(R2) / UART2)"]
```

!!! danger "Safety Requirements"
    - **Physically remove all 4 propellers** during all bench, receiver, and latency testing.
    - **Indoor / controlled use:** Wi-Fi introduces latency jitter and drops abruptly at range. Use this setup for bench testing, tethered tests, and controlled indoor/lab flight—not high-speed outdoor flight.
    - **Built-in failsafe:** If the ER4 receives no UDP packet for **300 ms**, it stops emitting SBUS frames so Betaflight triggers `RXLOSS` (`DROP`) failsafe.

---

## Hardware Overview & Wiring

| Component | Detail |
| :--- | :--- |
| **Receiver** | RadioMaster ER4 2.4GHz PWM RX (`ESP8285`, 1 MB flash, `DOUT` mode) |
| **Flight Controller** | SpeedyBee F405 Mini (`STM32F405`, Betaflight 4.4.2) |
| **Signal Protocol** | Inverted Fast SBUS (`200,000` baud, `8E2`, 25-byte frames, up to 250 Hz) |
| **UDP Control Port** | `4210` (ASCII space-separated channel values in microseconds) |

### Physical Wiring (ER4 → SpeedyBee F405 Mini)

| RadioMaster ER4 Pin | ESP8285 Pin | SpeedyBee F405 Mini Pad | Notes |
| :--- | :--- | :--- | :--- |
| **`CH2` Signal** *(Section 2, `S`)* | `GPIO 1` (`UART0 TX`) | **`SBUS(R2)`** | `SBUS(R2)` has a built-in hardware inverter |
| **`CH2` `+`** *(Middle)* | `VCC` | **`4V5`** or **`5V`** | `4V5` powers the ER4 over USB for bench testing |
| **`CH2` `-`** *(Bottom)* | `GND` | **`G`** (`GND`) | Common ground |

!!! note "Why `CH2` and not `CH1`?"
    Unlike an ESP32, the ESP8285 has its primary hardware UART (`UART0`) fixed in silicon: **`GPIO 1` (`UART0 TX`)** is wired to **`CH2`**, **`GPIO 3` (`UART0 RX`)** to **`CH3`**, and **`GPIO 0`** (normal GPIO/Boot, no UART TX) to **`CH1`**. Plugging the 3-pin servo harness into **`CH2`** routes hardware `Serial.write()` directly to the flight controller.

---

## Part 1: Configure Betaflight (`SpeedyBee F405 Mini`)

Connect the flight controller to **Betaflight Configurator**, open the **CLI** tab, and apply:

```text
serial 1 64 115200 57600 0 115200
feature -RX_MSP
feature RX_SERIAL
set serialrx_provider = SBUS
set serialrx_inverted = OFF
set serialrx_halfduplex = OFF
set sbus_baud_fast = ON
save
```

- `serial 1 64`: Enables Serial RX on **UART2** (`SBUS(R2)`).
- `serialrx_inverted = OFF`: Keeps software inversion off because the `SBUS(R2)` pad already hardware-inverts the signal.
- `sbus_baud_fast = ON`: Doubles SBUS baud rate from `100,000` to **`200,000` baud** (halving wire serialization time from `3.0 ms` to **`1.5 ms`**).
- Default channel mapping (`map AETR1234`): `CH1 = Roll`, `CH2 = Pitch`, `CH3 = Throttle`, `CH4 = Yaw`, `CH5 = AUX1 (Arm: 1700–2100)`.

---

## Part 2: Access the Stock ExpressLRS WebUI

1. Power the ER4 (via USB on `4V5` or battery) and wait **60 seconds** (or hold its physical `BOOT` button for ~10 s) until the LED blinks rapidly (= Wi-Fi mode).
2. Connect your PC or phone to:
    - **SSID:** `ExpressLRS RX`
    - **Password:** `expresslrs`
3. Open **`http://10.0.0.1`** in your browser and confirm the top header reads **`RadioMaster ER4 2.4GHz PWM RX`** (confirming it is an ESP8285 ER4).

!!! tip "If `http://10.0.0.1` fails to load"
    - **Use Edge, Firefox, or Safari** and explicitly type `http://10.0.0.1` (Chrome frequently auto-upgrades local IPs to `https://`).
    - Temporarily pause VPNs or unplug Ethernet if your LAN also uses `10.0.0.x`.
    - On a phone, toggle **Airplane Mode ON → Wi-Fi ON** so cellular data doesn't hijack the connection.
    - *(Optional)* You can enter your 2.4 GHz home Wi-Fi in the ELRS **WiFi** tab and reboot so the stock WebUI is reachable at `http://elrs_rx.local` without disconnecting your PC from the internet.

---

## Part 3: Set Up Arduino IDE for ESP8285

1. Open **Arduino IDE 2.x** → **File → Preferences** → click the icon next to **Additional boards manager URLs** and add:
    ```text
    https://arduino.esp8266.com/stable/package_esp8266com_index.json
    ```
2. Open **Boards Manager** (left sidebar), search **`esp8266`**, and install **`esp8266` by ESP8266 Community**.
3. Under **Tools**, verify these **3 required settings** before compiling:

| Arduino IDE Setting | Required Value | Why |
| :--- | :--- | :--- |
| **Board** | `Generic ESP8285 Module` | Matches the ER4 MCU |
| **Flash Mode** | **`DOUT (compatible)`** | Other modes (`DIO`/`QIO`) cause ESP8285 boot loops |
| **Flash Size** | **`1MB (FS:none OTA:~502KB)`** | Required so OTA updates fit in 1 MB internal flash |

---

## Part 4: Build the ER4 Wi-Fi → Fast SBUS Firmware

### Key Firmware Features
- **Home 2.4 GHz Wi-Fi (`WIFI_STA`) + mDNS (`http://er4.local`):** Connects to your saved 2.4 GHz network on boot so your PC keeps full internet access.
- **Automatic Fallback Access Point (`ER4-Rescue`):** If the saved Wi-Fi isn't reachable within **12 seconds** (new location, router changed, wrong password), it automatically hosts **`ER4-Rescue`** (password: **`er412345`**, IP: **`192.168.4.1`**). Both live UDP control (`192.168.4.1:4210`) and the web UI work in rescue mode.
- **Browser Wi-Fi Config (EEPROM):** Update the saved SSID and password directly from **`http://er4.local`** (or **`http://192.168.4.1`**) without recompiling.
- **Built-in Web OTA (`/update`):** Upload updated custom `.bin` files or restore stock ExpressLRS anytime from a browser.
- **Low-Latency Dispatch:** Sends inverted 200k SBUS (`USC0(UART0) |= (1 << UCTXI)`) immediately when a UDP packet arrives (rate-limited to ≥4 ms / 250 Hz max, with a 100 Hz keepalive) and pauses HTTP/mDNS handling while live UDP packets are streaming.

### Sketch (`ER4_WiFi_SBUS.ino`)
Create a new sketch saved as `ER4_WiFi_SBUS`, enter your initial 2.4 GHz Wi-Fi credentials at the top, and paste:

```cpp
#include <Arduino.h>
#include <EEPROM.h>
#include <esp8266_peri.h>
#include <ESP8266WiFi.h>
#include <WiFiUdp.h>
#include <ESP8266WebServer.h>
#include <ESP8266HTTPUpdateServer.h>
#include <ESP8266mDNS.h>

// ====== INITIAL 2.4 GHz HOME WI-FI (changeable later via Web UI) ======
const char* DEFAULT_WIFI_SSID = "YOUR_WIFI_SSID";
const char* DEFAULT_WIFI_PASS = "YOUR_WIFI_PASSWORD";
// ======================================================================

static constexpr uint32_t CONFIG_MAGIC       = 0xE4C0DE01;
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
  1500, 1500, 1000, 1500,  // CH1 Roll, CH2 Pitch, CH3 Throttle (low), CH4 Yaw
  1000, 1000, 1000, 1000,  // CH5 AUX1 (Arm = low), AUX2..4
  1500, 1500, 1500, 1500,
  1500, 1500, 1500, 1500
};

uint32_t lastUdpMs = 0;
uint32_t lastSbusUs = 0;
uint32_t udpPacketCount = 0;
bool sbusPending = false;
bool fallbackAp = false;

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
  String html = "<!doctype html><html><body style='font-family:sans-serif;max-width:460px;margin:20px auto;'>";
  html += "<h2>ER4 Wi-Fi &rarr; Fast SBUS (200k) Bridge</h2>";
  html += "<p><b>Mode:</b> " + String(fallbackAp ? "Fallback AP (ER4-Rescue)" : "Home Wi-Fi") + "<br>";
  html += "<b>IP:</b> " + (fallbackAp ? WiFi.softAPIP().toString() : WiFi.localIP().toString()) + "<br>";
  html += "<b>UDP Port:</b> " + String(UDP_PORT) + " | <b>Packets:</b> " + String(udpPacketCount) + "<br>";
  html += "<b>CH1-5:</b> " + String(channelsUs[0]) + " " + String(channelsUs[1]) + " " +
          String(channelsUs[2]) + " " + String(channelsUs[3]) + " " + String(channelsUs[4]) + "</p>";

  html += "<hr><h3>Update Home Wi-Fi (2.4 GHz)</h3>";
  html += "<form method='POST' action='/wifi'>";
  html += "SSID:<br><input name='ssid' maxlength='32' value='" + htmlEscape(cfg.ssid) + "' style='width:100%'><br><br>";
  html += "Password:<br><input name='pass' type='password' maxlength='64' style='width:100%'><br><br>";
  html += "<button type='submit'>Save Wi-Fi &amp; Reboot</button>";
  html += "</form><p style='font-size:0.85em;color:#555;'>Leave SSID blank to force ER4-Rescue AP mode.</p>";

  html += "<hr><p><a href='/update'><b>OTA Firmware Update (/update)</b></a><br>";
  html += "<small>Note: Web UI pauses while live UDP packets are streaming; stop UDP for 0.3 s to access.</small></p>";
  html += "</body></html>";
  server.send(200, "text/html", html);
}

void handleSaveWifi() {
  String newSsid = server.arg("ssid");
  String newPass = server.arg("pass");
  newSsid.trim();
  saveWifiConfig(newSsid, newPass);
  server.send(200, "text/html",
              "<h3>Saved! Rebooting...</h3><p>Wait ~12 seconds, then open <b>http://er4.local</b> "
              "(or connect to <b>ER4-Rescue</b> at <b>http://192.168.4.1</b> if unreachable).</p>");
  delay(500);
  ESP.restart();
}

void setup() {
  // Fast Inverted SBUS (200,000 baud, 8E2) on UART0 TX = GPIO 1 = ER4 CH2 -> SpeedyBee SBUS(R2)
  Serial.begin(200000, SERIAL_8E2);
  USC0(UART0) |= (1 << UCTXI);  // Hardware-invert TX line for SBUS

  loadWifiConfig();
  WiFi.setSleepMode(WIFI_NONE_SLEEP);
  WiFi.setOutputPower(20.5f);

  if (strlen(cfg.ssid) > 0) {
    WiFi.mode(WIFI_STA);
    WiFi.begin(cfg.ssid, cfg.pass);
    uint32_t startMs = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - startMs < 12000) {
      delay(100);
    }
  }

  if (WiFi.status() != WL_CONNECTED) {
    WiFi.disconnect(true);
    fallbackAp = true;
    WiFi.mode(WIFI_AP);
    WiFi.softAP("ER4-Rescue", "er412345");
  } else {
    MDNS.begin("er4");
  }

  httpUpdater.setup(&server, "/update");
  server.on("/", HTTP_GET, handleRoot);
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
2. Confirm the compiled binary is **under ~490 KB** *(typically ~340 KB)*.
3. Click **Sketch → Show Sketch Folder** and locate:
    ```text
    build\esp8266.esp8266.esp8285\ER4_WiFi_SBUS.ino.bin
    ```
4. Open the ER4's ExpressLRS WebUI (`http://10.0.0.1` or `http://elrs_rx.local`) → **Update** tab → select `ER4_WiFi_SBUS.ino.bin` → click **Update**.
5. Click **Flash Anyway** when ExpressLRS displays a **Target Mismatch** warning.
6. Wait ~15 seconds for reboot.

!!! note "The ER4 LED stays OFF after flashing"
    This is normal—our custom sketch intentionally does not drive the receiver's LED pin. Verify boot by loading **`http://er4.local`** (on your home Wi-Fi) or checking for **`ER4-Rescue`** (`http://192.168.4.1`).

### Subsequent Updates (Via Built-In `/update`)
1. Export a new `.bin` in Arduino IDE (`Ctrl + Alt + S`).
2. Stop any running UDP script for >0.3 s, then open **`http://<ER4-IP>/update`** *(or `http://er4.local/update` / `http://192.168.4.1/update`)*.
3. Under **Firmware** *(top file picker—not FileSystem)*, choose the `.bin` and click **Update**.

### Changing Wi-Fi Networks Later (No Recompiling)
- **While on current Wi-Fi:** Open `http://<ER4-IP>` → enter the new 2.4 GHz SSID & Password → **Save Wi-Fi & Reboot**.
- **If the old Wi-Fi is unavailable:** Power the ER4 and wait **12 seconds** → connect to **`ER4-Rescue`** (`er412345`) → open **`http://192.168.4.1`** → enter the new Wi-Fi credentials → **Save Wi-Fi & Reboot**.

---

## Part 6: Sending Control Commands from PC (Python)

### UDP Packet Format
Send UTF-8 ASCII lines to **`<ER4-IP>:4210`** at **30–100 Hz** with up to 16 space-separated channel pulse widths in microseconds (`1000` = min, `1500` = center, `2000` = max):

```text
<CH1_Roll> <CH2_Pitch> <CH3_Throttle> <CH4_Yaw> <CH5_AUX1_Arm> [CH6..CH16]\n
```

### Verification Script (`test_er4_udp.py`)
Open **Betaflight Configurator → Receiver** tab *(all 4 props OFF)* and run:

```python
import socket
import time

TARGET = ("er4.local", 4210)  # Or replace with the exact IP shown on http://er4.local
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

print("Sweeping Roll (CH1) for ~10 seconds...")
for _ in range(5):
    for roll in list(range(1200, 1801, 20)) + list(range(1800, 1199, -20)):
        msg = f"{roll} 1500 1000 1500 1000\n".encode()
        sock.sendto(msg, TARGET)
        time.sleep(0.03)  # ~33 Hz

print("Done — Betaflight will enter RXLOSS failsafe after 300 ms.")
```

---

## Part 7: Measuring Latency

### 1. Wi-Fi Network Hop (`ping`)
```powershell
ping -n 30 <ER4-IP>
```
Divide RTT by 2 for approximate one-way Wi-Fi latency. *(Phone hotspots typically exhibit ~100 ms periodic beacon/power-save spikes; a dedicated 2.4 GHz router or USB Wi-Fi dongle connected to `ER4-Rescue` yields much lower jitter.)*

### 2. End-to-End Benchmark (`PC → Wi-Fi → ER4 → Fast SBUS → Betaflight`)
Close Betaflight Configurator *(all 4 props OFF)*, install `pyserial` (`pip install pyserial`), and run:

```python
import serial
import socket
import struct
import time
import statistics

FC_COM_PORT = "COM6"            # SpeedyBee FC COM port
ER4_TARGET  = ("er4.local", 4210)  # Or exact ER4 IP
TRIALS      = 30
MSP_RC_REQ  = b"$M<\x00\x69\x69"   # MSP v1 MSP_RC (cmd 105)

def send_ch1(sock, ch1):
    sock.sendto(f"{ch1} 1500 1000 1500 1000\n".encode(), ER4_TARGET)

def read_fc_ch1(ser):
    ser.reset_input_buffer()
    ser.write(MSP_RC_REQ)
    if ser.read(3) != b"$M>":
        return None
    meta = ser.read(2)
    if len(meta) < 2:
        return None
    length, cmd = meta[0], meta[1]
    payload = ser.read(length)
    crc = ser.read(1)
    if len(payload) != length or len(crc) != 1 or cmd != 105 or length < 2:
        return None
    return struct.unpack("<H", payload[0:2])[0]

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
ser  = serial.Serial(FC_COM_PORT, 115200, timeout=0.05)

for _ in range(25):
    send_ch1(sock, 1200)
    time.sleep(0.02)

latencies_ms = []
target = 1800

for i in range(TRIALS):
    prev = 1200 if target == 1800 else 1800
    for _ in range(10):
        send_ch1(sock, prev)
        time.sleep(0.015)

    t0 = time.perf_counter()
    send_ch1(sock, target)
    last_udp = t0

    while True:
        now = time.perf_counter()
        if now - last_udp >= 0.014:
            send_ch1(sock, target)
            last_udp = now

        val = read_fc_ch1(ser)
        if val is not None:
            if (target == 1800 and val >= 1550) or (target == 1200 and val <= 1450):
                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(dt_ms)
                print(f"Trial {i+1:02d}: {dt_ms:.2f} ms (FC read {val})")
                break
        if now - t0 > 0.5:
            print(f"Trial {i+1:02d}: TIMEOUT")
            break

    target = 1200 if target == 1800 else 1800

ser.close()
sock.close()

if latencies_ms:
    latencies_ms.sort()
    p95 = latencies_ms[int(0.95 * (len(latencies_ms) - 1))]
    print("\n=== End-to-End Latency (incl. Betaflight rc_smoothing + 100Hz MSP poll) ===")
    print(f"Min:    {min(latencies_ms):.2f} ms")
    print(f"Median: {statistics.median(latencies_ms):.2f} ms")
    print(f"Mean:   {statistics.mean(latencies_ms):.2f} ms")
    print(f"P95:    {p95:.2f} ms")
    print(f"Max:    {max(latencies_ms):.2f} ms")
```

### Expected Raw Latency Breakdown (`PC → Betaflight RC Input`)
- **Wi-Fi (one-way):** ~3 ms (clear) / ~6–10 ms (typical)
- **ER4 UDP parse + Fast SBUS wire (200k baud, 25 bytes):** ~2 ms
- **Betaflight SBUS decode:** ~1–2 ms
- **Estimated true PC → Betaflight arrival:** **~6–7 ms best case**, **~10–15 ms typical** *(note that `MSP_RC` readback adds ~10 ms USB poll quantization + ~8–10 ms `rc_smoothing` filter lag on step changes)*.

---

## Part 8: Restoring Stock ExpressLRS (100% Reversible)

1. Open **ExpressLRS Configurator** on your PC.
2. Select:
    - **Device Category:** `RadioMaster 2.4 GHz`
    - **Device:** `RadioMaster ER4 2.4GHz PWM RX`
    - **Flashing Method:** `WiFi`
3. Click **Build** *(generates `firmware.bin`)*.
4. Open **`http://<ER4-IP>/update`** *(or `http://192.168.4.1/update` in `ER4-Rescue` mode)*, upload `firmware.bin` under **Firmware**, and wait ~15 seconds.

!!! note "Hard Recovery"
    Even if a bad custom sketch ever disables Wi-Fi, the ER4 has a physical **`BOOT` button** and exposed 2.54 mm UART pins (`CH2 = TX`, `CH3 = RX`, `+`, `-`). Hold `BOOT` while powering the ER4 via any 3.3V USB-to-UART adapter (`esptool` / ExpressLRS Configurator `UART` mode) to reflash stock firmware directly.

---

## Related Guides

- [The FC Link (Jetson MSP UART Architecture)](../architecture/fc-link.md)
- [Add a Drone](add-a-drone.md) · [Calibrate a Drone](calibrate-a-drone.md)
- [How to Fly a Flight Test](flight-test.md)
