/*
  ESP32-S3 Bot Console Firmware
  --------------------------------------------------------------------------
  All-WiFi: 4-mic array, talking
  to the "Bot Console" PyQt app over a single TCP connection (see
  ../../app/protocol.py). No Bluetooth.

  Wiring:
    Bus A (MIC0 + MIC1):
      BCLK_A / SCK  -> GPIO 5
      WS_A / LRCLK  -> GPIO 6
      SD_A          -> GPIO 7
    Bus B (MIC2 + MIC3):
      BCLK_B / SCK  -> GPIO 8
      WS_B / LRCLK  -> GPIO 9
      SD_B          -> GPIO 10

  Each mic pair has its OWN independent clock lines. This avoids the
  earlier design where both pairs shared one BCLK/WS - sharing meant only
  one I2S peripheral could ever be the electrical master at a time, which
  is what caused hangs/silence when switching mics. With two fully
  separate buses, both I2S peripherals (I2S_NUM_0 and I2S_NUM_1) run
  continuously as independent masters from boot, and selecting a mic just
  picks which bus/slot to read - no reconfiguration, no teardown, no
  contention.

  Audio bandwidth: the mic capture rate (SAMPLE_RATE, 20kHz - raised from 16kHz for finer
  GCC-PHAT time resolution, see app/gcc_phat.py) is decimated 2:1 down to
  10kHz / 16-bit mono for live playback (~20KB/s). Wi-Fi has plenty of room
  for more: set AUDIO_DECIMATION 1 for 20kHz (and AUDIO_SAMPLE_RATE = 20000
  in app/protocol.py). The GCC-PHAT capture path (USBRECORD, over USB
  Serial) streams all 4 channels continuously and genuinely
  simultaneously for GCC_PHAT_STREAM_DURATION_SEC (4s), decimated to
  GCC_PHAT_STREAM_SAMPLE_RATE (~5kHz) to fit real-time within USB
  Serial's throughput - see streamAllMicsOverSerial() near the bottom of
  this file.

  Join the "BotConsole" Wi-Fi network (password in WIFI_AP_PASSWORD below),
  then connect the Bot Console app (see ../../README.md) to 192.168.4.1 for telemetry, bot controls
  (CLK/ACLK/STOP/TEST), and per-mic live audio (MIC0..MIC3 / MICSTOP).

  Required libraries: none extra - WiFi / ESPmDNS ship with the ESP32
  Arduino core.
*/

#include "driver/i2s.h"
#include "driver/gpio.h"
#include "soc/i2s_periph.h"   // i2s_periph_signal[]: GPIO-matrix signal ids per I2S port
#include "esp_rom_gpio.h"     // esp_rom_gpio_connect_in/out_signal
#include "soc/gpio_periph.h"  // GPIO_PIN_MUX_REG[]
#include "soc/io_mux_reg.h"   // PIN_INPUT_ENABLE
#include <WiFi.h>
#include <ESPmDNS.h>

// ---------------- Pin map ----------------
// Bus A: MIC0 + MIC1 (its own dedicated clock lines)
#define BCLK_A_PIN  5
#define WS_A_PIN    6
#define SD_A_PIN    7
// Bus B: MIC2 + MIC3 (its own separate, independent clock lines)
#define BCLK_B_PIN  15
#define WS_B_PIN    16
#define SD_B_PIN    17

// ---------------- Audio settings ----------------
// 20kHz instead of 16kHz for better GCC-PHAT time-delay resolution: this
// array's mic spacing is tiny (2.15cm), so max inter-mic delay is only
// ~63 microseconds - about 1.25 samples at 16kHz vs. ~1.6 at 20kHz. Both
// still need sub-sample interpolation in the GCC-PHAT code (see
// app/gcc_phat.py) to get a usable angle out of that; 20kHz just gives
// the interpolation a slightly less coarse starting point.
#define SAMPLE_RATE   20000  // I2S mic capture rate
#define AUDIO_DECIMATION 2   // capture rate / this = rate actually sent over Wi-Fi for live playback (10kHz)
// Most I2S MEMS mics (INMP441 / ICS-43434 / SPH0645 etc.) send 24-bit
// samples left-justified in a 32-bit frame. Shifting right by 14 gives
// a reasonable 16-bit PCM level for most of these parts. If audio is
// too quiet/loud/clipped, tune this (try values from 8 to 16).
#define SAMPLE_SHIFT  14
// Saturate instead of letting the cast wrap around: with SAMPLE_SHIFT 14 any
// input above about -12 dBFS exceeds int16 and a plain cast turns it into
// loud crackle. If loud sounds still distort, raise SAMPLE_SHIFT to 16.
static inline int16_t toPcm16(int32_t shifted) {
  if (shifted > 32767) return 32767;
  if (shifted < -32768) return -32768;
  return (int16_t)shifted;
}

// ESP32-S3 boards commonly use native USB-CDC for Serial, which buffers
// output rather than shifting it out immediately like a UART bridge
// chip does. If a crash/reset happens shortly after a plain println(),
// that text can still be sitting in the CDC buffer and never make it
// out - so the log looks like it stopped one step earlier than it
// really did. Route every setup() milestone through this so the log
// always reflects the true last completed step.
void logStep(const String &msg) {
  Serial.println(msg);
  Serial.flush();
}

// DIAGNOSTIC: set to true to swap which I2S peripheral drives which
// physical mic pair, WITHOUT changing any wiring. If the -1/dead
// reading follows the physical pins after swapping -> it's a wiring
// or mic hardware fault. If it follows I2S_NUM_0 itself (moves to
// whichever mics are now on port 0) -> it's a peripheral/driver issue.
// Only meaningful with SYNC_I2S_BUSES 0: in synchronized mode I2S_NUM_0
// is always the clock master for ALL 4 mics (bus A directly, bus B via
// the GPIO matrix), so there is nothing to swap.
#define SWAP_I2S_PORTS_FOR_DIAGNOSIS false

// TDOA needs all 4 mics sampled on ONE clock. Two independent I2S masters
// (the old design) give an arbitrary, unknown A-vs-B offset - milliseconds,
// versus the ~63us (1.25 samples @ 20kHz) maximum real delay across this
// array - so cross-bus pairs (FL-RL, FL-RR, ...) were effectively random.
// With this set to 1:
//   * I2S_NUM_0 is the only clock master. Its BCLK/WS are output on bus
//     A's pins (4/5) AND, through the GPIO matrix, on bus B's pins (12/13),
//     so every mic is clocked by the very same signal.
//   * I2S_NUM_1 runs as a SLAVE on that same BCLK/WS and only reads
//     bus B's data line.
//   * Recording starts both ports on the same frame (slave first, then
//     master) - see startBusesInSync().
// Set to 0 to get the old independent-bus behaviour back.
#define SYNC_I2S_BUSES 1  // 0 = original independent buses (live mic audio known-good). 1 = one shared clock for TDOA (check the "Sync probe" lines in the boot log)
#if SYNC_I2S_BUSES && SWAP_I2S_PORTS_FOR_DIAGNOSIS
#error "SWAP_I2S_PORTS_FOR_DIAGNOSIS only applies with SYNC_I2S_BUSES 0"
#endif

// CH201 ultrasonic isn't on this board at all - its field (us_cm) is
// simply never added to the JSON below, so the console shows "--" for
// it, i.e. "not connected".

// ---------------- Independent dual I2S buses (both run continuously) ----------------
// Which I2S port (if any) is currently being read for live audio
// playback. The telemetry task's mic-level metering checks this before
// doing its own reads, so it never steals DMA samples out from under an
// active playback stream. (i2s_port_t)-1 is the "nothing playing" sentinel.
volatile i2s_port_t streamingPort = (i2s_port_t)-1;
// Which logical mic channel (0-3) the console asked to hear, -1 for none,
// or -2 for "all 4 at once" (MICALL - a bandwidth stress-test/diagnostic
// mode: 4 channels of 10kHz/16-bit needs ~80KB/s, likely near or above
// what the link can sustain, so packet loss/glitching there is expected and
// is the point of the mode). Set by the MIC0../MICALL/MICSTOP
// commands, read by loop().
volatile int activeAudioChannel = -1;
#define AUDIO_CHANNEL_ALL (-2)
// Set while MICALL is active, so mic-level metering (which otherwise only
// tracks one busy port via streamingPort) knows both ports are in use.
volatile bool allMicsStreaming = false;

// 4-mic simultaneous recording (see recordAndTransfer()). Set by the
// RECORD/STOPREC console commands, acted on by loop(); recordingActive tells
// the telemetry task's mic-level metering to back off entirely (both I2S
// ports are in use for the recording, not just one).
volatile bool recordRequested = false;
#define RECORD_DURATION_SEC 4
#define RECORD_CAP_SAMPLES 40000
#define RECORD_MIN_RATE 2000
#define RECORD_MAX_RATE 44100
volatile uint32_t pendingRecordRate = SAMPLE_RATE;  // set by the RECORD command
uint32_t recordRate = SAMPLE_RATE;                  // rate of the capture in progress

volatile bool stopRecordRequested = false;
volatile bool recordingActive = false;
// Triggered by "USBRECORD" over USB Serial - streams a longer,
// continuously-captured 4-mic recording for GCC-PHAT rather than
// buffering to RAM first - see streamAllMicsOverSerial().
volatile bool serialRecordRequested = false;

// I2S DMA ring per port. The mics run all the time, so when nobody is reading
// this ring sits full of the most recent (pre-command) audio - a recording
// must drain all of it before keeping samples (see captureAllMics()).
#define I2S_DMA_BUF_COUNT 8
#define I2S_DMA_BUF_LEN   256  // frames per DMA buffer
#define I2S_DMA_RING_FRAMES (I2S_DMA_BUF_COUNT * I2S_DMA_BUF_LEN)

bool i2sInstallPort(i2s_port_t port, int bclkPin, int wsPin, int dataPin) {
  i2s_config_t cfg = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format = I2S_CHANNEL_FMT_RIGHT_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = I2S_DMA_BUF_COUNT,
    .dma_buf_len = I2S_DMA_BUF_LEN,
    .use_apll = false,
    .tx_desc_auto_clear = false,
    .fixed_mclk = 0
  };
  i2s_pin_config_t pins = {
    .mck_io_num = I2S_PIN_NO_CHANGE, // these mics don't need MCLK - disable auto pin assignment
    .bck_io_num = bclkPin,
    .ws_io_num = wsPin,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num = dataPin
  };
  if (i2s_driver_install(port, &cfg, 0, NULL) != ESP_OK) return false;
  if (i2s_set_pin(port, &pins) != ESP_OK) {
    i2s_driver_uninstall(port);
    return false;
  }
  i2s_zero_dma_buffer(port);
  return true;
}

// Installs both I2S ports so that ONE clock drives all four mics (see
// SYNC_I2S_BUSES above). Layout after this returns:
//   I2S_NUM_0 : master RX, BCLK/WS out on BCLK_A_PIN/WS_A_PIN, data in on
//               SD_A_PIN (bus A -> channels 0/1). The same BCLK/WS signals
//               are also routed out of BCLK_B_PIN/WS_B_PIN for bus B's mics.
//   I2S_NUM_1 : slave RX, BCLK/WS taken from BCLK_A_PIN/WS_A_PIN (the
//               master's own output, read back through the GPIO matrix),
//               data in on SD_B_PIN (bus B -> channels 2/3).
// Neither port is left running in a defined phase relationship yet -
// call startBusesInSync() before any capture that cares about timing.
bool i2sInstallSyncedBuses() {
  i2s_config_t masterCfg = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format = I2S_CHANNEL_FMT_RIGHT_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = I2S_DMA_BUF_COUNT,
    .dma_buf_len = I2S_DMA_BUF_LEN,
    .use_apll = false,
    .tx_desc_auto_clear = false,
    .fixed_mclk = 0
  };
  i2s_config_t slaveCfg = masterCfg;
  slaveCfg.mode = (i2s_mode_t)(I2S_MODE_SLAVE | I2S_MODE_RX);

  i2s_pin_config_t pinsA = {
    .mck_io_num = I2S_PIN_NO_CHANGE,
    .bck_io_num = BCLK_A_PIN,
    .ws_io_num = WS_A_PIN,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num = SD_A_PIN
  };
  // Slave: only the data pin goes through i2s_set_pin. Its clock inputs are
  // wired by hand below, because i2s_set_pin() would reconfigure the clock
  // pins as plain inputs - and those pins are driven by the master.
  i2s_pin_config_t pinsB = {
    .mck_io_num = I2S_PIN_NO_CHANGE,
    .bck_io_num = I2S_PIN_NO_CHANGE,
    .ws_io_num = I2S_PIN_NO_CHANGE,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num = SD_B_PIN
  };

  if (i2s_driver_install(I2S_NUM_0, &masterCfg, 0, NULL) != ESP_OK) return false;
  if (i2s_set_pin(I2S_NUM_0, &pinsA) != ESP_OK) return false;
  if (i2s_driver_install(I2S_NUM_1, &slaveCfg, 0, NULL) != ESP_OK) return false;
  if (i2s_set_pin(I2S_NUM_1, &pinsB) != ESP_OK) return false;

  // 1) Slave listens to the master's clock where the master outputs it
  //    (BCLK_A_PIN / WS_A_PIN). Those pads were configured output-only by
  //    the driver, so turn on their INPUT buffer as well.
  //    Do NOT use gpio_set_direction(..., GPIO_MODE_INPUT_OUTPUT) here: its
  //    output-enable step reconnects the pad to plain GPIO output, which
  //    unplugs the I2S master's BCLK/WS from the pin - every mic then loses
  //    its clock and all four channels go silent. gpio_input_enable() only
  //    sets the input buffer; the output routing is re-asserted anyway below.
  PIN_INPUT_ENABLE(GPIO_PIN_MUX_REG[BCLK_A_PIN]);  // gpio_input_enable() is private in IDF 4.4
  PIN_INPUT_ENABLE(GPIO_PIN_MUX_REG[WS_A_PIN]);
  esp_rom_gpio_connect_out_signal(BCLK_A_PIN, i2s_periph_signal[I2S_NUM_0].m_rx_bck_sig, false, false);
  esp_rom_gpio_connect_out_signal(WS_A_PIN, i2s_periph_signal[I2S_NUM_0].m_rx_ws_sig, false, false);
  esp_rom_gpio_connect_in_signal(BCLK_A_PIN, i2s_periph_signal[I2S_NUM_1].s_rx_bck_sig, false);
  esp_rom_gpio_connect_in_signal(WS_A_PIN, i2s_periph_signal[I2S_NUM_1].s_rx_ws_sig, false);

  // 2) Bus B's mics get the SAME master BCLK/WS, via two extra output pads.
  gpio_set_direction((gpio_num_t)BCLK_B_PIN, GPIO_MODE_OUTPUT);
  gpio_set_direction((gpio_num_t)WS_B_PIN, GPIO_MODE_OUTPUT);
  esp_rom_gpio_connect_out_signal(BCLK_B_PIN, i2s_periph_signal[I2S_NUM_0].m_rx_bck_sig, false, false);
  esp_rom_gpio_connect_out_signal(WS_B_PIN, i2s_periph_signal[I2S_NUM_0].m_rx_ws_sig, false, false);
  gpio_set_drive_capability((gpio_num_t)BCLK_A_PIN, GPIO_DRIVE_CAP_0);
  gpio_set_drive_capability((gpio_num_t)WS_A_PIN,   GPIO_DRIVE_CAP_0);
  gpio_set_drive_capability((gpio_num_t)BCLK_B_PIN, GPIO_DRIVE_CAP_0);
  gpio_set_drive_capability((gpio_num_t)WS_B_PIN,   GPIO_DRIVE_CAP_0);
  return true;
}

// (Re)starts both ports so they begin capturing on the SAME frame: stop
// both (which also flushes their DMA rings), start the slave first - it
// has no clock yet, so it just arms and waits - then start the master,
// whose first WS edge starts both ports' first frame together. Without
// this, two free-running DMA rings hold data from different instants and
// sample N of bus A is NOT simultaneous with sample N of bus B.
// No-op when SYNC_I2S_BUSES is 0 (independent buses can't be aligned).
void startBusesInSync() {
#if SYNC_I2S_BUSES
  i2s_stop(I2S_NUM_0);
  i2s_stop(I2S_NUM_1);
  i2s_zero_dma_buffer(I2S_NUM_0);
  i2s_zero_dma_buffer(I2S_NUM_1);
  i2s_start(I2S_NUM_1);
  i2s_start(I2S_NUM_0);
#endif
}

// Blocks until exactly `bytes` have been read from `port` (i2s_read can
// legitimately return fewer). Reading both buses in equal, fixed-size
// pieces is what keeps "sample N of bus A" paired with "sample N of bus B"
// - the old variable-length reads let the two streams drift apart by
// however many samples one read returned more than the other.
bool i2sReadExact(i2s_port_t port, uint8_t* dst, size_t bytes) {
  size_t got = 0;
  int stalls = 0;
  while (got < bytes) {
    size_t n = 0;
    esp_err_t r = i2s_read(port, dst + got, bytes - got, &n, pdMS_TO_TICKS(100));
    if (r != ESP_OK) return false;
    got += n;
    if (n == 0 && ++stalls > 5) return false; // no clock / dead bus
  }
  return true;
}

// Channels 2 (RL) and 3 (RR) are physically swapped on bus B relative to
// a plain "slot 0 = first channel" assumption. slotForChannel() and
// channelForSlot() are exact inverses of each other and are the ONLY
// place this swap is encoded - every I2S demux path (single-mic
// streaming, MICALL, and onboard recording) goes through one or the
// other, so the fix applies everywhere consistently.
int slotForChannel(int ch) {
  if (ch == 2) return 1;
  if (ch == 3) return 0;
  return ch % 2;
}

int channelForSlot(int busBaseChannel, int slot) {
  if (busBaseChannel == 2) {
    return (slot == 0) ? 3 : 2;
  }
  return busBaseChannel + slot;
}

// Both buses are installed once at boot and run continuously as
// independent masters - no switching, no teardown, no shared-clock
// contention. Channel select just picks which port/slot to read.
void getPortAndSlotForChannel(int ch, i2s_port_t &outPort, int &outSlot) {
#if SWAP_I2S_PORTS_FOR_DIAGNOSIS
  outPort = (ch < 2) ? I2S_NUM_1 : I2S_NUM_0; // swapped for diagnosis
#else
  outPort = (ch < 2) ? I2S_NUM_0 : I2S_NUM_1; // normal
#endif
  outSlot = slotForChannel(ch);
}

// ============================================================================
// Wi-Fi (TCP) link to the Bot Console app (see ../../app/protocol.py for the
// authoritative copy of this contract - keep both in sync if either changes).
//
// One TCP server on NET_PORT. ESP32 -> host is a stream of frames
//   [1 byte type][uint16 LE length][payload]
// Host -> ESP32 is newline-terminated text commands (+ a "PING" every 2s).
// ============================================================================

// 1 = ESP32 creates its own Wi-Fi network (no router needed; ESP32 is at
//     192.168.4.1). 0 = ESP32 joins your router (fill in STA settings).
#define WIFI_AP_MODE      0
#define WIFI_AP_SSID      "BotConsole"
#define WIFI_AP_PASSWORD  "botconsole123"   // min 8 characters
#define WIFI_STA_SSID     "demowifi_yash"   // must be the same network as the Pico (was "demowifi")
#define WIFI_STA_PASSWORD "12345678"
#define NET_HOSTNAME      "botconsole"      // STA mode: reachable as botconsole.local
#define NET_PORT          8888
#define NET_IDLE_TIMEOUT_MS 6000            // drop a client that sent nothing (not even PING) this long

#define FRAME_TELEMETRY 0
#define FRAME_AUDIO     1
#define FRAME_RECORDING 2
#define NET_MAX_PAYLOAD 4400  // fits one 4-channel x 512-frame recording block (4*(5+1024)=4116)

WiFiServer netServer(NET_PORT);
WiFiClient netClient;
SemaphoreHandle_t netMutex = nullptr;   // serialises writers (telemetry task + loop())
volatile bool netBulkBusy = false;      // a bulk recording transfer owns the link; telemetry stays quiet

bool netIsConnected() {
  return netClient && netClient.connected();
}

// Sends one frame. Blocking write = natural TCP back-pressure. On any write
// failure the client is dropped and the host sees a disconnect.
bool netSendFrame(uint8_t type, const uint8_t* data, size_t len) {
  if (len > NET_MAX_PAYLOAD || netMutex == nullptr) return false;
  static uint8_t buf[3 + NET_MAX_PAYLOAD];
  bool ok = false;
  xSemaphoreTake(netMutex, portMAX_DELAY);
  if (netIsConnected()) {
    buf[0] = type;
    buf[1] = (uint8_t)(len & 0xFF);
    buf[2] = (uint8_t)((len >> 8) & 0xFF);
    memcpy(buf + 3, data, len);
    ok = netClient.write(buf, 3 + len) == 3 + len;
    if (!ok) netClient.stop();
  }
  xSemaphoreGive(netMutex);
  return ok;
}

void sendNetLine(const String &line) {
  if (!netIsConnected()) return;
  netSendFrame(FRAME_TELEMETRY, (const uint8_t*)line.c_str(), line.length());
}

// Live audio frame (carried inside a FRAME_AUDIO frame):
//   [1 byte channel][1 byte per-channel sequence, wraps at 256]
//   [2 bytes LE payload length][payload]
// Same layout as the old BLE audio notification; the host still uses the
// sequence number to count gaps.
#define AUDIO_FRAME_PAYLOAD 512

uint8_t audioSeq[4] = {0, 0, 0, 0};

void sendNetAudio(uint8_t channel, const uint8_t* data, size_t len) {
  if (!netIsConnected()) return;
  static uint8_t frame[4 + AUDIO_FRAME_PAYLOAD];
  for (size_t offset = 0; offset < len; offset += AUDIO_FRAME_PAYLOAD) {
    size_t n = min((size_t)AUDIO_FRAME_PAYLOAD, len - offset);
    frame[0] = channel;
    frame[1] = audioSeq[channel]++;
    frame[2] = (uint8_t)(n & 0xFF);
    frame[3] = (uint8_t)((n >> 8) & 0xFF);
    memcpy(frame + 4, data + offset, n);
    if (!netSendFrame(FRAME_AUDIO, frame, 4 + n)) return;
  }
}

// Bulk transfer of the 4-mic recording. TCP is reliable and in-order, so no
// retry/MTU logic is needed - just push slices; false means the link died.
#define NET_BULK_CHUNK NET_MAX_PAYLOAD
bool sendNetRecording(const uint8_t* data, size_t len) {
  for (size_t offset = 0; offset < len; offset += NET_BULK_CHUNK) {
    size_t n = min((size_t)NET_BULK_CHUNK, len - offset);
    if (!netSendFrame(FRAME_RECORDING, data + offset, n)) return false;
  }
  return true;
}

void handleBotCommand(const String &cmd) {
  if (cmd == "PING") return;  // keep-alive only
  Serial.print("Command received: ");
  Serial.println(cmd);
  if (cmd == "MIC0") {
    activeAudioChannel = 0;
  } else if (cmd == "MIC1") {
    activeAudioChannel = 1;
  } else if (cmd == "MIC2") {
    activeAudioChannel = 2;
  } else if (cmd == "MIC3") {
    activeAudioChannel = 3;
  } else if (cmd == "MICALL") {
    activeAudioChannel = AUDIO_CHANNEL_ALL;
  } else if (cmd == "MICSTOP") {
    activeAudioChannel = -1;
  } else if (cmd.startsWith("RECORD")) {
    long r = cmd.substring(6).toInt();  // "RECORD" or "RECORD 44100"
    pendingRecordRate = (r >= RECORD_MIN_RATE && r <= RECORD_MAX_RATE) ? (uint32_t)r : (uint32_t)SAMPLE_RATE;
    recordRequested = true;
  } else if (cmd == "STOPREC") {
    stopRecordRequested = true;
  }
  // TODO: wire up the drive motor pins and act on these. Left as stubs
  // since this sketch doesn't know the motor driver wiring yet.
  else if (cmd == "CLK") {
    // TODO: drive clockwise rotation
  } else if (cmd == "ACLK") {
    // TODO: drive anticlockwise rotation
  } else if (cmd == "STOP") {
    // TODO: stop motors
  } else if (cmd == "TEST") {
    // TODO: run a self-test routine
  }
}

// Runs on core 0: accepts the console (a new connection replaces a stale
// one), reads its commands, and drops it if it goes silent.
void netTask(void *pvParameters) {
  String line;
  bool wasConnected = false;
  unsigned long lastRxMs = 0;
  unsigned long lastStatusMs = 0;

  for (;;) {
    // Periodic Wi-Fi status line, so the Serial Monitor shows something
    // even if it was opened after the boot messages went by.
    // Skipped while recording: USBRECORD streams binary audio over this same
    // Serial port, and a stray text line would corrupt it.
    if (millis() - lastStatusMs >= 5000 && !recordingActive) {
      lastStatusMs = millis();
#if WIFI_AP_MODE
      Serial.printf("[WiFi] Status: access point '%s' at %s, %d device(s) joined, console %s\n",
                    WIFI_AP_SSID, WiFi.softAPIP().toString().c_str(), WiFi.softAPgetStationNum(),
                    netIsConnected() ? "CONNECTED" : "not connected");
#else
      if (WiFi.status() == WL_CONNECTED) {
        Serial.printf("[WiFi] Status: connected to '%s', IP %s, console %s\n",
                      WIFI_STA_SSID, WiFi.localIP().toString().c_str(),
                      netIsConnected() ? "CONNECTED" : "not connected");
      } else {
        Serial.printf("[WiFi] Status: NOT connected to '%s' - still attempting...\n", WIFI_STA_SSID);
      }
#endif
    }

    WiFiClient incoming = netServer.accept();
    if (incoming) {
      xSemaphoreTake(netMutex, portMAX_DELAY);
      if (netClient) netClient.stop();
      netClient = incoming;
      netClient.setNoDelay(true);
      xSemaphoreGive(netMutex);
      line = "";
      lastRxMs = millis();
      wasConnected = true;
      for (int i = 0; i < 4; i++) audioSeq[i] = 0;
      Serial.println("Console connected");
    }

    if (netIsConnected()) {
      while (netClient.available() > 0) {
        char c = (char)netClient.read();
        lastRxMs = millis();
        if (c == '\n') {
          line.trim();
          if (line.length() > 0) handleBotCommand(line);
          line = "";
        } else if (line.length() < 64) {
          line += c;
        }
      }
      if (millis() - lastRxMs > NET_IDLE_TIMEOUT_MS) {
        Serial.println("Console timed out - dropping");
        xSemaphoreTake(netMutex, portMAX_DELAY);
        netClient.stop();
        xSemaphoreGive(netMutex);
      }
    }

    if (wasConnected && !netIsConnected()) {
      wasConnected = false;
      Serial.println("Console disconnected");
      activeAudioChannel = -1;
      allMicsStreaming = false;
    }
    vTaskDelay(pdMS_TO_TICKS(5));
  }
}

// Prints Wi-Fi state changes as they happen (runs on the Wi-Fi event task),
// so connects/drops/reconnects after boot show up on Serial too.
void onWiFiEvent(WiFiEvent_t event) {
  switch (event) {
    case ARDUINO_EVENT_WIFI_AP_START:
      Serial.println("[WiFi] Access point started");
      break;
    case ARDUINO_EVENT_WIFI_AP_STACONNECTED:
      Serial.printf("[WiFi] A device joined the access point (%d connected)\n", WiFi.softAPgetStationNum());
      break;
    case ARDUINO_EVENT_WIFI_AP_STADISCONNECTED:
      Serial.printf("[WiFi] A device left the access point (%d connected)\n", WiFi.softAPgetStationNum());
      break;
    case ARDUINO_EVENT_WIFI_STA_CONNECTED:
      Serial.println("[WiFi] Connected to router, waiting for IP address...");
      break;
    case ARDUINO_EVENT_WIFI_STA_GOT_IP:
      Serial.println(String("[WiFi] Connected to Wi-Fi! IP address: ") + WiFi.localIP().toString());
      break;
    case ARDUINO_EVENT_WIFI_STA_DISCONNECTED:
      Serial.println("[WiFi] Disconnected from Wi-Fi - attempting to reconnect...");
      break;
    default:
      break;
  }
}

void setupNet() {
  netMutex = xSemaphoreCreateMutex();
  WiFi.onEvent(onWiFiEvent);

#if WIFI_AP_MODE
  logStep(String("[WiFi] Attempting to start access point '") + WIFI_AP_SSID + "'...");
  WiFi.mode(WIFI_AP);
  WiFi.setSleep(false);  // modem sleep adds latency/jitter to live audio
  if (WiFi.softAP(WIFI_AP_SSID, WIFI_AP_PASSWORD)) {
    logStep(String("[WiFi] Access point '") + WIFI_AP_SSID + "' is up. Join it, then connect the console to " + WiFi.softAPIP().toString());
  } else {
    logStep("[WiFi] FAILED to start access point (password must be at least 8 characters)");
  }
#else
  logStep(String("[WiFi] Attempting to connect to '") + WIFI_STA_SSID + "'...");
  WiFi.mode(WIFI_STA);
  WiFi.setTxPower(WIFI_POWER_8_5dBm);   // add this: smaller current spikes
  WiFi.setSleep(false);  // modem sleep adds latency/jitter to live audio
  WiFi.setHostname(NET_HOSTNAME);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_STA_SSID, WIFI_STA_PASSWORD);
  unsigned long start = millis();
  unsigned long lastReport = start;
  while (WiFi.status() != WL_CONNECTED && millis() - start < 20000) {
    delay(250);
    if (millis() - lastReport >= 2000) {
      lastReport = millis();
      logStep(String("[WiFi] Still trying to connect... (") + (lastReport - start) / 1000 + "s)");
    }
  }
  if (WiFi.status() == WL_CONNECTED) {
    MDNS.begin(NET_HOSTNAME);
    logStep(String("[WiFi] Connected to '") + WIFI_STA_SSID + "'. Connect the console to " + WiFi.localIP().toString() + " (or " NET_HOSTNAME ".local)");
  } else {
    logStep(String("[WiFi] Could not connect to '") + WIFI_STA_SSID + "' after 20s (check SSID/password) - will keep retrying in background");
  }
#endif

  netServer.begin();
  netServer.setNoDelay(true);
  logStep(String("TCP server listening on port ") + NET_PORT);
}


// ---------------- Telemetry task (mic levels -> Wi-Fi) ----------------
// Runs on its own FreeRTOS task/core so it keeps updating independently
// of whatever loop() is doing for live audio playback.

// Non-blocking amplitude read for one bus: skipped (returns false, levels
// left untouched) while that bus's port is owned by an active audio
// playback stream, since a destructive I2S read here would steal samples
// meant for that stream.
bool computeMicLevelsForPort(i2s_port_t port, float outLevels[2]) {
  if (recordingActive || allMicsStreaming || port == streamingPort) return false;
  static int32_t buf[128];
  size_t bytesRead = 0;
  // A literal 0-tick wait almost never actually catches a filled DMA
  // buffer, so levels would stay stuck at 0 - give it a small bounded
  // wait instead. 20ms is short enough to not meaningfully delay the
  // telemetry loop (which already waits 300ms per cycle) but long
  // enough to reliably catch the next available chunk at SAMPLE_RATE.
  esp_err_t r = i2s_read(port, buf, sizeof(buf), &bytesRead, pdMS_TO_TICKS(20));
  if (r != ESP_OK || bytesRead == 0) return false;

  int samples = bytesRead / sizeof(int32_t);
  int32_t peakL = 0, peakR = 0;
  for (int i = 0; i + 1 < samples; i += 2) {
    int32_t l = abs(buf[i]);
    int32_t rr = abs(buf[i + 1]);
    if (l > peakL) peakL = l;
    if (rr > peakR) peakR = rr;
  }
  // Reference peak for a "loud" mic; raw samples are 32-bit but MEMS
  // mics rarely hit full scale. Tune this if levels read too hot/flat.
  const int32_t REF_PEAK = 2000000;
  outLevels[0] = constrain((float)peakL / REF_PEAK * 100.0f, 0.0f, 100.0f);
  outLevels[1] = constrain((float)peakR / REF_PEAK * 100.0f, 0.0f, 100.0f);
  return true;
}

String buildTelemetryJson(float micLevels[4]) {
  char buf[48];
  snprintf(buf, sizeof(buf), "{\"mics\":[%d,%d,%d,%d]}",
    (int)micLevels[0], (int)micLevels[1], (int)micLevels[2], (int)micLevels[3]);
  return String(buf);
}

void telemetryTask(void *pvParameters) {
  static float micLevels[4] = {0, 0, 0, 0}; // last known 0-100 levels, held when a bus is busy streaming
  i2s_port_t busAPort, busBPort;
  int unusedSlot;
  getPortAndSlotForChannel(0, busAPort, unusedSlot);
  getPortAndSlotForChannel(2, busBPort, unusedSlot);

  for (;;) {
    float lv[2];
    if (computeMicLevelsForPort(busAPort, lv)) {
      micLevels[0] = lv[0];
      micLevels[1] = lv[1];
    }
    if (computeMicLevelsForPort(busBPort, lv)) {
      micLevels[2] = lv[0];
      micLevels[3] = lv[1];
    }

    if (!netBulkBusy) sendNetLine(buildTelemetryJson(micLevels));

    vTaskDelay(pdMS_TO_TICKS(300));
  }
}

// ---------------- 4-mic simultaneous recording (record, then send over Wi-Fi) ----------------
// RECORD captures all 4 mics in lock-step into RAM (PSRAM if the board has
// it) and only AFTER the capture finishes transfers it to the laptop over TCP,
// one record per channel. Keeping the network out of the capture loop means
// Wi-Fi hiccups cannot cause dropped samples, which would corrupt TDOA.
// The console sends "RECORD <hz>" (2000..44100); capture duration is
// RECORD_DURATION_SEC unless STOPREC is received. Both I2S ports are retuned
// together and restored to SAMPLE_RATE afterward.
void setRecordClock(uint32_t rate) {
  i2s_set_sample_rates(I2S_NUM_0, rate);
  i2s_set_sample_rates(I2S_NUM_1, rate);  // slave: harmless if it reports an error
  startBusesInSync();
}

// Set by allocateRecordingBuffers() to however many samples/channel it
// actually got; captureAllMics() and the transfer use this as the cap.
int recordSamplesPerChannel = RECORD_CAP_SAMPLES;

// Fills channelBuf[0..3] (each must already be allocated for
// recordSamplesPerChannel int16_t samples) and written[0..3] with how
// many samples were actually captured before stopRecordRequested or
// reaching recordSamplesPerChannel. Caller owns transfer + freeing.
void captureAllMics(int16_t* channelBuf[4], int written[4]) {
  recordingActive = true;
  stopRecordRequested = false;
  written[0] = written[1] = written[2] = written[3] = 0;

  // The telemetry task may be mid level-metering i2s_read; it checks
  // recordingActive, so after this short wait nothing else touches the ports.
  delay(40);

  i2s_port_t portA, portB;
  int unusedSlot;
  getPortAndSlotForChannel(0, portA, unusedSlot); // bus A -> channels 0,1
  getPortAndSlotForChannel(2, portB, unusedSlot); // bus B -> channels 2,3

  setRecordClock(recordRate);  // retune + begin both ports on the same frame

  // Lock-step fixed-size reads: frame k of bus A and bus B are the same instant.
  const int FRAMES_PER_READ = 128;
  static int32_t rawA[FRAMES_PER_READ * 2];
  static int32_t rawB[FRAMES_PER_READ * 2];

  // Throw away everything captured BEFORE the command: the full DMA ring
  // (audio from before RECORD arrived, partly at the old clock rate), plus
  // 512 more frames so the mics' digital filters settle after the clock
  // change. Only audio from after this point is kept.
  const int DISCARD_READS = (I2S_DMA_RING_FRAMES + 4096 + FRAMES_PER_READ - 1) / FRAMES_PER_READ;
  for (int i = 0; i < DISCARD_READS; i++) {
    i2sReadExact(portA, (uint8_t*)rawA, sizeof(rawA));
    i2sReadExact(portB, (uint8_t*)rawB, sizeof(rawB));
  }

  Serial.printf("Recording started (all 4 mics) at %u Hz...\n", (unsigned)recordRate);
  int frames = 0;
  while (frames < recordSamplesPerChannel && !stopRecordRequested) {
    if (!i2sReadExact(portA, (uint8_t*)rawA, sizeof(rawA)) ||
        !i2sReadExact(portB, (uint8_t*)rawB, sizeof(rawB))) {
      Serial.println("Recording aborted: an I2S bus produced no data (no clock / wiring?)");
      break;
    }
    int n = min(FRAMES_PER_READ, recordSamplesPerChannel - frames);
    for (int i = 0; i < n; i++) {
      channelBuf[channelForSlot(0, 0)][frames + i] = toPcm16(rawA[2 * i] >> SAMPLE_SHIFT);
      channelBuf[channelForSlot(0, 1)][frames + i] = toPcm16(rawA[2 * i + 1] >> SAMPLE_SHIFT);
      channelBuf[channelForSlot(2, 0)][frames + i] = toPcm16(rawB[2 * i] >> SAMPLE_SHIFT);
      channelBuf[channelForSlot(2, 1)][frames + i] = toPcm16(rawB[2 * i + 1] >> SAMPLE_SHIFT);
    }
    frames += n;
  }
  written[0] = written[1] = written[2] = written[3] = frames;

  setRecordClock(SAMPLE_RATE);  // back to the normal rate for live audio / levels
  recordingActive = false;
}

bool allocateRecordingBuffers(int16_t* channelBuf[4], uint32_t rate) {
  // With PSRAM the full RECORD_DURATION_SEC fits at any supported rate
  // (44.1kHz x 4s x 4ch x 2B = ~1.4MB). Without it, internal SRAM caps us at
  // RECORD_CAP_SAMPLES/channel and the loop below shortens further if needed.
  const bool usePsram = psramFound();
  const uint32_t wanted = rate * RECORD_DURATION_SEC;
  if (!usePsram) {
    // 4 x rate x 4s x 2B (640KB at 20kHz) cannot fit in internal SRAM, so the
    // capture WILL be shorter than RECORD_DURATION_SEC. Say so loudly.
    Serial.println("WARNING: no PSRAM detected - recording will be shorter than "
                   "RECORD_DURATION_SEC. N8R8/N16R8: Tools > PSRAM > \"OPI PSRAM\" "
                   "(QSPI does not work on these modules), then re-flash.");
  }
  int maxSamples = (int)(usePsram ? wanted : min((uint32_t)RECORD_CAP_SAMPLES, wanted));
  int minSamples = max(1000, (int)(rate / 4));
  for (int c = 0; c < 4; c++) channelBuf[c] = nullptr;
  for (int samples = maxSamples; samples >= minSamples; samples /= 2) {
    bool allocOk = true;
    for (int c = 0; c < 4; c++) {
      channelBuf[c] = (int16_t*)(usePsram ? ps_malloc(samples * sizeof(int16_t))
                                          : malloc(samples * sizeof(int16_t)));
      if (channelBuf[c] == nullptr) allocOk = false;
    }
    if (allocOk) {
      recordSamplesPerChannel = samples;
      Serial.printf("Recording buffers (%s): %d samples/channel (%.2fs @ %u Hz), free heap: %u bytes\n",
                    usePsram ? "PSRAM" : "SRAM", samples, (float)samples / rate, (unsigned)rate,
                    ESP.getFreeHeap());
      return true;
    }
    Serial.printf("Recording: alloc failed at %d samples/channel (free heap: %u bytes), trying shorter...\n",
                  samples, ESP.getFreeHeap());
    for (int c = 0; c < 4; c++) {
      if (channelBuf[c] != nullptr) free(channelBuf[c]);
      channelBuf[c] = nullptr;
    }
  }
  Serial.printf("Recording: buffer allocation failed even at the minimum size (free heap: %u bytes)\n",
                ESP.getFreeHeap());
  return false;
}

// Sends the 4 captured channels, then the 0xFF terminator. Returns false if
// the link died/stalled mid-way (the host then never sees a terminator and
// its own timeout reports the failure).
bool transferRecordingOverNet(int16_t* channelBuf[4], int written[4]) {
  Serial.println("Recording done, transferring over Wi-Fi...");
  netBulkBusy = true;
  // Meta record first: channel 0xFE, "length" field carries the capture rate in Hz.
  const uint8_t meta[5] = {0xFE, (uint8_t)(recordRate & 0xFF), (uint8_t)((recordRate >> 8) & 0xFF),
                           (uint8_t)((recordRate >> 16) & 0xFF), (uint8_t)((recordRate >> 24) & 0xFF)};
  bool ok = sendNetRecording(meta, sizeof(meta));
  for (int c = 0; c < 4 && ok; c++) {
    uint32_t lenBytes = written[c] * sizeof(int16_t);
    uint8_t header[5];
    header[0] = (uint8_t)c;
    header[1] = (uint8_t)(lenBytes & 0xFF);
    header[2] = (uint8_t)((lenBytes >> 8) & 0xFF);
    header[3] = (uint8_t)((lenBytes >> 16) & 0xFF);
    header[4] = (uint8_t)((lenBytes >> 24) & 0xFF);
    ok = sendNetRecording(header, sizeof(header)) &&
         sendNetRecording((const uint8_t*)channelBuf[c], lenBytes);
  }
  if (ok) {
    const uint8_t terminator[5] = {0xFF, 0, 0, 0, 0}; // channel=0xFF marks "all channels sent"
    ok = sendNetRecording(terminator, sizeof(terminator));
  }
  netBulkBusy = false;
  Serial.println(ok ? "Recording transfer complete." : "Recording transfer FAILED (Wi-Fi link dropped/stalled).");
  return ok;
}

void recordAndTransfer() {
  recordRate = pendingRecordRate;
  stopRecordRequested = false;

  // Record first, send after: the whole capture goes into RAM with no
  // network I/O inside the I2S read loop, so Wi-Fi stalls can never make the
  // DMA ring overflow and drop samples mid-capture. Only once the mics are
  // done is the buffer sent over Wi-Fi.
  int16_t* channelBuf[4] = {nullptr, nullptr, nullptr, nullptr};
  if (!allocateRecordingBuffers(channelBuf, recordRate)) {
    // No terminator sent: the host's inactivity watchdog reports the failure.
    return;
  }

  int written[4];
  const uint32_t t0 = millis();
  captureAllMics(channelBuf, written);  // blocks for the capture duration (or until STOPREC)
  Serial.printf("Captured %d frames/channel (%.2f s at %u Hz) in %u ms.\n", written[0],
                (float)written[0] / recordRate, (unsigned)recordRate, (unsigned)(millis() - t0));

  if (netIsConnected()) {
    transferRecordingOverNet(channelBuf, written);
  } else {
    Serial.println("Recording captured but no Wi-Fi client connected - nothing sent.");
  }

  for (int c = 0; c < 4; c++) free(channelBuf[c]);
}

// ---------------- GCC-PHAT streaming capture (USBRECORD, USB Serial only) ----------------
// A multi-second (4s) SIMULTANEOUS 4-channel capture at full SAMPLE_RATE would
// need ~640KB of RAM (beyond this board's free SRAM without PSRAM) and, if
// buffered then sent, would take far longer to transfer than to
// capture. So instead of buffer-then-transfer (like captureAllMics()
// above), this streams continuously AS it captures - only a couple of
// small per-cycle buffers are ever held in RAM. To keep up in real time,
// the combined 4-channel data must fit USB Serial's real throughput at
// 921600 baud (~92KB/s theoretical for 8N1); this decimates down to
// GCC_PHAT_STREAM_SAMPLE_RATE (~5kHz/channel, ~40KB/s combined, ~43% of
// that ceiling) for real margin against header overhead and scheduling
// jitter, rather than cutting it close and risking a corrupted capture
// mid-stream. Framing matches transferRecordingOverNet()'s cadence -
// text header "CH<n>:<byteLength>\n" then that many raw PCM bytes - just
// repeated continuously instead of once per channel; see
// app/serial_recorder.py for the host-side reader.
#define GCC_PHAT_STREAM_DURATION_SEC 4 // 4s, streamed live over USB, nothing stored in RAM
// 4 -> 5kHz/ch (~40KB/s, safe on a 921600-baud UART bridge).
// 2 -> 10kHz/ch (~84KB/s, only if you're on the ESP32-S3 native USB port).
#define GCC_PHAT_STREAM_DECIMATION 4
#define GCC_PHAT_STREAM_SAMPLE_RATE (SAMPLE_RATE / GCC_PHAT_STREAM_DECIMATION)

void sendSerialChunk(int channel, const int16_t* data, int sampleCount) {
  if (sampleCount <= 0) return;
  uint32_t lenBytes = sampleCount * sizeof(int16_t);
  Serial.print("CH");
  Serial.print(channel);
  Serial.print(":");
  Serial.println(lenBytes);
  Serial.write((const uint8_t*)data, lenBytes);
}

void streamAllMicsOverSerial() {
  recordingActive = true;
  stopRecordRequested = false;

  Serial.printf("STREAM:%d:%d\n", GCC_PHAT_STREAM_SAMPLE_RATE, GCC_PHAT_STREAM_DURATION_SEC);

  i2s_port_t portA, portB;
  int unusedSlot;
  getPortAndSlotForChannel(0, portA, unusedSlot); // bus A -> channels 0,1
  getPortAndSlotForChannel(2, portB, unusedSlot); // bus B -> channels 2,3

  delay(40); // let the telemetry task's in-flight level read finish (it checks recordingActive)
  startBusesInSync(); // both ports begin on the same frame (no-op if SYNC_I2S_BUSES is 0)

  // Lock-step fixed-size reads: exactly the same number of frames from each
  // bus per pass, so the two streams stay frame-aligned (see captureAllMics).
  const int FRAMES = 128;
  static int32_t rawA[FRAMES * 2];
  static int32_t rawB[FRAMES * 2];
  static int16_t out[4][FRAMES / GCC_PHAT_STREAM_DECIMATION];

  // Drain the whole DMA ring (pre-command audio) plus a little settle time.
  for (int i = 0; i < (I2S_DMA_RING_FRAMES + 512 + FRAMES - 1) / FRAMES; i++) {
    i2sReadExact(portA, (uint8_t*)rawA, sizeof(rawA));
    i2sReadExact(portB, (uint8_t*)rawB, sizeof(rawB));
  }

  unsigned long deadlineMs = millis() + (unsigned long)GCC_PHAT_STREAM_DURATION_SEC * 1000UL;
  while (millis() < deadlineMs && !stopRecordRequested) {
    if (!i2sReadExact(portA, (uint8_t*)rawA, sizeof(rawA)) ||
        !i2sReadExact(portB, (uint8_t*)rawB, sizeof(rawB))) break;

    // FRAMES is a multiple of the decimation factor, so the keep-every-Nth
    // phase restarts identically each pass (no counter to carry over).
    int n = 0;
    for (int i = 0; i < FRAMES; i += GCC_PHAT_STREAM_DECIMATION, n++) {
      // Boxcar-average each group of DECIMATION samples (cheap anti-alias)
      // instead of dropping samples. Same filter on every channel, so
      // inter-mic delays are untouched.
      int64_t aL = 0, aR = 0, bL = 0, bR = 0;
      for (int k = 0; k < GCC_PHAT_STREAM_DECIMATION; k++) {
        aL += rawA[2 * (i + k)];
        aR += rawA[2 * (i + k) + 1];
        bL += rawB[2 * (i + k)];
        bR += rawB[2 * (i + k) + 1];
      }
      out[channelForSlot(0, 0)][n] = toPcm16((int32_t)((aL / GCC_PHAT_STREAM_DECIMATION) >> SAMPLE_SHIFT));
      out[channelForSlot(0, 1)][n] = toPcm16((int32_t)((aR / GCC_PHAT_STREAM_DECIMATION) >> SAMPLE_SHIFT));
      out[channelForSlot(2, 0)][n] = toPcm16((int32_t)((bL / GCC_PHAT_STREAM_DECIMATION) >> SAMPLE_SHIFT));
      out[channelForSlot(2, 1)][n] = toPcm16((int32_t)((bR / GCC_PHAT_STREAM_DECIMATION) >> SAMPLE_SHIFT));
    }
    for (int c = 0; c < 4; c++) sendSerialChunk(c, out[c], n);
  }

  Serial.println("DONE");
  Serial.println("Streaming capture complete.");
  recordingActive = false;
}

// USB Serial command reader for the GCC-PHAT capture path - separate
// from the network handleBotCommand() since it's a
// different physical interface. Only recognises USBRECORD for now.
void checkSerialCommands() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line == "USBRECORD") {
    serialRecordRequested = true;
  }
}

// ---------------- Setup / Loop ----------------
void setup() {
  // 921600 instead of 115200: USBRECORD transfers ~40KB/channel over this
  // same Serial connection, and 115200 baud would take ~3.5s/channel for
  // that alone. If you have a Serial Monitor open, set it to 921600 too.
  Serial.begin(921600);
  // On the S3's native USB port, anything printed before the Serial Monitor
  // attaches is lost - wait up to 3s for it so the boot/Wi-Fi log is visible.
  unsigned long serialWaitStart = millis();
  while (!Serial && millis() - serialWaitStart < 3000) delay(10);
  delay(200);
  logStep("\n===== ESP32 Bot Console booting =====");
  // 4-mic RECORD needs PSRAM for the full RECORD_DURATION_SEC.
  Serial.printf("PSRAM: %s (%u bytes)\n", psramFound() ? "found" : "NOT FOUND - RECORD will be cut short",
                (unsigned)ESP.getPsramSize());

#if SYNC_I2S_BUSES
  bool okA = i2sInstallSyncedBuses();
  bool okB = okA;
  if (okA) {
    startBusesInSync();
    delay(300);
    // Install can succeed while no clock reaches the mics (that is exactly
    // how this mode failed before). Prove each bus delivers real samples.
    static int32_t probe[256];
    const i2s_port_t ports[2] = {I2S_NUM_0, I2S_NUM_1};
    bool* oks[2] = {&okA, &okB};
    for (int b = 0; b < 2; b++) {
      for (int i = 0; i < 4; i++) i2sReadExact(ports[b], (uint8_t*)probe, sizeof(probe));  // settle
      bool got = i2sReadExact(ports[b], (uint8_t*)probe, sizeof(probe));
      double sumL = 0, sumR = 0;
      for (int i = 0; i < 128; i++) {
        double l = (double)(probe[2 * i] >> SAMPLE_SHIFT), r = (double)(probe[2 * i + 1] >> SAMPLE_SHIFT);
        sumL += l * l;
        sumR += r * r;
      }
      Serial.printf("Sync probe bus %c: %s, RMS L %.1f  R %.1f%s\n", b ? 'B' : 'A',
                    got ? "data" : "NO DATA (no clock reaching this port)", sqrt(sumL / 128), sqrt(sumR / 128),
                    (got && sumL == 0 && sumR == 0) ? "  <- all zero: mics not clocked" : "");
      *oks[b] = got && (sumL > 0 || sumR > 0);
    }
  }
#elif SWAP_I2S_PORTS_FOR_DIAGNOSIS
  bool okA = i2sInstallPort(I2S_NUM_1, BCLK_A_PIN, WS_A_PIN, SD_A_PIN);
  bool okB = i2sInstallPort(I2S_NUM_0, BCLK_B_PIN, WS_B_PIN, SD_B_PIN);
#else
  bool okA = i2sInstallPort(I2S_NUM_0, BCLK_A_PIN, WS_A_PIN, SD_A_PIN);
  bool okB = i2sInstallPort(I2S_NUM_1, BCLK_B_PIN, WS_B_PIN, SD_B_PIN);
#endif
  logStep(String(SYNC_I2S_BUSES ? "I2S synchronized buses (4 mics, one clock) init: " : "I2S bus A (MIC0/1) init: ") + (okA ? "OK" : "FAILED"));
  logStep(String("I2S bus B (MIC2/3) init: ") + (okB ? "OK" : "FAILED"));

  setupNet();
  xTaskCreatePinnedToCore(netTask, "net", 4096, NULL, 2, NULL, 0);
  logStep("setup: creating telemetry task...");
  xTaskCreatePinnedToCore(telemetryTask, "telemetry", 4096, NULL, 1, NULL, 0);

  logStep("setup done, idle-listening for console commands.");
}

// Reads one I2S port, decimates, and sends over Wi-Fi. If onlySlot is 0 or
// 1, only that physical slot is extracted and sent (as channelForSlot()'s
// mapped channel). If onlySlot is -1, BOTH slots are extracted and sent
// (used by MICALL to get both mics on a bus from one read). busBaseChannel
// is the bus's first logical channel (0 for bus A, 2 for bus B) and is
// passed straight to channelForSlot(), so the RL/RR swap applies here too.
void readDecimateAndSendPort(i2s_port_t port, int busBaseChannel, int onlySlot) {
  static int32_t raw[256];
  static int16_t out0[128];
  static int16_t out1[128];
  size_t bytesRead;
  esp_err_t r = i2s_read(port, raw, sizeof(raw), &bytesRead, pdMS_TO_TICKS(50));
  if (r != ESP_OK || bytesRead == 0) return;

  int samples = bytesRead / sizeof(int32_t); // interleaved L,R,L,R...
  int n0 = 0, n1 = 0;
  // Average each group of AUDIO_DECIMATION frames (a crude low-pass) instead
  // of dropping samples: dropping aliases everything above the new Nyquist
  // back into the audio, which sounds harsh and unclear.
  int64_t sumL = 0, sumR = 0;
  int count = 0;
  for (int i = 0; i + 1 < samples; i += 2) {
    sumL += raw[i];
    sumR += raw[i + 1];
    if (++count == AUDIO_DECIMATION) {
      if (onlySlot != 1) out0[n0++] = toPcm16((int32_t)(sumL / AUDIO_DECIMATION) >> SAMPLE_SHIFT);
      if (onlySlot != 0) out1[n1++] = toPcm16((int32_t)(sumR / AUDIO_DECIMATION) >> SAMPLE_SHIFT);
      sumL = sumR = 0;
      count = 0;
    }
  }
  if (onlySlot != 1 && n0 > 0) {
    sendNetAudio(channelForSlot(busBaseChannel, 0), (const uint8_t*)out0, n0 * sizeof(int16_t));
  }
  if (onlySlot != 0 && n1 > 0) {
    sendNetAudio(channelForSlot(busBaseChannel, 1), (const uint8_t*)out1, n1 * sizeof(int16_t));
  }
}

// loop() (core 1) is free to service live audio playback:
// whenever the console has picked a mic (MIC0../MICALL/MICSTOP over Wi-Fi),
// read the relevant I2S port(s), decimate to AUDIO_DECIMATION x fewer
// samples, and notify the audio characteristic (framed per-channel, see
// sendNetAudio). telemetryTask (core 0) keeps running independently the
// whole time.
void loop() {
  checkSerialCommands();

  if (serialRecordRequested) {
    serialRecordRequested = false;
    streamAllMicsOverSerial();
    return;
  }

  if (recordRequested) {
    recordRequested = false;
    recordAndTransfer();
    return;
  }

  int channel = activeAudioChannel;

  if (channel == AUDIO_CHANNEL_ALL) {
    allMicsStreaming = true;
    i2s_port_t portA, portB;
    int unusedSlot;
    getPortAndSlotForChannel(0, portA, unusedSlot); // bus A -> channels 0,1
    getPortAndSlotForChannel(2, portB, unusedSlot); // bus B -> channels 2,3
    readDecimateAndSendPort(portA, 0, -1); // -1 = both slots -> channels 0 and 1
    readDecimateAndSendPort(portB, 2, -1); // -1 = both slots -> channels 2 and 3
    return;
  }
  allMicsStreaming = false;

  if (channel < 0) {
    streamingPort = (i2s_port_t)-1;
    delay(5);
    return;
  }

  i2s_port_t port;
  int slot;
  getPortAndSlotForChannel(channel, port, slot);
  streamingPort = port; // tell the telemetry task to leave this port alone

  int busBaseChannel = (channel < 2) ? 0 : 2;
  readDecimateAndSendPort(port, busBaseChannel, slot);
}
