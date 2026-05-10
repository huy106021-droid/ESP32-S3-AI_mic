#include <WiFi.h>
#include <WebServer.h>
#include <driver/i2s.h>
#include <TensorFlowLite_ESP32.h>

#include "main_functions.h"
#include "audio_provider.h"
#include "command_responder.h"
#include "feature_provider.h"
#include "micro_model_settings.h"
#include "model.h"
#include "recognize_commands.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

// ===== WIFI =====
const char* ssid = "TANG 3-4 NHA 15";
const char* password = "tang34doanket2023";

// ===== I2S PINS =====
#define I2S_WS   42
#define I2S_SCK  41
#define I2S_SD   39
#define I2S_PORT I2S_NUM_0

WebServer server(80);

// ===== TENSORFLOW GLOBALS =====
namespace {
tflite::ErrorReporter* error_reporter = nullptr;
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* model_input = nullptr;
FeatureProvider* feature_provider = nullptr;
RecognizeCommands* recognizer = nullptr;
int32_t previous_time = 0;

constexpr int kTensorArenaSize = 35 * 1024;
uint8_t tensor_arena[kTensorArenaSize];
int8_t feature_buffer[kFeatureElementCount];
int8_t* model_input_buffer = nullptr;

String last_command = "silence";
uint8_t last_score = 0;
unsigned long last_command_time = 0;
String history[20];
int history_index = 0;
}

// ===== I2S SETUP =====
void i2s_init() {
  Serial.println("Initializing I2S...");
  
  const i2s_config_t config = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = 16000,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 8,
    .dma_buf_len = 512,
    .use_apll = false,
    .tx_desc_auto_clear = false,
    .fixed_mclk = 0
  };
  
  i2s_pin_config_t pin_config = {
    .bck_io_num = I2S_SCK,
    .ws_io_num = I2S_WS,
    .data_out_num = -1,
    .data_in_num = I2S_SD
  };
  
  i2s_driver_install(I2S_PORT, &config, 0, NULL);
  i2s_set_pin(I2S_PORT, &pin_config);
  i2s_zero_dma_buffer(I2S_PORT);
  Serial.println("✓ I2S initialized");
}

// ===== WEB HANDLERS =====
void handleRoot() {
  String html = R"rawliteral(
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>ESP32-S3 Voice Recognition</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container { max-width: 700px; margin: 0 auto; }
        .header { text-align: center; color: white; margin-bottom: 30px; }
        .command-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 30px;
            padding: 40px;
            text-align: center;
            margin-bottom: 20px;
        }
        .command-value {
            font-size: 64px;
            font-weight: bold;
            color: white;
            text-transform: uppercase;
            font-family: monospace;
        }
        .score { font-size: 24px; color: #00ff88; margin-top: 10px; }
        .confidence-bar {
            width: 100%;
            height: 10px;
            background: rgba(255,255,255,0.2);
            border-radius: 5px;
            margin-top: 15px;
        }
        .confidence-fill {
            height: 100%;
            background: linear-gradient(90deg, #00d4ff, #00ff88);
            width: 0%;
            border-radius: 5px;
            transition: width 0.3s;
        }
        .status {
            background: rgba(0,0,0,0.5);
            border-radius: 15px;
            padding: 15px;
            text-align: center;
            color: #ffaa00;
            margin-bottom: 20px;
        }
        .badge-container {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            justify-content: center;
            margin-bottom: 20px;
        }
        .badge {
            background: rgba(255,255,255,0.1);
            padding: 8px 16px;
            border-radius: 25px;
            color: #ccc;
            transition: all 0.3s;
        }
        .badge.active {
            background: #00d4ff;
            color: #000;
            transform: scale(1.05);
        }
        .history {
            background: rgba(0,0,0,0.4);
            border-radius: 20px;
            padding: 20px;
            margin-bottom: 20px;
        }
        .history-title { color: white; margin-bottom: 15px; }
        .history-item {
            color: #ccc;
            padding: 8px 0;
            display: flex;
            justify-content: space-between;
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }
        .history-command { color: #00d4ff; font-weight: bold; text-transform: uppercase; }
        .history-score { color: #00ff88; }
        button {
            background: linear-gradient(135deg, #667eea, #764ba2);
            border: none;
            padding: 10px 25px;
            border-radius: 25px;
            color: white;
            cursor: pointer;
            margin: 5px;
        }
        .footer { text-align: center; color: rgba(255,255,255,0.5); font-size: 12px; margin-top: 20px; }
        @keyframes pulse {
            0% { transform: scale(1); }
            100% { transform: scale(1.05); }
        }
        .detected { animation: pulse 0.3s ease; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎤 Voice Recognition</h1>
            <p>ESP32-S3 | TensorFlow Lite | INMP441</p>
        </div>
        
        <div class="command-card">
            <div class="command-value" id="commandDisplay">-</div>
            <div class="score" id="scoreDisplay">0%</div>
            <div class="confidence-bar">
                <div class="confidence-fill" id="confidenceFill"></div>
            </div>
        </div>
        
        <div class="status" id="statusDisplay">🎧 Listening...</div>
        
        <div class="badge-container">
            <div class="badge">yes</div><div class="badge">no</div>
            <div class="badge">up</div><div class="badge">down</div>
            <div class="badge">left</div><div class="badge">right</div>
            <div class="badge">on</div><div class="badge">off</div>
            <div class="badge">stop</div><div class="badge">go</div>
        </div>
        
        <div class="history">
            <div class="history-title">📋 History</div>
            <div id="historyList">No commands yet</div>
        </div>
        
        <div style="text-align:center">
            <button onclick="resetCommand()">Reset</button>
            <button onclick="clearHistory()">Clear</button>
        </div>
        
        <div class="footer">Say: yes, no, up, down, left, right, on, off, stop, go</div>
    </div>
    
    <script>
        function refreshData() {
            fetch('/command')
                .then(r => r.json())
                .then(d => {
                    document.getElementById('commandDisplay').innerHTML = d.command.toUpperCase();
                    document.getElementById('scoreDisplay').innerHTML = d.score + '%';
                    document.getElementById('confidenceFill').style.width = d.score + '%';
                    
                    if (d.command !== 'silence' && d.score > 40) {
                        document.getElementById('commandDisplay').classList.add('detected');
                        document.getElementById('statusDisplay').innerHTML = '🎯 ' + d.command.toUpperCase();
                        document.getElementById('statusDisplay').style.color = '#00ff88';
                        setTimeout(() => {
                            document.getElementById('commandDisplay').classList.remove('detected');
                        }, 500);
                    } else {
                        document.getElementById('statusDisplay').innerHTML = '🎧 Listening...';
                        document.getElementById('statusDisplay').style.color = '#ffaa00';
                    }
                    
                    document.querySelectorAll('.badge').forEach(b => {
                        b.classList.remove('active');
                        if (b.innerText === d.command) b.classList.add('active');
                    });
                });
        }
        
        function resetCommand() {
            fetch('/reset');
            document.getElementById('commandDisplay').innerHTML = '-';
            document.getElementById('scoreDisplay').innerHTML = '0%';
            document.getElementById('confidenceFill').style.width = '0%';
        }
        
        function clearHistory() {
            fetch('/clear-history');
            document.getElementById('historyList').innerHTML = 'No commands yet';
        }
        
        function loadHistory() {
            fetch('/history')
                .then(r => r.json())
                .then(d => {
                    if (d.history && d.history.length > 0) {
                        let html = '';
                        d.history.forEach(item => {
                            html += '<div class="history-item">' +
                                '<span class="history-command">' + item.command.toUpperCase() + '</span>' +
                                '<span class="history-score">' + item.score + '%</span>' +
                                '</div>';
                        });
                        document.getElementById('historyList').innerHTML = html;
                    }
                });
        }
        
        setInterval(refreshData, 300);
        setInterval(loadHistory, 2000);
        refreshData();
    </script>
</body>
</html>
  )rawliteral";
  server.send(200, "text/html", html);
}

void handleCommand() {
  String json = "{\"command\":\"" + last_command + 
                "\",\"score\":" + String(last_score) + 
                ",\"timestamp\":" + String(last_command_time) + "}";
  server.send(200, "application/json", json);
}

void handleReset() {
  last_command = "silence";
  last_score = 0;
  server.send(200, "application/json", "{\"status\":\"ok\"}");
}

void handleClearHistory() {
  for (int i = 0; i < 20; i++) history[i] = "";
  history_index = 0;
  server.send(200, "application/json", "{\"status\":\"ok\"}");
}

void handleHistory() {
  String json = "{\"history\":[";
  for (int i = 0; i < 20; i++) {
    if (history[i] != "") {
      if (i > 0) json += ",";
      json += history[i];
    }
  }
  json += "]}";
  server.send(200, "application/json", json);
}

// ===== TENSORFLOW SETUP =====
void setupTensorFlow() {
  Serial.println("\nInitializing TensorFlow Lite...");
  
  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter = &micro_error_reporter;
  
  model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema mismatch!");
    return;
  }
  Serial.println("✓ Model loaded");
  
  static tflite::MicroMutableOpResolver<5> micro_op_resolver(error_reporter);
  micro_op_resolver.AddDepthwiseConv2D();
  micro_op_resolver.AddFullyConnected();
  micro_op_resolver.AddSoftmax();
  micro_op_resolver.AddReshape();
  micro_op_resolver.AddAveragePool2D();
  Serial.println("✓ Ops resolver configured");
  
  static tflite::MicroInterpreter static_interpreter(
      model, micro_op_resolver, tensor_arena, kTensorArenaSize, error_reporter);
  interpreter = &static_interpreter;
  
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors failed!");
    return;
  }
  Serial.println("✓ Tensors allocated");
  
  model_input = interpreter->input(0);
  model_input_buffer = model_input->data.int8;
  
  static FeatureProvider static_feature_provider(kFeatureElementCount, feature_buffer);
  feature_provider = &static_feature_provider;
  
  // GIẢM NGƯỠNG: average_window_duration_ms=800, detection_threshold=80, suppression_ms=1500, minimum_count=2
  static RecognizeCommands static_recognizer(error_reporter, 800, 80, 1500, 2);
  recognizer = &static_recognizer;
  
  previous_time = 0;
  Serial.println("✓ TensorFlow Lite ready\n");
}

// ===== VOICE RECOGNITION =====
void processVoiceRecognition() {
  if (!feature_provider || !recognizer) return;
  
  const int32_t current_time = millis();
  int how_many_new_slices = 0;
  
  TfLiteStatus feature_status = feature_provider->PopulateFeatureData(
      error_reporter, previous_time, current_time, &how_many_new_slices);
      
  if (feature_status != kTfLiteOk || how_many_new_slices == 0) {
    return;
  }
  
  previous_time = current_time;
  
  for (int i = 0; i < kFeatureElementCount; i++) {
    model_input_buffer[i] = feature_buffer[i];
  }
  
  if (interpreter->Invoke() != kTfLiteOk) return;
  
  TfLiteTensor* output = interpreter->output(0);
  
  // Debug
  static int debug_counter = 0;
  debug_counter++;
  if (debug_counter % 30 == 0) {
    Serial.print("Scores: ");
    for (int i = 0; i < kCategoryCount; i++) {
      Serial.print(kCategoryLabels[i]);
      Serial.print(":");
      Serial.print(output->data.int8[i] + 128);
      Serial.print(" ");
    }
    Serial.println();
  }
  
  const char* found_command = nullptr;
  uint8_t score = 0;
  bool is_new_command = false;
  
  if (recognizer->ProcessLatestResults(output, current_time, &found_command, 
                                        &score, &is_new_command) == kTfLiteOk) {
    // GIẢM NGƯỠNG XUỐNG 60
    if (is_new_command && score > 60) {
      last_command = String(found_command);
      last_score = score;
      last_command_time = current_time;
      
      String history_entry = "{\"command\":\"" + last_command + 
                             "\",\"score\":" + String(score) + "}";
      history[history_index % 20] = history_entry;
      history_index++;
      
      Serial.printf("🎤 COMMAND: %s (%d%%)\n", found_command, score);
      RespondToCommand(error_reporter, current_time, found_command, score, is_new_command);
    }
  }
}

// ===== SETUP =====
void setup() {
  Serial.begin(115200);
  delay(1000);
  
  Serial.println("\n╔══════════════════════════════════════════════╗");
  Serial.println("║     ESP32-S3 AI Voice Recognition System    ║");
  Serial.println("╚══════════════════════════════════════════════╝\n");
  
  WiFi.begin(ssid, password);
  Serial.print("Connecting to WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("\n✓ WiFi connected");
  Serial.print("  IP: ");
  Serial.println(WiFi.localIP());
  
  i2s_init();
  setupTensorFlow();
  
  server.on("/", handleRoot);
  server.on("/command", handleCommand);
  server.on("/reset", handleReset);
  server.on("/clear-history", handleClearHistory);
  server.on("/history", handleHistory);
  server.begin();
  
  Serial.println("✓ Web server started");
  Serial.print("🌐 Open: http://");
  Serial.print(WiFi.localIP());
  Serial.println(" in your browser\n");
  Serial.println("🎤 Say: yes, no, up, down, left, right, on, off, stop, go\n");
}

void loop() {
  server.handleClient();
  processVoiceRecognition();
  delay(10);
}