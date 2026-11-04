// RC카 모터 제어 (Xavier ↔ UNO, USB 직렬 115200) — 2026-10-22
// 핀 배정 6개 = 왼쪽(EN, 앞으로 핀, 뒤로 핀), 오른쪽(EN, 앞으로 핀, 뒤로 핀). 직렬 C 명령으로 바꾸고 EEPROM에 저장.
// 명령 (한 줄씩, 끝에 \n):
//   M <왼쪽> <오른쪽>    PWM -255~255 (음수 = 뒤로)
//   S                    정지
//   P <핀> <0|1>         핀 하나 직접 켜기/끄기 (배선 확인용)
//   C <왼EN> <왼앞> <왼뒤> <오EN> <오앞> <오뒤>   핀 배정 저장 (EN 0 = 없음 — 보드에서 항상 켜진 경우)
//   ?                    현재 핀 배정 출력
// 보고: D2 스위치(점퍼로 GND에 꽂기/빼기)가 바뀌면 "K 1"(GND에 꽂힘) / "K 0" — Xavier가 보정 주행을 시작한다.
// 안전: 0.5초 동안 명령이 없으면 정지. PWM은 한 번에 최대 STEP씩만 바뀜(가감속 제한).
#include <EEPROM.h>

const unsigned long WATCHDOG_MS = 500;
const int STEP = 15;                                  // 20ms마다 PWM 변화 상한
byte pinv[6] = {0, 0, 0, 0, 0, 0};                   // 0 = 없음. 처음엔 아무 핀도 쓰지 않음 (C 명령으로 정할 때까지 모터 신호 없음)
// 10-28 확정: 왼쪽 켜기 D9(ENB) · 앞 D8(IN4) · 뒤 D7(IN3), 오른쪽 켜기 D10(ENA) · 앞 D4(IN1) · 뒤 D5(IN2) → C 9 8 7 10 4 5
// (오른쪽 켜기를 D6(약 980Hz)에서 D10(D9와 같은 약 490Hz)으로 옮기자 좌우 속도가 같아짐 — L298N은 높은 주파수에서 힘이 준다)
// byte pinv_old[6] = {4, 5, 6, 8, 10, 9};                   // 왼쪽 EN·앞·뒤, 오른쪽 EN·앞·뒤 (10-22 확인: 왼쪽 ENB D4 · IN4 D5 · IN3 D6, 오른쪽 ENA D8 · IN1 D10 · IN2 D9)
int target[2] = {0, 0}, now_[2] = {0, 0};
unsigned long last_cmd = 0, last_ramp = 0;
bool testmode = false;                                // P 명령 중에는 모터 출력 갱신을 멈춤 (배선 확인)
char buf[48];
const byte KEY_PIN = 2;                               // 보정 주행 스위치 (INPUT_PULLUP, GND에 꽂으면 LOW)
byte key_state = 2, key_count = 0;                    // 2 = 아직 모름 (부팅 직후 첫 상태는 보고만)
unsigned long last_key = 0;
byte n = 0;

void apply(int side, int pwm) {                        // side 0 = 왼쪽, 1 = 오른쪽
  // 켜기 핀이 좌우 공통이면(10-28 배선: D6이 ENA·ENB 겸용) 켜기는 항상 켜고, 방향 핀을 소프트웨어 PWM(약 250Hz)으로 켰다 껐다 한다.
  // 켜기 핀이 따로 있고 PWM 가능하면 켜기 핀으로 속도, 아니면 켜기는 항상 켜고 방향 핀(PWM 가능)으로 속도.
  byte en = pinv[side * 3], a = pinv[side * 3 + 1], b = pinv[side * 3 + 2];
  if (!a || !b) return;
  if (en && en == pinv[(1 - side) * 3]) {
    digitalWrite(en, HIGH);
    bool on = (micros() % 4000) < (unsigned long)abs(pwm) * 4000UL / 255;
    digitalWrite(a, pwm > 0 && on);
    digitalWrite(b, pwm < 0 && on);
  } else if (en && digitalPinToTimer(en) != NOT_ON_TIMER) {
    digitalWrite(a, pwm > 0);
    digitalWrite(b, pwm < 0);
    analogWrite(en, abs(pwm));
  } else {
    if (en) digitalWrite(en, HIGH);
    if (pwm > 0) { digitalWrite(b, LOW); analogWrite(a, pwm); }
    else if (pwm < 0) { digitalWrite(a, LOW); analogWrite(b, -pwm); }
    else { digitalWrite(a, LOW); digitalWrite(b, LOW); }   // 둘 다 LOW = 제동
  }
}

void setup_pins() {
  for (byte i = 0; i < 6; i++) if (pinv[i]) { pinMode(pinv[i], OUTPUT); digitalWrite(pinv[i], LOW); }
}

void setup() {
  Serial.begin(115200);
  if (EEPROM.read(0) == 0xA6) for (byte i = 0; i < 6; i++) pinv[i] = EEPROM.read(1 + i);
  setup_pins();
  pinMode(KEY_PIN, INPUT_PULLUP);
  Serial.println("RC ready");
}

void handle(char *s) {
  int v[6];
  if (s[0] == 'M' && sscanf(s + 1, "%d %d", &v[0], &v[1]) == 2) {
    testmode = false;
    target[0] = constrain(v[0], -255, 255); target[1] = constrain(v[1], -255, 255);
    last_cmd = millis();
  } else if (s[0] == 'S') {
    target[0] = target[1] = now_[0] = now_[1] = 0; apply(0, 0); apply(1, 0);
  } else if (s[0] == 'P' && sscanf(s + 1, "%d %d", &v[0], &v[1]) == 2) {
    testmode = true;
    pinMode(v[0], OUTPUT); digitalWrite(v[0], v[1] ? HIGH : LOW);
    last_cmd = millis();
    Serial.print("P "); Serial.print(v[0]); Serial.print(" "); Serial.println(v[1]);
  } else if (s[0] == 'C' && sscanf(s + 1, "%d %d %d %d %d %d", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) == 6) {
    EEPROM.write(0, 0xA6);
    for (byte i = 0; i < 6; i++) { pinv[i] = v[i]; EEPROM.write(1 + i, v[i]); }
    setup_pins();
    testmode = false;
  }
  if (s[0] == 'C' || s[0] == '?') {
    Serial.print("pins L(EN fwd back) R(EN fwd back) =");
    for (byte i = 0; i < 6; i++) { Serial.print(" "); Serial.print(pinv[i]); }
    Serial.println();
  }
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') { if (n) { buf[n] = 0; handle(buf); n = 0; } }
    else if (n < sizeof(buf) - 1) buf[n++] = c;
  }
  if (millis() - last_cmd > WATCHDOG_MS) target[0] = target[1] = 0;   // 감시 타이머: 명령이 끊기면 정지
  if (!testmode && millis() - last_ramp >= 20) {
    last_ramp = millis();
    for (byte i = 0; i < 2; i++) now_[i] += constrain(target[i] - now_[i], -STEP, STEP);
  }
  if (!testmode) { apply(0, now_[0]); apply(1, now_[1]); }   // 매 반복 출력 (소프트웨어 PWM)
  if (millis() - last_key >= 20) {                     // 스위치: 20ms마다 읽고 5번 연속 같으면 확정 (떨림 무시)
    last_key = millis();
    byte k = digitalRead(KEY_PIN) == LOW;
    if (k != key_state) { if (++key_count >= 5) { key_state = k; key_count = 0; Serial.print("K "); Serial.println(k); } }
    else key_count = 0;
  }
}
