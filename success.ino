#include <Servo.h>

// Ultrasonic Sensor Pins
const int trigPin = 10;
const int echoPin = 11;

// LED Pin
const int ledPin = 7;

// Variables
long duration;
int distance;

Servo myServo;

void setup() {
  pinMode(trigPin, OUTPUT);
  pinMode(echoPin, INPUT);
  pinMode(ledPin, OUTPUT);

  Serial.begin(9600);
  myServo.attach(9);
}

void loop() {

  // Sweep from 15° to 165°
  for (int i = 15; i <= 165; i++) {
    myServo.write(i);
    delay(30);

    distance = calculateDistance();

    controlLED(distance);  // LED blink logic

    Serial.print(i);
    Serial.print(",");
    Serial.print(distance);
    Serial.print(".");
  }

  // Sweep from 165° back to 15°
  for (int i = 165; i >= 15; i--) {
    myServo.write(i);
    delay(30);

    distance = calculateDistance();

    controlLED(distance);  // LED blink logic

    Serial.print(i);
    Serial.print(",");
    Serial.print(distance);
    Serial.print(".");
  }
}

// Function to calculate distance
int calculateDistance() {
  digitalWrite(trigPin, LOW);
  delayMicroseconds(2);

  digitalWrite(trigPin, HIGH);
  delayMicroseconds(10);
  digitalWrite(trigPin, LOW);

  duration = pulseIn(echoPin, HIGH);
  int dist = duration * 0.034 / 2;

  if (dist > 400) dist = 400;
  return dist;
}

// LED blinks while object is detected
void controlLED(int dist) {
  int threshold = 20;  // detection distance in cm

  if (dist <= threshold) {
    // Blink LED with minimum delay
    digitalWrite(ledPin, HIGH);
    delay(50);          // ON for 50ms
    digitalWrite(ledPin, LOW);
    delay(50);          // OFF for 50ms
  } else {
    // No object → LED OFF
    digitalWrite(ledPin, LOW);
  }
}