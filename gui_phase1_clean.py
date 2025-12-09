# gui_phase1_clean.py
# GUI with detector controls only (Arduino & radar removed)

from ultralytics import YOLO
import torch  # ensure torch loads before PyQt on Windows

import sys, time, math, os
from PyQt5 import QtWidgets, QtGui, QtCore
import numpy as np
import cv2

# ---------------- CONFIG (tweak if needed) ----------------
MODEL_FILE = "yolov8n.pt"
DEFAULT_CAM_INDEX = 0
TARGET_KEYWORDS = ["person", "car", "bus", "truck", "dog", "cat", "bird", "horse", "cow", "sheep", "motorbike"]
VIDEO_W, VIDEO_H = 800, 600
MAX_TRACKED = 12
MAX_MATCH_DIST = 80
LOST_TTL = 10
# ---------------------------------------------------------

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA + 1); interH = max(0, yB - yA + 1)
    interArea = interW * interH
    boxAArea = (boxA[2]-boxA[0]+1)*(boxA[3]-boxA[1]+1)
    boxBArea = (boxB[2]-boxB[0]+1)*(boxB[3]-boxB[1]+1)
    denom = float(boxAArea + boxBArea - interArea)
    return interArea/denom if denom>0 else 0.0

def nms_numpy(boxes, scores, iou_thresh):
    if len(boxes)==0: return []
    idxs = np.argsort(scores)[::-1]
    keep=[]
    while len(idxs)>0:
        i=idxs[0]; keep.append(i)
        if len(idxs)==1: break
        rest=idxs[1:]; rem=[]
        for j in rest:
            if iou(boxes[i], boxes[j]) <= iou_thresh:
                rem.append(j)
        idxs = np.array(rem)
    return keep

def color_for_label(lbl):
    l = lbl.lower()
    if "person" in l: return (0,180,255)
    if any(x in l for x in ["car","bus","truck","motorbike"]): return (255,180,0)
    return (0,255,0)

# ---------------- Detector Thread ----------------
class DetectorThread(QtCore.QThread):
    frame_ready = QtCore.pyqtSignal(np.ndarray)
    tracked_ready = QtCore.pyqtSignal(dict)
    fps_update = QtCore.pyqtSignal(float)

    def __init__(self, cam_index=DEFAULT_CAM_INDEX, conf_thresh=0.45, smooth_alpha=0.18, parent=None):
        super().__init__(parent)
        self._running = False
        self.cam_index = cam_index
        self.conf_thresh = conf_thresh
        self.smooth_alpha = smooth_alpha
        self.cap = None
        self.model = None
        self.next_id = 1
        self.tracked = {}
        self._last_frame_time = None
        self._fps = 0.0

    def start_detector(self):
        if not self._running:
            self._running = True
            if self.cap is None:
                self.cap = cv2.VideoCapture(self.cam_index)
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_W)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_H)
            if self.model is None:
                try:
                    self.model = YOLO(MODEL_FILE)
                except Exception as e:
                    print("YOLO load error:", e)
                    self.model = None
            self.start()

    def stop_detector(self):
        self._running = False
        self.wait()
        try:
            if self.cap:
                self.cap.release()
        except:
            pass
        self.cap = None

    def run(self):
        # inference tuning
        SKIP_FRAMES = 1
        INFER_WIDTH = 640
        frame_idx = 0
        while self._running:
            if self.cap is None or (self.model is None):
                time.sleep(0.05); continue
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.02); continue
            h_orig, w_orig = frame.shape[:2]

            # FPS calc
            now = time.time()
            if self._last_frame_time is None:
                self._last_frame_time = now
            else:
                dt = now - self._last_frame_time
                if dt > 0:
                    self._fps = 0.9 * self._fps + 0.1 * (1.0/dt) if self._fps>0 else 1.0/dt
                self._last_frame_time = now
                self.fps_update.emit(self._fps)

            # control skipping
            do_infer = (frame_idx % SKIP_FRAMES) == 0
            frame_idx += 1

            detections = []
            if do_infer:
                # scale for inference
                scale = INFER_WIDTH / float(min(w_orig, h_orig))
                new_w = int(round(w_orig * scale))
                new_h = int(round(h_orig * scale))
                proc = cv2.resize(frame, (new_w, new_h))
                results = None
                try:
                    results = self.model(proc, verbose=False)
                except Exception as e:
                    results = None

                raw_boxes, raw_scores, raw_labels = [], [], []
                if results is not None:
                    for box in results[0].boxes:
                        arr = box.xyxy.cpu().numpy().ravel()
                        x1, y1, x2, y2 = arr[:4].tolist()
                        # map coords back
                        x1 = int(round(x1 / scale)); y1 = int(round(y1 / scale))
                        x2 = int(round(x2 / scale)); y2 = int(round(y2 / scale))
                        conf = float(box.conf.cpu().numpy().ravel()[0])
                        cls = int(box.cls[0])
                        label = self.model.names[cls].lower()
                        if conf < self.conf_thresh: continue
                        if not any(k in label for k in TARGET_KEYWORDS): continue
                        raw_boxes.append((x1, y1, x2, y2)); raw_scores.append(conf); raw_labels.append(label)

                if len(raw_boxes) > 0:
                    keep_ix = nms_numpy(np.array(raw_boxes), np.array(raw_scores), 0.3)
                    boxes = [raw_boxes[i] for i in keep_ix]
                    scores = [raw_scores[i] for i in keep_ix]
                    labels = [raw_labels[i] for i in keep_ix]
                else:
                    boxes, scores, labels = [], [], []

                for (box, score, label) in zip(boxes, scores, labels):
                    x1, y1, x2, y2 = box
                    cx = (x1 + x2) // 2; cy = (y1 + y2) // 2
                    detections.append({'box': box, 'centroid': (cx, cy), 'label': label, 'score': score})

            # --- tracking (greedy centroid + optional IoU) ---
            used_det = set(); used_ids = set()
            tracked_items = list(self.tracked.items())

            if len(tracked_items) > 0 and len(detections) > 0:
                dists = []
                for tidx, (tid, info) in enumerate(tracked_items):
                    tx, ty = info['centroid']; row=[]
                    for det in detections:
                        dx, dy = det['centroid']; row.append(math.hypot(tx - dx, ty - dy))
                    dists.append(row)
                dists = np.array(dists)

                while True:
                    tidx, didx = np.unravel_index(np.argmin(dists), dists.shape)
                    minval = dists[tidx, didx]
                    if minval > MAX_MATCH_DIST:
                        break
                    tid, info = tracked_items[tidx]
                    if tid in used_ids or didx in used_det:
                        dists[tidx, didx] = np.inf
                        if np.min(dists) == np.inf: break
                        continue
                    det = detections[didx]
                    # assign
                    self.tracked[tid]['centroid'] = det['centroid']
                    self.tracked[tid]['label'] = det['label']
                    self.tracked[tid]['lost'] = 0
                    # bbox smoothing (simple EMA)
                    bx = det['box']
                    if 'bbox_smooth' not in self.tracked[tid]:
                        self.tracked[tid]['bbox_smooth'] = tuple(bx)
                    else:
                        px1, py1, px2, py2 = self.tracked[tid]['bbox_smooth']
                        nx1, ny1, nx2, ny2 = bx
                        a = self.smooth_alpha
                        sx1 = int(round(px1 * (1 - a) + nx1 * a))
                        sy1 = int(round(py1 * (1 - a) + ny1 * a))
                        sx2 = int(round(px2 * (1 - a) + nx2 * a))
                        sy2 = int(round(py2 * (1 - a) + ny2 * a))
                        self.tracked[tid]['bbox_smooth'] = (sx1, sy1, sx2, sy2)
                    self.tracked[tid]['bbox'] = det['box']
                    self.tracked[tid]['score'] = det.get('score', 0.0)

                    used_ids.add(tid); used_det.add(didx)
                    dists[tidx, :] = np.inf; dists[:, didx] = np.inf
                    if np.isinf(dists).all(): break

            # unmatched detections -> new tracked ids
            for didx, det in enumerate(detections):
                if didx in used_det: continue
                if len(self.tracked) >= MAX_TRACKED: break
                tid = self.next_id; self.next_id += 1
                self.tracked[tid] = {
                    'centroid': det['centroid'],
                    'lost': 0,
                    'label': det['label'],
                    'created': time.time(),
                    'bbox': det['box'],
                    'bbox_smooth': tuple(det['box']),
                    'score': det.get('score', 0.0)
                }

            # increase lost counters
            for tid in list(self.tracked.keys()):
                if tid in used_ids: continue
                self.tracked[tid]['lost'] += 1
                if self.tracked[tid]['lost'] > LOST_TTL:
                    del self.tracked[tid]

            # build display_map
            det_centroids = {d['centroid'] for d in detections}
            visible_tids = [tid for tid, info in self.tracked.items() if info['centroid'] in det_centroids]
            visible_tids.sort(key=lambda t: self.tracked[t]['created'])
            display_map = {tid: idx + 1 for idx, tid in enumerate(visible_tids)}

            # draw frame overlays (use bbox_smooth)
            draw = frame.copy()
            for tid, info in list(self.tracked.items()):
                if tid not in display_map: continue
                b = info.get('bbox_smooth', info.get('bbox'))
                if not b: continue
                x1,y1,x2,y2 = map(int, b)
                col = color_for_label(info['label'])
                cv2.rectangle(draw, (x1,y1), (x2,y2), col, 2)
                cv2.putText(draw, f"{info['label']} #{display_map[tid]}", (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

            # emit frame and tracked snapshot
            self.frame_ready.emit(draw)
            snapshot = {tid: dict(info) for tid, info in self.tracked.items()}
            snapshot['_display_map'] = display_map
            self.tracked_ready.emit(snapshot)

            # small sleep for skipped frames
            if not do_infer:
                time.sleep(0.005)

        # cleanup on exit
        try:
            if self.cap:
                self.cap.release()
        except:
            pass

    # simple setters for live tuning
    def set_conf_thresh(self, v):
        self.conf_thresh = float(v)
    def set_smooth_alpha(self, v):
        self.smooth_alpha = float(v)

# ---------------- MainWindow (with controls) ----------------
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Phase-1 Dashboard (Detector Only)")
        self.showMaximized()

        # central layout
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QVBoxLayout(central)

        # Top control bar
        ctrl_bar = QtWidgets.QHBoxLayout()
        main_layout.addLayout(ctrl_bar)

        # Detector start/stop
        self.btn_detector = QtWidgets.QPushButton("Start Detector")
        self.btn_detector.setCheckable(True)
        self.btn_detector.clicked.connect(self.on_detector_toggle)
        ctrl_bar.addWidget(self.btn_detector)

        # Camera selector
        self.cam_combo = QtWidgets.QComboBox()
        self._probe_cameras()
        ctrl_bar.addWidget(QtWidgets.QLabel("Camera:"))
        ctrl_bar.addWidget(self.cam_combo)
        self.btn_cam_switch = QtWidgets.QPushButton("Switch Camera")
        self.btn_cam_switch.clicked.connect(self.on_switch_camera)
        ctrl_bar.addWidget(self.btn_cam_switch)

        # Confidence slider
        ctrl_bar.addWidget(QtWidgets.QLabel("Conf:"))
        self.conf_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.conf_slider.setRange(1, 99)  # represents 0.01 .. 0.99
        self.conf_slider.setValue(int(0.45 * 100))
        self.conf_slider.valueChanged.connect(self.on_conf_change)
        ctrl_bar.addWidget(self.conf_slider)
        self.conf_label = QtWidgets.QLabel("0.45")
        ctrl_bar.addWidget(self.conf_label)

        # Smoothing slider
        ctrl_bar.addWidget(QtWidgets.QLabel("Smooth:"))
        self.smooth_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.smooth_slider.setRange(0, 80)  # 0.00 .. 0.80
        self.smooth_slider.setValue(int(0.18 * 100))
        self.smooth_slider.valueChanged.connect(self.on_smooth_change)
        ctrl_bar.addWidget(self.smooth_slider)
        self.smooth_label = QtWidgets.QLabel("0.18")
        ctrl_bar.addWidget(self.smooth_label)

        # FPS readout and snapshot
        self.fps_label = QtWidgets.QLabel("FPS: 0.0")
        ctrl_bar.addWidget(self.fps_label)
        self.btn_snapshot = QtWidgets.QPushButton("Snapshot")
        self.btn_snapshot.clicked.connect(self.on_snapshot)
        ctrl_bar.addWidget(self.btn_snapshot)

        ctrl_bar.addStretch()

        # Video + table stacked vertically
        self.video_label = QtWidgets.QLabel()
        self.video_label.setStyleSheet("background: black;")
        self.video_label.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)
        main_layout.addWidget(self.video_label, stretch=8)

        self.table = QtWidgets.QTableWidget(0,4)
        self.table.setHorizontalHeaderLabels(["ID","Label","Score","Time"])
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.setFixedHeight(160)
        main_layout.addWidget(self.table, stretch=2)

        # threads initial state
        self.detector = None
        self.latest_frame = None
        self.latest_tracked = {}

        # create snapshot dir
        os.makedirs("snapshots", exist_ok=True)

        # initialize sliders labels
        self.on_conf_change(self.conf_slider.value())
        self.on_smooth_change(self.smooth_slider.value())

    # ---------------- UI / thread control ----------------
    def _probe_cameras(self, max_probe=6):
        self.cam_combo.clear()
        valid = []
        for i in range(max_probe):
            cap = cv2.VideoCapture(i)
            ok = cap.isOpened()
            cap.release()
            if ok:
                valid.append(str(i))
        if not valid:
            valid = [str(DEFAULT_CAM_INDEX)]
        self.cam_combo.addItems(valid)
        # set default selection
        if str(DEFAULT_CAM_INDEX) in valid:
            self.cam_combo.setCurrentText(str(DEFAULT_CAM_INDEX))

    def on_detector_toggle(self, checked):
        if checked:
            cam_idx = int(self.cam_combo.currentText())
            conf = self.conf_slider.value() / 100.0
            smooth = self.smooth_slider.value() / 100.0
            if self.detector:
                try:
                    self.detector.stop_detector()
                except: pass
            self.detector = DetectorThread(cam_index=cam_idx, conf_thresh=conf, smooth_alpha=smooth)
            self.detector.frame_ready.connect(self.show_frame)
            self.detector.tracked_ready.connect(self.update_tracked)
            self.detector.fps_update.connect(self.on_fps)
            self.detector.start_detector()
            self.btn_detector.setText("Stop Detector")
        else:
            if self.detector:
                self.detector.stop_detector()
                self.detector = None
            self.btn_detector.setText("Start Detector")
            self.fps_label.setText("FPS: 0.0")
            self.video_label.clear()

    def on_switch_camera(self):
        if not self.cam_combo.currentText():
            return
        cur = int(self.cam_combo.currentText())
        if self.detector:
            self.detector.stop_detector()
            time.sleep(0.1)
            conf = self.conf_slider.value() / 100.0
            smooth = self.smooth_slider.value() / 100.0
            self.detector = DetectorThread(cam_index=cur, conf_thresh=conf, smooth_alpha=smooth)
            self.detector.frame_ready.connect(self.show_frame)
            self.detector.tracked_ready.connect(self.update_tracked)
            self.detector.fps_update.connect(self.on_fps)
            self.detector.start_detector()

    def on_conf_change(self, val):
        v = val / 100.0
        self.conf_label.setText(f"{v:.2f}")
        if self.detector:
            self.detector.set_conf_thresh(v)

    def on_smooth_change(self, val):
        v = val / 100.0
        self.smooth_label.setText(f"{v:.2f}")
        if self.detector:
            self.detector.set_smooth_alpha(v)

    def on_fps(self, f):
        self.fps_label.setText(f"FPS: {f:.2f}")

    def on_snapshot(self):
        if self.latest_frame is None:
            QtWidgets.QMessageBox.information(self, "Snapshot", "No frame available")
            return
        ts = int(time.time())
        path = os.path.join("snapshots", f"snap_{ts}.jpg")
        cv2.imwrite(path, self.latest_frame)
        QtWidgets.QMessageBox.information(self, "Snapshot", f"Saved: {path}")

    # ---------------- frame/tracking handlers ----------------
    def show_frame(self, img):
        self.latest_frame = img
        h,w = img.shape[:2]
        qimg = QtGui.QImage(img.data, w, h, img.strides[0], QtGui.QImage.Format_BGR888)
        pix = QtGui.QPixmap.fromImage(qimg)
        scaled = pix.scaled(self.video_label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        self.video_label.setPixmap(scaled)

    def update_tracked(self, data):
        self.latest_tracked = data
        self.update_table()

    def update_table(self):
        self.table.setRowCount(0)
        disp = self.latest_tracked.get('_display_map', {})
        items = sorted(disp.items(), key=lambda x: x[1])
        for tid, disp_id in items:
            inf = self.latest_tracked.get(tid, {})
            r = self.table.rowCount()
            self.table.insertRow(r)
            self.table.setItem(r, 0, QtWidgets.QTableWidgetItem(str(disp_id)))
            self.table.setItem(r, 1, QtWidgets.QTableWidgetItem(inf.get('label','')))
            self.table.setItem(r, 2, QtWidgets.QTableWidgetItem(f"{inf.get('score',0):.2f}"))
            t = time.strftime("%H:%M:%S", time.localtime(inf.get('created', time.time())))
            self.table.setItem(r, 3, QtWidgets.QTableWidgetItem(t))

    def resizeEvent(self, event):
        # force redraw on resize
        super().resizeEvent(event)
        QtCore.QTimer.singleShot(10, self._redraw_video)

    def _redraw_video(self):
        if self.latest_frame is not None:
            self.show_frame(self.latest_frame)

# ---------------- bootstrap ----------------
def main():
    app = QtWidgets.QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
