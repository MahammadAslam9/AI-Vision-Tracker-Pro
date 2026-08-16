import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import time
from pathlib import Path
from collections import Counter
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
import av


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="AI Vision Tracker Pro",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# LOAD CSS
# ============================================================

css_file = Path("dashboard.css")

if css_file.exists():
    st.markdown(
        f"<style>{css_file.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True
    )


# ============================================================
# SESSION STATE
# ============================================================

defaults = {
    "objects": 0,
    "types": 0,
    "fps": 0.0,
    "tracked": 0,
    "confidence": 0.0,
    "history": [],
    "object_counts": {}
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# HERO HEADER
# ============================================================

st.html("""
<div class="hero">

    <div class="hero-title">
        🎯 AI Vision Tracker Pro
    </div>

    <div class="hero-subtitle">
        Real-Time Object Detection & Multi-Object Tracking
        <span class="online">● SYSTEM ONLINE</span>
    </div>

</div>
""")


# ============================================================
# SYSTEM STATUS
# ============================================================

status1, status2, status3, status4 = st.columns(4)

with status1:
    st.markdown(
        '<div class="status-online">🟢 YOLO Engine Online</div>',
        unsafe_allow_html=True
    )

with status2:
    st.markdown(
        '<div class="status-ai">🤖 AI Model Ready</div>',
        unsafe_allow_html=True
    )

with status3:
    st.markdown(
        '<div class="status-online">🟢 BoT-SORT Ready</div>',
        unsafe_allow_html=True
    )

with status4:
    st.markdown(
        '<div class="status-ai">⚡ CPU Inference</div>',
        unsafe_allow_html=True
    )

st.markdown("<br>", unsafe_allow_html=True)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    return YOLO("yolo26n.pt")


model = load_model()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("⚙️ Control Panel")

st.sidebar.markdown(
    "### 🎥 Input Source"
)

mode = st.sidebar.radio(
    "Choose Detection Mode",
    [
        "📸 Multiple Images",
        "🎬 Video Tracking",
        "📷 Live Webcam"
    ]
)

confidence = st.sidebar.slider(
    "🎚️ Confidence Threshold",
    0.10,
    1.00,
    0.40,
    0.05
)

st.sidebar.markdown("---")

st.sidebar.markdown("### 🤖 AI Configuration")

st.sidebar.write(
    "**Model:** YOLO26 Nano"
)

st.sidebar.write(
    "**Tracker:** BoT-SORT"
)

st.sidebar.write(
    "**Framework:** Ultralytics"
)

st.sidebar.write(
    "**Vision:** OpenCV"
)

st.sidebar.markdown("---")

st.sidebar.success(
    "System Ready"
)


# ============================================================
# ANALYTICS HEADER
# ============================================================

st.markdown(
    '<div class="section-title">📊 Detection Analytics</div>',
    unsafe_allow_html=True
)


# ============================================================
# MAIN METRICS
# ============================================================

metric1, metric2, metric3, metric4 = st.columns(4)

with metric1:

    st.metric(
        "🎯 Objects Detected",
        st.session_state.objects
    )

with metric2:

    st.metric(
        "📦 Object Types",
        st.session_state.types
    )

with metric3:

    st.metric(
        "⚡ Processing FPS",
        f"{st.session_state.fps:.1f}"
    )

with metric4:

    st.metric(
        "🆔 Tracked Objects",
        st.session_state.tracked
    )


# ============================================================
# SECONDARY METRIC
# ============================================================

st.markdown("<br>", unsafe_allow_html=True)

c1, c2 = st.columns(2)

with c1:

    st.metric(
        "🎯 Average Confidence",
        f"{st.session_state.confidence:.1%}"
    )

with c2:

    total_history = len(
        st.session_state.history
    )

    st.metric(
        "📈 Detection Events",
        total_history
    )


st.divider()


# ============================================================
# FUNCTION — UPDATE ANALYTICS
# ============================================================

def update_analytics(
    object_names,
    confidence_values=None,
    tracking_ids=None,
    fps=0.0
):

    if confidence_values is None:
        confidence_values = []

    if tracking_ids is None:
        tracking_ids = []

    object_count = len(object_names)

    object_types = len(
        set(object_names)
    )

    average_confidence = 0.0

    if confidence_values:

        average_confidence = (
            sum(confidence_values)
            / len(confidence_values)
        )

    st.session_state.objects = object_count

    st.session_state.types = object_types

    st.session_state.fps = fps

    st.session_state.tracked = len(
        set(tracking_ids)
    )

    st.session_state.confidence = (
        average_confidence
    )

    counts = Counter(
        object_names
    )

    st.session_state.object_counts = dict(
        counts
    )

    if object_names:

        st.session_state.history.append(
            {
                "objects": object_count,
                "types": object_types,
                "time": time.strftime("%H:%M:%S")
            }
        )

        # Keep only latest 20 events

        st.session_state.history = (
            st.session_state.history[-20:]
        )


# ============================================================
# MODE 1 — MULTIPLE IMAGES
# ============================================================

if mode == "📸 Multiple Images":

    st.header(
        "📸 Multiple Image Detection"
    )

    uploaded_images = st.file_uploader(
        "Upload one or more images",
        type=[
            "jpg",
            "jpeg",
            "png",
            "webp"
        ],
        accept_multiple_files=True
    )

    if uploaded_images:

        st.success(
            f"✅ {len(uploaded_images)} image(s) uploaded"
        )

        overall_objects = []

        overall_confidence = []

        for index, uploaded_image in enumerate(
            uploaded_images
        ):

            st.markdown("---")

            st.subheader(
                f"📷 Image {index + 1} — "
                f"{uploaded_image.name}"
            )

            file_bytes = uploaded_image.read()

            image = cv2.imdecode(
                np.frombuffer(
                    file_bytes,
                    np.uint8
                ),
                cv2.IMREAD_COLOR
            )

            if image is None:

                st.error(
                    f"❌ Could not read "
                    f"{uploaded_image.name}"
                )

                continue

            start_time = time.time()

            results = model.predict(
                image,
                conf=confidence,
                verbose=False
            )

            elapsed = (
                time.time() - start_time
            )

            result = results[0]

            annotated = result.plot()

            detected_objects = []

            confidence_values = []

            if result.boxes is not None:

                for box in result.boxes:

                    class_id = int(
                        box.cls[0]
                    )

                    class_name = model.names[
                        class_id
                    ]

                    score = float(
                        box.conf[0]
                    )

                    detected_objects.append(
                        class_name
                    )

                    confidence_values.append(
                        score
                    )

                    overall_objects.append(
                        class_name
                    )

                    overall_confidence.append(
                        score
                    )

            fps = (
                1 / elapsed
                if elapsed > 0
                else 0
            )

            update_analytics(
                detected_objects,
                confidence_values,
                detected_objects,
                fps
            )

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    cv2.cvtColor(
                        image,
                        cv2.COLOR_BGR2RGB
                    ),
                    caption="Original Image",
                    use_container_width=True
                )

            with col2:

                st.image(
                    cv2.cvtColor(
                        annotated,
                        cv2.COLOR_BGR2RGB
                    ),
                    caption="AI Detection Result",
                    use_container_width=True
                )

            m1, m2, m3 = st.columns(3)

            m1.metric(
                "🎯 Objects",
                len(detected_objects)
            )

            m2.metric(
                "📦 Types",
                len(set(detected_objects))
            )

            if confidence_values:

                avg = (
                    sum(confidence_values)
                    / len(confidence_values)
                )

                m3.metric(
                    "🎯 Confidence",
                    f"{avg:.1%}"
                )

            else:

                m3.metric(
                    "🎯 Confidence",
                    "—"
                )

            if detected_objects:

                counts = Counter(
                    detected_objects
                )

                st.markdown(
                    "### 🔎 Detected Objects"
                )

                for name, count in (
                    counts.most_common()
                ):

                    st.write(
                        f"• **{name.title()}** × {count}"
                    )

            else:

                st.warning(
                    "No objects detected."
                )

            success, encoded = cv2.imencode(
                ".jpg",
                annotated
            )

            if success:

                st.download_button(
                    "⬇️ Download Detection",
                    encoded.tobytes(),
                    file_name=(
                        f"detected_"
                        f"{uploaded_image.name}"
                    ),
                    mime="image/jpeg",
                    key=f"download_{index}"
                )


        # ====================================================
        # OVERALL IMAGE ANALYTICS
        # ====================================================

        st.markdown("---")

        st.subheader(
            "📊 Overall Detection Summary"
        )

        if overall_objects:

            overall_counts = Counter(
                overall_objects
            )

            cols = st.columns(
                min(
                    len(overall_counts),
                    4
                )
            )

            for index, (
                name,
                count
            ) in enumerate(
                overall_counts.most_common()
            ):

                cols[
                    index % len(cols)
                ].metric(
                    name.title(),
                    count
                )

            st.success(
                f"🎯 Total objects detected: "
                f"{len(overall_objects)}"
            )


# ============================================================
# MODE 2 — VIDEO TRACKING
# ============================================================

elif mode == "🎬 Video Tracking":

    st.header(
        "🎬 Video Object Detection & Tracking"
    )

    uploaded_video = st.file_uploader(
        "Upload a video",
        type=[
            "mp4",
            "avi",
            "mov",
            "mkv"
        ]
    )

    if uploaded_video:

        temp_file = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        )

        temp_file.write(
            uploaded_video.read()
        )

        temp_file.close()

        cap = cv2.VideoCapture(
            temp_file.name
        )

        if not cap.isOpened():

            st.error(
                "❌ Could not open video."
            )

            os.unlink(
                temp_file.name
            )

        else:

            total_frames = int(
                cap.get(
                    cv2.CAP_PROP_FRAME_COUNT
                )
            )

            frame_placeholder = st.empty()

            progress = st.progress(0)

            c1, c2, c3, c4 = st.columns(4)

            frame_number = 0

            start_time = time.time()

            all_objects = []

            all_tracking_ids = set()

            status = st.empty()

            status.info(
                "🔄 Processing video..."
            )

            while True:

                success, frame = cap.read()

                if not success:
                    break

                frame_number += 1

                results = model.track(
                    frame,
                    persist=True,
                    tracker="botsort.yaml",
                    conf=confidence,
                    verbose=False
                )

                result = results[0]

                annotated = result.plot()

                current_objects = []

                current_confidence = []

                current_tracking_ids = []

                if result.boxes is not None:

                    for box in result.boxes:

                        class_id = int(
                            box.cls[0]
                        )

                        name = model.names[
                            class_id
                        ]

                        score = float(
                            box.conf[0]
                        )

                        current_objects.append(
                            name
                        )

                        current_confidence.append(
                            score
                        )

                        all_objects.append(
                            name
                        )

                        if box.id is not None:

                            tracking_id = int(
                                box.id[0]
                            )

                            current_tracking_ids.append(
                                tracking_id
                            )

                            all_tracking_ids.add(
                                tracking_id
                            )

                elapsed = (
                    time.time()
                    - start_time
                )

                fps = (
                    frame_number / elapsed
                    if elapsed > 0
                    else 0
                )

                update_analytics(
                    current_objects,
                    current_confidence,
                    current_tracking_ids,
                    fps
                )

                c1.metric(
                    "🎯 Current Objects",
                    len(current_objects)
                )

                c2.metric(
                    "📦 Object Types",
                    len(set(current_objects))
                )

                c3.metric(
                    "⚡ FPS",
                    f"{fps:.1f}"
                )

                c4.metric(
                    "🆔 Tracked",
                    len(current_tracking_ids)
                )

                frame_placeholder.image(
                    cv2.cvtColor(
                        annotated,
                        cv2.COLOR_BGR2RGB
                    ),
                    channels="RGB",
                    use_container_width=True
                )

                if total_frames > 0:

                    progress.progress(
                        min(
                            frame_number
                            / total_frames,
                            1.0
                        )
                    )

            cap.release()

            os.unlink(
                temp_file.name
            )

            progress.progress(1.0)

            status.success(
                "✅ Video processing completed!"
            )

            st.markdown("---")

            st.subheader(
                "📊 Video Summary"
            )

            st.metric(
                "🆔 Unique Tracking IDs",
                len(all_tracking_ids)
            )

            if all_objects:

                video_counts = Counter(
                    all_objects
                )

                st.markdown(
                    "### 🔎 Objects Found"
                )

                for name, count in (
                    video_counts.most_common()
                ):

                    st.write(
                        f"• **{name.title()}** — "
                        f"{count} detections"
                    )


# ============================================================
# MODE 3 — LIVE WEBCAM
# ============================================================

else:

    st.header(
        "📷 Live Webcam Detection & Tracking"
    )

    st.info(
        "Allow camera access when your browser "
        "asks for permission, then click START."
    )

class ObjectTrackingProcessor(VideoProcessorBase):

    def __init__(self):

        self.confidence = confidence

        # Performance settings
        self.frame_skip = 2
        self.frame_number = 0

        # FPS
        self.start_time = time.time()
        self.processed_frames = 0
        self.fps = 0.0

        # Detection information
        self.object_count = 0
        self.object_types = 0
        self.tracking_ids = set()
        self.confidence_value = 0.0
        self.object_names = []

        # Store latest detections
        self.last_detections = []

        # Last annotated frame
        self.last_result = None

    def recv(self, frame):

        image = frame.to_ndarray(
            format="bgr24"
        )

        self.frame_number += 1

        # ====================================================
        # RUN AI ONLY EVERY 2ND FRAME
        # ====================================================

        run_detection = (
            self.frame_number % self.frame_skip == 0
            or self.last_result is None
        )

        if run_detection:

            results = model.track(
                image,
                persist=True,
                tracker="botsort.yaml",

                # Smaller image = much faster CPU inference
                imgsz=320,

                conf=self.confidence,

                # Reduce unnecessary logging
                verbose=False
            )

            result = results[0]

            self.last_detections = []

            objects = []
            ids = []
            confidence_values = []

            if result.boxes is not None:

                for box in result.boxes:

                    class_id = int(
                        box.cls[0]
                    )

                    class_name = model.names[
                        class_id
                    ]

                    score = float(
                        box.conf[0]
                    )

                    coordinates = (
                        box.xyxy[0]
                        .cpu()
                        .numpy()
                        .astype(int)
                    )

                    x1, y1, x2, y2 = coordinates

                    tracking_id = None

                    if box.id is not None:

                        tracking_id = int(
                            box.id[0]
                        )

                        ids.append(
                            tracking_id
                        )

                    detection = {
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "name": class_name,
                        "confidence": score,
                        "id": tracking_id
                    }

                    self.last_detections.append(
                        detection
                    )

                    objects.append(
                        class_name
                    )

                    confidence_values.append(
                        score
                    )

            # Update analytics

            self.object_count = len(
                objects
            )

            self.object_types = len(
                set(objects)
            )

            self.tracking_ids = set(
                ids
            )

            self.object_names = objects

            if confidence_values:

                self.confidence_value = (
                    sum(confidence_values)
                    / len(confidence_values)
                )

            # =================================================
            # FPS
            # =================================================

            self.processed_frames += 1

            elapsed = (
                time.time()
                - self.start_time
            )

            if elapsed > 0:

                self.fps = (
                    self.processed_frames
                    / elapsed
                )

        # ====================================================
        # DRAW CURRENT DETECTIONS
        # ====================================================

        annotated = image.copy()

        for detection in self.last_detections:

            x1 = detection["x1"]
            y1 = detection["y1"]
            x2 = detection["x2"]
            y2 = detection["y2"]

            name = detection["name"]

            score = detection["confidence"]

            tracking_id = detection["id"]

            # Bounding box

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (0, 255, 120),
                2
            )

            # Label

            if tracking_id is not None:

                label = (
                    f"ID {tracking_id} | "
                    f"{name} "
                    f"{score:.2f}"
                )

            else:

                label = (
                    f"{name} "
                    f"{score:.2f}"
                )

            # Label background

            (tw, th), _ = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                2
            )

            cv2.rectangle(
                annotated,
                (x1, max(0, y1 - th - 10)),
                (x1 + tw + 8, y1),
                (0, 255, 120),
                -1
            )

            cv2.putText(
                annotated,
                label,
                (x1 + 4, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                2
            )

        # ====================================================
        # PERFORMANCE HUD
        # ====================================================

        cv2.rectangle(
            annotated,
            (10, 10),
            (350, 125),
            (15, 23, 42),
            -1
        )

        cv2.putText(
            annotated,
            f"OBJECTS : {self.object_count}",
            (25, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotated,
            f"TYPES   : {self.object_types}",
            (25, 63),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotated,
            f"TRACKED : {len(self.tracking_ids)}",
            (25, 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotated,
            f"FPS     : {self.fps:.1f}",
            (25, 113),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 120),
            2
        )
        self.last_result = annotated

        return av.VideoFrame.from_ndarray(
            annotated,
            format="bgr24"
        )


# ========================================================
# WEBRTC
# ========================================================
# ========================================================
# WEBRTC
# ========================================================

rtc_config = RTCConfiguration(
    {
        "iceServers": [
            {
                "urls": [
                    "stun:stun.l.google.com:19302"
                ]
            }
        ]
    }
)

ctx = webrtc_streamer(
    key="object-tracking",
    video_processor_factory=ObjectTrackingProcessor,
    rtc_configuration=rtc_config,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)
     


    # ========================================================
    # WEBCAM ANALYTICS
    # ========================================================

if ctx.video_processor:

        processor = ctx.video_processor

        st.markdown("---")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "🎯 Objects",
            processor.object_count
        )

        c2.metric(
            "📦 Types",
            processor.object_types
        )

        c3.metric(
            "🆔 Tracked",
            len(processor.tracking_ids)
        )

        c4.metric(
            "⚡ FPS",
            f"{processor.fps:.1f}"
        )

        st.markdown("---")

        w1, w2 = st.columns(2)

        with w1:

            st.metric(
                "🎯 Average Confidence",
                f"{processor.confidence_value:.1%}"
            )

        with w2:

            if processor.object_names:

                webcam_counts = Counter(
                    processor.object_names
                )

                st.write(
                    "### 🔎 Current Objects"
                )

                for name, count in (
                    webcam_counts.most_common()
                ):

                    st.write(
                        f"• **{name.title()}** × {count}"
                    )

            else:

                st.info(
                    "No objects currently detected."
                )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.html("""
<div class="footer">
    🎯 AI Vision Tracker Pro
    &nbsp;•&nbsp;
    YOLO + BoT-SORT + OpenCV + Streamlit
    <br>
    Real-Time Computer Vision System
</div>
""")