import streamlit as st
import cv2
from streamlit_option_menu import option_menu
import numpy as np
from keras.models import load_model
try:
    from cvzone.FaceDetectionModule import FaceDetector
    _face_detector_available = True
except Exception:
    _face_detector_available = False
from PIL import Image
import pickle
import tempfile
import os

try:
    from transformers import BertTokenizer, BertForQuestionAnswering
    import torch
    _transformers_available = True
except Exception:
    _transformers_available = False

# ── Models ────────────────────────────────────────────────────────────────────
model = load_model('models/newmodel.h5')
with open('models/nbmodel1.pkl', 'rb') as f:
    loaded_model = pickle.load(f)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Autism Early Detection", page_icon="🧩", layout="wide")

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: #f0f0f0;
}
[data-testid="stSidebar"] {
    background: #12122a;
    border-right: 1px solid rgba(255,255,255,0.08);
}
[data-testid="stSidebar"] * { color: #ccc; }
h1, h2, h3 { color: #fff; }
.gradient-title {
    font-size: 2.2em;
    font-weight: 800;
    background: linear-gradient(90deg, #00d4ff, #7b2ff7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
}
.card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    height: 100%;
}
.card h3 { font-size: 1.1em; margin: 8px 0; color: #00d4ff; }
.card p  { font-size: 0.9em; color: #bbb; margin: 0; }
.result-red {
    background: linear-gradient(135deg, #ff416c, #ff4b2b);
    border-radius: 12px; padding: 20px; text-align: center;
    font-size: 1.3em; font-weight: 700; color: white; margin: 16px 0;
}
.result-orange {
    background: linear-gradient(135deg, #f7971e, #ffd200);
    border-radius: 12px; padding: 20px; text-align: center;
    font-size: 1.3em; font-weight: 700; color: #111; margin: 16px 0;
}
.result-green {
    background: linear-gradient(135deg, #11998e, #38ef7d);
    border-radius: 12px; padding: 20px; text-align: center;
    font-size: 1.3em; font-weight: 700; color: white; margin: 16px 0;
}
.info-bar {
    background: rgba(0,212,255,0.1);
    border-left: 4px solid #00d4ff;
    border-radius: 6px;
    padding: 14px 18px;
    margin: 14px 0;
    font-size: 0.9em;
    color: #ccc;
}
div[data-testid="stTabs"] button {
    color: #aaa;
    font-weight: 600;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #00d4ff;
    border-bottom-color: #00d4ff;
}
</style>
""", unsafe_allow_html=True)

# ── Camera / detector ─────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
try:
    detector = FaceDetector() if _face_detector_available else None
except Exception:
    detector = None
    _face_detector_available = False

# ── Sidebar navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧩 Autism Detection")
    st.markdown("<hr style='border-color:rgba(255,255,255,0.1)'>", unsafe_allow_html=True)
    selected = option_menu(
        menu_title=None,
        options=["Home", "Image Analysis", "Video Analysis", "Questionnaire", "Autism Chatbot"],
        icons=["house-fill", "image-fill", "camera-video-fill", "clipboard2-check-fill", "chat-dots-fill"],
        default_index=0,
        styles={
            "container": {"padding": "0", "background-color": "transparent"},
            "icon": {"color": "#00d4ff", "font-size": "17px"},
            "nav-link": {"color": "#ccc", "font-size": "15px", "padding": "10px 14px", "border-radius": "8px"},
            "nav-link-selected": {"background-color": "rgba(0,212,255,0.15)", "color": "white"},
        },
    )
    st.markdown("<hr style='border-color:rgba(255,255,255,0.1)'>", unsafe_allow_html=True)
    st.markdown(
        "<p style='font-size:0.78em;color:#666;text-align:center'>"
        "CNN + ML-based ASD screening<br>Not a clinical diagnosis.</p>",
        unsafe_allow_html=True,
    )

# ── Helpers ───────────────────────────────────────────────────────────────────
def _predict_pil(pil_img):
    try:
        img = pil_img.convert("RGB").resize((128, 128))
        arr = np.expand_dims(np.array(img), axis=0) / 255.0
        return model.predict(arr, verbose=0)
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None


def _show_result(result):
    if result is None:
        return
    prob_a = float(result[0][0]) * 100
    prob_n = float(result[0][1]) * 100
    c1, c2 = st.columns(2)
    c1.metric("Autistic probability",     f"{prob_a:.1f}%")
    c2.metric("Non-autistic probability", f"{prob_n:.1f}%")
    if result[0][1] <= 0.95:
        st.markdown(f'<div class="result-red">⚠ Likely Autistic &nbsp;({prob_a:.1f}%)</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="result-green">✓ Non-Autistic &nbsp;({prob_n:.1f}%)</div>', unsafe_allow_html=True)


def _preprocess_face(face_img, size=(128, 128)):
    if face_img is None or isinstance(face_img, int) or face_img.size == 0:
        return None
    return np.expand_dims(cv2.resize(face_img, size) / 255.0, axis=0)


# ── Home ──────────────────────────────────────────────────────────────────────
def home_section():
    st.markdown('<div class="gradient-title">Early Prediction of Autism Spectrum Disorder</div>', unsafe_allow_html=True)
    st.markdown("<p style='color:#aaa;margin-bottom:24px'>An AI-powered screening tool for parents, caregivers, and clinicians.</p>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""<div class="card"><div style="font-size:2.2em">🧠</div>
        <h3>What is ASD?</h3>
        <p>A neurodevelopmental condition affecting communication, social interaction, and behaviour across a wide spectrum.</p>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="card"><div style="font-size:2.2em">🔍</div>
        <h3>Early Detection</h3>
        <p>Diagnosis before age 3 leads to significantly better therapeutic outcomes and quality of life improvements.</p>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class="card"><div style="font-size:2.2em">⚡</div>
        <h3>How It Works</h3>
        <p>CNN facial analysis + ML questionnaire scoring give a combined probability estimate for autism risk.</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    ca, cb = st.columns(2)
    with ca:
        st.subheader("Q-Chat Score Distribution")
        try:
            st.image("plot.png", use_container_width=True)
        except Exception:
            st.info("Chart unavailable.")
    with cb:
        st.subheader("Gender Distribution")
        try:
            st.image("piechart.png", use_container_width=True)
        except Exception:
            st.info("Chart unavailable.")

    st.markdown("""<div class="info-bar">
    <b>Disclaimer:</b> This tool assists screening only — it is not a clinical diagnosis.
    Always consult a qualified healthcare professional for a formal assessment.
    </div>""", unsafe_allow_html=True)


# ── Image Analysis ────────────────────────────────────────────────────────────
def image_analysis_section():
    st.markdown('<div class="gradient-title">Image Analysis</div>', unsafe_allow_html=True)
    st.markdown("<p style='color:#aaa'>Analyse a facial image for autism indicators using the trained CNN model.</p>", unsafe_allow_html=True)

    tab_upload, tab_cam, tab_live = st.tabs(["📁  Upload Image", "📷  Webcam Snapshot", "🎥  Live Detection"])

    with tab_upload:
        st.subheader("Upload a facial image")
        uploaded = st.file_uploader("Choose JPG / PNG", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        if uploaded:
            col1, col2 = st.columns([1, 1])
            with col1:
                st.image(uploaded, caption="Uploaded image", use_container_width=True)
            with col2:
                with st.spinner("Analysing…"):
                    pil_img = Image.open(uploaded)
                    result  = _predict_pil(pil_img)
                _show_result(result)
        else:
            st.markdown('<div class="info-bar">Upload a clear frontal facial photo (JPG or PNG).</div>', unsafe_allow_html=True)

    with tab_cam:
        st.subheader("Webcam Snapshot")
        st.markdown("Click **Take Photo** to capture a frame from your webcam for instant analysis.")
        camera_img = st.camera_input("Capture", label_visibility="collapsed")
        if camera_img:
            pil_img = Image.open(camera_img)
            col1, col2 = st.columns([1, 1])
            with col1:
                st.image(pil_img, caption="Captured frame", use_container_width=True)
            with col2:
                with st.spinner("Analysing…"):
                    result = _predict_pil(pil_img)
                _show_result(result)

    with tab_live:
        st.subheader("Live Camera Detection")
        if not _face_detector_available or detector is None:
            st.warning(
                "Live face detection is unavailable — the installed version of **mediapipe** no longer "
                "includes the `solutions` API used by cvzone.\n\n"
                "Use the **Webcam Snapshot** tab as a real-time alternative."
            )
        else:
            col_btn1, col_btn2 = st.columns(2)
            start_btn = col_btn1.button("▶  Start Live Feed")
            stop_btn  = col_btn2.button("⏹  Stop")
            frame_ph  = st.empty()
            if start_btn:
                while cap.isOpened() and not stop_btn:
                    ret, frame = cap.read()
                    if not ret:
                        st.error("Cannot access camera.")
                        break
                    frame, bboxs = detector.findFaces(frame)
                    for bbox in bboxs:
                        x, y, w, h = bbox["bbox"]
                        face_tensor = _preprocess_face(frame[y:y+h, x:x+w])
                        if face_tensor is not None:
                            pred  = model.predict(face_tensor, verbose=0)
                            label = "Autistic" if pred[0][0] <= 0.95 else "Non-Autistic"
                            color = (0, 0, 255) if label == "Autistic" else (0, 220, 80)
                            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                            cv2.putText(frame, label, (x, y - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    frame_ph.image(frame, channels="BGR", use_container_width=True)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                cap.release()
                cv2.destroyAllWindows()


# ── Video Analysis ────────────────────────────────────────────────────────────
def video_analysis_section():
    st.markdown('<div class="gradient-title">Video Analysis</div>', unsafe_allow_html=True)
    st.markdown("<p style='color:#aaa'>Upload a video — the app samples frames and aggregates autism probability.</p>", unsafe_allow_html=True)

    uploaded_video = st.file_uploader("Upload video (MP4 / AVI / MOV)", type=["mp4", "avi", "mov"])
    if uploaded_video is None:
        st.markdown('<div class="info-bar">Upload a video file containing clear facial footage for best results.</div>', unsafe_allow_html=True)
        return

    sample_every = st.slider("Sample every N frames", 10, 120, 30, 10,
                             help="Lower = more samples, slower; Higher = fewer samples, faster")

    if not st.button("Analyse Video", use_container_width=True):
        return

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(uploaded_video.read())
        tmp_path = tmp.name

    vcap         = cv2.VideoCapture(tmp_path)
    total_frames = int(vcap.get(cv2.CAP_PROP_FRAME_COUNT))
    scores       = []
    frame_ph     = st.empty()
    progress_bar = st.progress(0)
    status_txt   = st.empty()
    idx          = 0

    while vcap.isOpened():
        ret, frame = vcap.read()
        if not ret:
            break
        if idx % sample_every == 0:
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = _predict_pil(Image.fromarray(rgb))
            if result is not None:
                scores.append(float(result[0][0]))
            frame_ph.image(rgb, caption=f"Frame {idx}", use_container_width=True)
        progress_bar.progress(min(idx / max(total_frames, 1), 1.0))
        status_txt.text(f"Frame {idx} / {total_frames}  |  Samples collected: {len(scores)}")
        idx += 1

    vcap.release()
    os.unlink(tmp_path)
    progress_bar.empty()
    status_txt.empty()
    frame_ph.empty()

    if not scores:
        st.error("No valid frames could be analysed.")
        return

    avg_a = np.mean(scores) * 100
    avg_n = 100 - avg_a

    st.markdown("---")
    st.subheader("Video Analysis Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Frames analysed",       len(scores))
    c2.metric("Avg autistic score",    f"{avg_a:.1f}%")
    c3.metric("Avg non-autistic score",f"{avg_n:.1f}%")

    if avg_a > 50:
        st.markdown(f'<div class="result-red">⚠ Likely Autistic across video &nbsp;({avg_a:.1f}% avg)</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="result-green">✓ Likely Non-Autistic across video &nbsp;({avg_n:.1f}% avg)</div>', unsafe_allow_html=True)

    st.markdown('<div class="info-bar">This is a screening estimate based on sampled frames. Seek professional evaluation for a diagnosis.</div>', unsafe_allow_html=True)


# ── Questionnaire ─────────────────────────────────────────────────────────────
def questionnaire_section():
    st.markdown('<div class="gradient-title">Autism Screening Questionnaire</div>', unsafe_allow_html=True)
    st.markdown("<p style='color:#aaa'>Answer the following questions to receive an ML-based autism probability estimate.</p>", unsafe_allow_html=True)

    with st.form("asd_form"):
        st.subheader("Behavioural Indicators")
        c1, c2 = st.columns(2)
        with c1:
            q1  = st.radio("Attentive to faint sounds others miss?",               ["No", "Yes"])
            q2  = st.radio("Focuses on big picture rather than details?",           ["No", "Yes"])
            q3  = st.radio("Struggles to handle multiple tasks at once?",           ["No", "Yes"])
            q4  = st.radio("Takes long to resume tasks after interruption?",        ["No", "Yes"])
            q5  = st.radio("Slow at reading between the lines?",                    ["No", "Yes"])
        with c2:
            q6  = st.radio("Struggles to gauge someone's interest in conversation?",["No", "Yes"])
            q7  = st.radio("Struggles to discern characters' intentions in stories?",["No","Yes"])
            q8  = st.radio("Does not show interest in gathering knowledge?",        ["No", "Yes"])
            q9  = st.radio("Not good at reading feelings from facial expressions?", ["No", "Yes"])
            q10 = st.radio("Finds it challenging to infer people's intentions?",    ["No", "Yes"])

        st.subheader("Personal Details")
        c3, c4 = st.columns(2)
        with c3:
            age       = st.selectbox("Child's Age", [str(i) for i in range(12, 37)])
            gender    = st.radio("Child's Gender", ["Male", "Female"])
            ethnicity = st.selectbox("Ethnicity", ["Hispanic","Latino","Native Indian","Others","Pacifica",
                                                   "White Europian","asian","Black","middle eastern","mixed","south asian"])
        with c4:
            jaundice  = st.radio("Born with jaundice?",      ["Yes", "No"])
            family    = st.radio("Family history of ASD?",   ["Yes", "No"])
            who       = st.selectbox("Test completed by",    ["Health","others","self","family"])

        submitted = st.form_submit_button("Submit & Get Result", use_container_width=True)

    if submitted:
        ages      = [str(i) for i in range(12, 37)]
        eths      = ["Hispanic","Latino","Native Indian","Others","Pacifica","White Europian",
                     "asian","Black","middle eastern","mixed","south asian"]
        vals = np.array([
            ["No","Yes"].index(q1),
            ["No","Yes"].index(q2),
            ["No","Yes"].index(q3),
            ["No","Yes"].index(q4),
            ["No","Yes"].index(q5),
            ["No","Yes"].index(q6),
            ["No","Yes"].index(q7),
            ["No","Yes"].index(q8),
            ["No","Yes"].index(q9),
            ["No","Yes"].index(q10),
            ages.index(age),
            ["Male","Female"].index(gender),
            eths.index(ethnicity),
            ["No","Yes"].index(jaundice),
            ["No","Yes"].index(family),
            ["Health","others","self","family"].index(who),
        ], dtype=np.int64)

        proba = loaded_model.predict_proba(vals.reshape(1, -1))
        pct   = proba[0][1] * 100

        st.markdown("---")
        st.subheader("Your Result")
        c1, c2 = st.columns(2)
        c1.metric("Autism probability",     f"{pct:.1f}%")
        c2.metric("Non-autism probability", f"{100-pct:.1f}%")

        if pct >= 80:
            st.markdown(f'<div class="result-red">⚠ High Risk of Autism &nbsp;({pct:.1f}%)</div>', unsafe_allow_html=True)
        elif pct >= 50:
            st.markdown(f'<div class="result-orange">⚡ Moderate Risk of Autism &nbsp;({pct:.1f}%)</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="result-green">✓ Low Risk of Autism &nbsp;({pct:.1f}%)</div>', unsafe_allow_html=True)

        st.markdown('<div class="info-bar">This is a preliminary screening estimate, not a clinical diagnosis. Please consult a healthcare professional.</div>', unsafe_allow_html=True)


# ── Chatbot ───────────────────────────────────────────────────────────────────
_CONTEXTS = [
    """ASD stands for Autism Spectrum Disorder. Autism refers to defects in communication, socialization, and limited interests or repetitive behaviour.
    The spectrum denotes that each person with the condition is different and unique. If they are talking by the age of 3 years and do not have difficulty
    in learning, the child may be labelled to have Asperger's, while others with delayed language milestones and impaired learning would end up on the
    severe end of spectrum.""",

    """Even though ASD can be diagnosed as early as age 2 years, most children are not diagnosed until after age 4 years. The median age of first
    diagnosis is: Autistic disorder 3 years 10 months; PDD-NOS 4 years 1 month; Asperger disorder 6 years 2 months. Studies show parents notice
    developmental problems before their child's first birthday. Early intervention within the first one to two years of life leads to significantly
    better outcomes.""",

    """Autism has an onset at an early age usually infancy. Important early cues include: infant not responding to cuddliness; failure to make eye
    contact with parents; failure to acknowledge a toy when shown. Toddlers may not engage in imaginative play, may have difficulties sharing, may
    become fixated on specific objects, may be unresponsive when their name is called, and may show repetitive actions.""",

    """Play therapy enhances development in children with ASD. The method uses play activities to improve social interaction and communication skills.
    Activities such as chase-and-tickle games, bubble blowing, or sensory experiences like swinging help connect with and engage the child, developing
    vital social and communication skills.""",

    """Speech therapy addresses speech and language challenges faced by children with autism. It focuses on enhancing both verbal and nonverbal
    communication skills. Programs like Hanen's More Than Words and Talkability provide guidance for parents, helping improve their child's speech
    and communication skills.""",

    """Applied Behavior Analysis (ABA) is regarded as one of the most effective therapeutic approaches for autism. It is based on structured,
    goal-oriented methodology for behaviour modification. Positive reinforcement and rewards encourage a child's success in learning new skills.
    ABA reduces undesirable behaviours and is widely recommended for autism therapy.""",

    """Floortime therapy focuses on expanding circles of communication between parents and their autistic children. The primary aim is to encourage
    back-and-forth interactions, enhancing social skills and emotional connections. Parents actively participate in their child's activities, following
    the child's lead in play. Sessions last approximately 20 minutes.""",

    """Relationship Development Intervention (RDI) helps autistic children develop social communication skills. Unlike some approaches, RDI emphasises
    flexibility in thinking and the ability to handle social situations, such as understanding different perspectives. Parents work with a consultant
    to implement RDI, following a structured programme with specific goals and activities.""",

    """Parent-Child Interaction Therapy (PCIT) is tailored for children with aggressive behaviours. Parents or guardians undergo training to establish
    clear limits and authority, disrupting the escalation of negative behaviours between parent and child. PCIT is built on the premise that a strong,
    secure attachment forms the foundation for effective discipline and consistency.""",
]


@st.cache_resource(show_spinner="Loading language model…")
def _load_bert():
    tok   = BertTokenizer.from_pretrained("bert-base-uncased")
    bert  = BertForQuestionAnswering.from_pretrained(
                "bert-large-uncased-whole-word-masking-finetuned-squad")
    return tok, bert


def chatbot():
    st.markdown('<div class="gradient-title">Autism Information Chatbot</div>', unsafe_allow_html=True)
    st.markdown("<p style='color:#aaa'>Ask any question about Autism Spectrum Disorder and receive evidence-based answers.</p>", unsafe_allow_html=True)

    if not _transformers_available:
        st.error("Chatbot unavailable: the `transformers` library could not be loaded.")
        return

    tokenizer, bert_model = _load_bert()

    question = st.text_input("Your question:", placeholder="e.g. What are the early signs of autism?")

    if st.button("Get Answer", use_container_width=True) and question:
        with st.spinner("Searching for the best answer…"):
            seen    = set()
            answers = []
            for ctx in _CONTEXTS:
                inputs = tokenizer(question, ctx, return_tensors="pt",
                                   truncation=True, max_length=512)
                with torch.no_grad():
                    outputs = bert_model(**inputs)
                start = torch.argmax(outputs.start_logits)
                end   = torch.argmax(outputs.end_logits)
                tokens = inputs["input_ids"][0][start : end + 1]
                ans    = tokenizer.decode(tokens).strip()
                if ans and ans not in seen and len(ans) > 3:
                    seen.add(ans)
                    answers.append(ans)

        if answers:
            st.markdown("---")
            st.subheader("Answer")
            for i, ans in enumerate(answers, 1):
                st.markdown(f"""<div class="info-bar"><b>Answer {i}:</b> {ans}</div>""",
                            unsafe_allow_html=True)
        else:
            st.info("No relevant answer found. Try rephrasing your question.")


# ── Router ────────────────────────────────────────────────────────────────────
if selected == "Home":
    home_section()
elif selected == "Image Analysis":
    image_analysis_section()
elif selected == "Video Analysis":
    video_analysis_section()
elif selected == "Questionnaire":
    questionnaire_section()
elif selected == "Autism Chatbot":
    chatbot()
