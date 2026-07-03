import streamlit as st
import cv2
from streamlit_option_menu import option_menu
import numpy as np
import tensorflow as tf
try:
    from cvzone.FaceDetectionModule import FaceDetector as _FaceDetector
    _CVZONE_OK = True
except Exception:
    _CVZONE_OK = False
from PIL import Image
import pickle
from transformers import BertTokenizer, BertForQuestionAnswering
import torch
import os
import tempfile
import av
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

# STUN servers so WebRTC works across different networks / through ngrok
_RTC_CONFIG = RTCConfiguration({"iceServers": [
    {"urls": ["stun:stun.l.google.com:19302"]},
    {"urls": ["stun:stun1.l.google.com:19302"]},
]})



# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Early Autism Detection",
    page_icon="🧩",
    layout="wide",
)



# --- INITIALIZE SESSION STATE ---
if 'quest_score' not in st.session_state:
    st.session_state.quest_score = 0.0
if 'img_score' not in st.session_state:
    st.session_state.img_score = 0.0
if 'img_prediction_label' not in st.session_state:
    st.session_state.img_prediction_label = "Not yet calculated"
if 'run_live_feed' not in st.session_state:
    st.session_state.run_live_feed = False



# --- LIGHT BLUE GRADIENT BACKGROUND CSS ---
light_blue_css = """
<style>
.stApp {
    background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%) !important;
    color: #0d47a1 !important;
}
button[data-baseweb="tab"] {
    color: #1976d2 !important;
    background-color: rgba(255, 255, 255, 0.8) !important;
    border-radius: 10px !important;
    margin: 5px !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #0d47a1 !important;
    background-color: #ffffff !important;
    border-bottom: 3px solid #1976d2 !important;
    box-shadow: 0 4px 8px rgba(0,0,0,0.1) !important;
}
body, h1, h2, h3, h4, h5, h6, p, .st-emotion-cache-16txtl3 {
    color: #0d47a1 !important;
}
.st-emotion-cache-16txtl3 {
    background-color: rgba(255, 255, 255, 0.9);
    border-radius: 10px;
    padding: 10px;
    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
}
.stButton>button {
    background-color: #1976d2 !important;
    color: white !important;
    border-radius: 10px !important;
    border: none !important;
    padding: 10px 20px !important;
    transition: all 0.3s ease !important;
}
.stButton>button:hover {
    background-color: #1565c0 !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 4px 8px rgba(0,0,0,0.2) !important;
}
</style>
"""
st.markdown(light_blue_css, unsafe_allow_html=True)



# --- MODEL AND ASSET LOADING ---
@st.cache_resource
def load_models():
    image_model_path = 'models/newmodel.h5'
    if not os.path.exists(image_model_path):
        st.error(f"Fatal Error: Image model not found at {image_model_path}. Please ensure the file exists.")
        st.stop()
    image_model = tf.keras.models.load_model(image_model_path)


    quest_model_path = 'models/nbmodel1.pkl'
    if not os.path.exists(quest_model_path):
        st.error(f"Fatal Error: Questionnaire model not found at {quest_model_path}. Please ensure the file exists.")
        st.stop()
    with open(quest_model_path, 'rb') as model_file:
        questionnaire_model = pickle.load(model_file)


    tokenizer = BertTokenizer.from_pretrained("bert-large-uncased-whole-word-masking-finetuned-squad")
    chatbot_model = BertForQuestionAnswering.from_pretrained("bert-large-uncased-whole-word-masking-finetuned-squad")


    try:
        detector = _FaceDetector() if _CVZONE_OK else None
    except Exception:
        detector = None

    return image_model, questionnaire_model, tokenizer, chatbot_model, detector



image_model, questionnaire_model, chatbot_tokenizer, chatbot_model, face_detector = load_models()

# Haar cascade — works regardless of mediapipe version
_haar = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def _detect_faces(frame):
    """Return list of (x, y, w, h) for every face found in frame."""
    if face_detector is not None:
        try:
            _, bboxs = face_detector.findFaces(frame, draw=False)
            return [b["bbox"] for b in (bboxs or [])]
        except Exception:
            pass
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = _haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    return [list(map(int, f)) for f in faces]


def _annotate_frame(frame, image_model_ref):
    """Detect faces, run prediction, draw bounding box + label on frame. Returns frame + predictions list."""
    preds = []
    for (x, y, w, h) in _detect_faces(frame):
        face_img = frame[y:y + h, x:x + w]
        processed = preprocess_face(face_img)
        if processed is None:
            continue
        prediction = image_model_ref.predict(processed, verbose=0)
        prob = float(prediction[0][0])   # autistic probability
        preds.append(prob)
        if prob > 0.5:
            label = f"Autistic  {prob:.1%}"
            color = (0, 0, 220)
        else:
            label = f"Non-Autistic  {(1 - prob):.1%}"
            color = (0, 200, 60)
        # bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        # filled label background for readability
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(frame, (x, y - th - 10), (x + tw + 6, y), color, -1)
        cv2.putText(frame, label, (x + 3, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return frame, preds


def get_severity_label(prob, is_autistic=True):
    if is_autistic:
        if prob < 0.4:
            return "Mild Autism"
        elif prob < 0.7:
            return "Moderate Autism"
        else:
            return "Severe Autism"
    else:
        return "Non-Autistic"



def predict_image_class(image_data):
    try:
        img = Image.open(image_data)
        img = img.resize((128, 128))
        img_array = np.array(img)
        if img_array.shape[2] == 4:
            img_array = img_array[:, :, :3]
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        prediction = image_model.predict(img_array)
        return prediction
    except Exception as e:
        st.error(f"Error processing the image: {e}")
        return None



def preprocess_face(face_img, target_size=(128, 128)):
    if face_img is not None and face_img.size > 0:
        face_img = cv2.resize(face_img, target_size)
        face_img = face_img / 255.0
        face_img = np.expand_dims(face_img, axis=0)
        return face_img
    return None



def home_section():
    st.title("Welcome to the Early Autism Detection App 🧩")
    st.write("""
    Autism Spectrum Disorder (ASD) is a complex neurodevelopmental condition that affects individuals in a variety of ways. 
    It is characterized by a wide range of symptoms and challenges related to social interactions, communication, and behavior.
    This tool provides preliminary screening using modern AI techniques but is **not a substitute for professional medical advice.**
    """)
    st.header("Is Autism Curable?")
    st.write("Most autism experts agree that there is no 'cure' for autism. Rather than a cure, the focus is on treatment, support, and skills development which may involve behavioral, psychological, and educational therapy.")
    col1, col2 = st.columns(2)
    with col1:
        if os.path.exists('images/plot.png'):
            st.image('images/plot.png', caption="Q-Chat Score Distribution", use_container_width=True)
    with col2:
        if os.path.exists('images/piechart.png'):
            st.image('images/piechart.png', caption="Distribution of Autism with Respect to Gender", use_container_width=True)



def image_and_video_analysis_section():
    st.title("🔬 Image & Video Analysis")
    st.write("Choose a method to analyze facial features for ASD likelihood: upload a static image, an entire video file, or use a live webcam feed.")
    tab1, tab2, tab3 = st.tabs(["📸 Image Upload", "🎞️ Video File Upload", "📺 Live Feed Analysis"])


    with tab1:
        st.subheader("Analyze a Single Image")
        uploaded_image = st.file_uploader("Upload an image file", type=["jpg", "png", "jpeg"], key="image_uploader")
        if uploaded_image is not None:
            with st.spinner("Analyzing the image..."):
                prediction = predict_image_class(uploaded_image)
            if prediction is not None:
                autistic_prob = prediction[0][0]
                st.write(f"Raw prediction output (prob): {autistic_prob}")
                st.session_state.img_score = autistic_prob * 100
                if autistic_prob > 0.5:
                    severity = get_severity_label(autistic_prob, is_autistic=True)
                    st.session_state.img_prediction_label = severity
                    st.warning(f"Prediction: {severity} ({autistic_prob:.2%})")
                else:
                    severity = get_severity_label(1 - autistic_prob, is_autistic=False)
                    st.session_state.img_prediction_label = severity
                    st.success(f"Prediction: {severity} ({(1 - autistic_prob):.2%})")
                st.info("This result has been saved. Please proceed to the Final Diagnosis page.", icon="✅")
                st.balloons()


    with tab2:
        st.subheader("Analyze a Pre-recorded Video")
        uploaded_video = st.file_uploader("Upload a video file", type=["mp4", "mov", "avi", "mkv"], key="video_uploader")
        temp_video_path = None
        if uploaded_video is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tfile:
                tfile.write(uploaded_video.read())
                temp_video_path = tfile.name


        if temp_video_path and st.button("Analyze Video", key="analyze_video_btn"):
            st.info("Video analysis started. This may take a moment...")
            frame_placeholder = st.empty()
            cap = cv2.VideoCapture(temp_video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            progress_bar = st.progress(0)
            predictions = []


            for i in range(total_frames):
                ret, frame = cap.read()
                if not ret:
                    break
                frame, frame_preds = _annotate_frame(frame, image_model)
                predictions.extend(frame_preds)
                frame_placeholder.image(frame, channels="BGR")
                progress_bar.progress((i + 1) / total_frames)
            cap.release()
            os.remove(temp_video_path)
            progress_bar.empty()
            if predictions:
                avg_prob = np.mean(predictions)
                st.session_state.img_score = avg_prob * 100
                st.subheader("Video Analysis Summary")
                if avg_prob > 0.5:
                    severity = get_severity_label(avg_prob, is_autistic=True)
                    st.session_state.img_prediction_label = severity
                    st.warning(f"Average Likelihood Across Video: {severity} ({avg_prob:.2%})")
                else:
                    severity = get_severity_label(1 - avg_prob, is_autistic=False)
                    st.session_state.img_prediction_label = severity
                    st.success(f"Average Likelihood Across Video: {severity} ({(1-avg_prob):.2%})")
                st.info(f"Analyzed {len(predictions)} detected faces. The average score has been saved.", icon="✅")
                st.balloons()
            else:
                st.warning("No faces were detected in the uploaded video.")


    with tab3:
        st.subheader("Analyze from Live Webcam")
        st.markdown("The video is processed **on this server** using your browser's camera — bounding boxes with Autistic / Non-Autistic labels appear in real time.")


        st.info("Your browser will ask for camera permission — click **Allow**. Works on any device opening this link.")

        class _ASDProcessor(VideoProcessorBase):
            def recv(self, frame):
                img = frame.to_ndarray(format="bgr24")
                img, _ = _annotate_frame(img, image_model)
                return av.VideoFrame.from_ndarray(img, format="bgr24")

        webrtc_streamer(
            key="asd_live",
            video_processor_factory=_ASDProcessor,
            rtc_configuration=_RTC_CONFIG,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )



def questionnaire_section():
    st.title("📋 Questionnaire-Based Analysis")
    st.write("Please complete the questionnaire based on the child's behavior. All questions should be answered.")
    with st.form("questionnaire_form"):
        questions = {
            'Q1': "Is the child often attentive to faint sounds that others might not notice?",
            'Q2': "Does the child typically focus more on the big picture rather than small details?",
            'Q3': "Does the child struggle to handle multiple tasks at once?",
            'Q4': "Does the child take a long time to resume tasks after an interruption?",
            'Q5': "Is the child slow at reading between the lines during conversations?",
            'Q6': "Does the child struggle to accurately gauge someone's interest when speaking with them?",
            'Q7': "Does the child struggle to discern characters' intentions when reading a story?",
            'Q8': "Does the child show a lack of interest in gathering knowledge about different topics or subjects?",
            'Q9': "Is the child not good at understanding people's feelings from their facial expressions?",
            'Q10': "Does the child find it challenging to infer people's intentions?",
        }
        responses = {}
        for key, question in questions.items():
            responses[key] = st.radio(question, ["No", "Yes"], key=key)


        responses['age'] = st.selectbox("What is the age of the child?", list(range(12, 37)), index=0)
        responses['gender'] = st.radio("What is the gender of the child?", ["Male", "Female"])
        responses['ethnicity'] = st.selectbox(
            "What is the ethnicity of the child?",
            ["White European", "Asian", "Black", "South Asian", "Middle Eastern", "Hispanic", "Latino",
             "Native Indian", "Pacifica", "Mixed", "Others"]
        )
        responses['jaundice'] = st.radio("Was the child born with jaundice?", ["No", "Yes"])
        responses['family_history'] = st.radio("Is there a family history of ASD?", ["No", "Yes"])
        responses['completed_by'] = st.selectbox("Who is completing this test?", ["Family Member", "Self", "Healthcare Professional", "Others"])


        submitted = st.form_submit_button("Submit Answers")


    if submitted:
        q1 = ["No", "Yes"].index(responses['Q1'])
        q2 = ["No", "Yes"].index(responses['Q2'])
        q3 = ["No", "Yes"].index(responses['Q3'])
        q4 = ["No", "Yes"].index(responses['Q4'])
        q5 = ["No", "Yes"].index(responses['Q5'])
        q6 = ["No", "Yes"].index(responses['Q6'])
        q7 = ["No", "Yes"].index(responses['Q7'])
        q8 = ["No", "Yes"].index(responses['Q8'])
        q9 = ["No", "Yes"].index(responses['Q9'])
        q10 = ["No", "Yes"].index(responses['Q10'])
        age = responses['age']
        gender = ["Male", "Female"].index(responses['gender'])
        ethnicity = ["White European", "Asian", "Black", "South Asian", "Middle Eastern", "Hispanic", "Latino",
                     "Native Indian", "Pacifica", "Mixed", "Others"].index(responses['ethnicity'])
        jaundice = ["No", "Yes"].index(responses['jaundice'])
        family = ["No", "Yes"].index(responses['family_history'])
        who = ["Family Member", "Self", "Healthcare Professional", "Others"].index(responses['completed_by'])


        values = np.array([q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, age, gender, ethnicity, jaundice, family, who])
        autism_probabilities = questionnaire_model.predict_proba(values.reshape(1, -1))
        autism_probability = autism_probabilities[0][1]


        st.session_state.quest_score = autism_probability * 100
        st.success("Questionnaire submitted successfully!")
        st.balloons()
        st.write(f"Based on your answers, the calculated risk score is: **{st.session_state.quest_score:.2f}%**")
        st.info("This result has been saved. Please proceed to the Final Diagnosis page.", icon="✅")



def final_diagnosis_section():
    st.title("📊 Final Diagnosis")
    st.write("This section combines the results from the image/video analysis and the questionnaire to provide a final, weighted score.")


    quest_score = st.session_state.get('quest_score', 0.0)
    img_score = st.session_state.get('img_score', 0.0)


    col1, col2 = st.columns(2)
    with col1:
        st.metric(label="Image/Video Analysis Score", value=f"{img_score:.2f}%")
        st.write(f"Prediction: **{st.session_state.get('img_prediction_label', 'Not Calculated')}**")


    with col2:
        st.metric(label="Questionnaire Score", value=f"{quest_score:.2f}%")
        if quest_score > 50:
            severity = "Autistic"
        else:
            severity = "Non-Autistic"
        st.write(f"Prediction: **{severity} based on responses**")


    st.markdown("---")


    if st.button("Calculate Final Score"):
        with st.spinner("Calculating final score..."):
            if quest_score == 0.0 or img_score == 0.0:
                st.warning("Please complete both the Image/Video Analysis and Questionnaire sections first.")
            else:
                final_score = (img_score * 0.4) + (quest_score * 0.6)
                st.subheader("Combined Result")


                if final_score > 50:
                    severity = "Autistic"
                    st.error(f"Final Weighted Score: {final_score:.2f}% - {severity}")
                    st.markdown(
                        "**Recommendation:** It is **strongly recommended** to consult a child development specialist or a pediatrician for a comprehensive evaluation."
                    )
                else:
                    severity = "Non-Autistic"
                    st.success(f"Final Weighted Score: {final_score:.2f}% - {severity}")
                    st.markdown(
                        "**Recommendation:** Continue to observe the child's development. If you have any concerns, discuss them with a pediatrician during regular check-ups."
                    )
                st.balloons()



def chatbot_section():
    st.title("🤖 Autism Information Chatbot")
    st.write("Ask questions about Autism Spectrum Disorder (ASD), its symptoms, and therapies. The chatbot will find answers from the provided context.")


    context = """
    [CONTEXT START]
    ASD stands for Autism Spectrum Disorder. It refers to defects in communication, socialization, and limited interests or repetitive behavior. The “spectrum” part denotes that each person with this condition is unique. If a child talks by age 3 and learns easily, they might have Asperger’s, while those with delayed language and impaired learning are on the severe end of the spectrum.


    ASD can be diagnosed as early as age 2, but most children are diagnosed after age 4. Parents often notice developmental problems before the child's first birthday. Early identification and intervention can help children overcome socio-behavioral handicaps. Key early signs in infancy include not responding to cuddliness, shying away from being held, and failure to make eye contact. Toddlers may not engage in imaginative play, have difficulty sharing, become fixated on specific objects, be unresponsive to their name, or perform repetitive actions like rocking back and forth.


    Play therapy uses play activities, like chase-and-tickle games or bubble blowing, to improve social and communication skills. It helps children move from solitary play to meaningful interactions.


    Speech therapy addresses speech and language challenges, enhancing both verbal and nonverbal communication skills. Programs like Hanen's More Than Words help parents improve their child's skills.


    Applied Behavior Analysis (ABA) is a highly effective, structured therapy. It breaks down desired skills into manageable steps and uses positive reinforcement. ABA is customizable and helps acquire skills while reducing undesirable behaviors.


    Floortime therapy is similar to play therapy but focuses on expanding "circles of communication" through back-and-forth interactions. Parents follow the child's lead in play during short, focused sessions.


    Relationship Development Intervention (RDI) is a parent-led therapy focusing on flexible thinking and understanding different perspectives in social situations. Parents work with a consultant to follow a structured program.


    Parent-Child Interaction Therapy (PCIT) is for children with aggressive behaviors. Parents are trained to set clear limits and establish authority, building a secure attachment that forms the foundation for effective discipline.
    [CONTEXT END]
    """


    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Hello! How can I help you understand more about ASD today?"}
        ]


    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


    if prompt := st.chat_input("Ask your question here..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Finding the best answer..."):
                inputs = chatbot_tokenizer(prompt, context, return_tensors="pt")
                outputs = chatbot_model(**inputs)
                start_index = torch.argmax(outputs.start_logits)
                end_index = torch.argmax(outputs.end_logits)
                if start_index > end_index:
                    answer = "I'm sorry, I couldn't find a direct answer in my knowledge base. Could you try rephrasing the question?"
                else:
                    answer_tokens = inputs["input_ids"][0][start_index: end_index + 1]
                    answer = chatbot_tokenizer.decode(answer_tokens).replace('[SEP]', '').strip()
                if not answer or "[CLS]" in answer:
                    answer = "I'm sorry, I couldn't find a specific answer for that. Please ask about ASD, symptoms, or therapies."
                st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})



# --- MAIN APP LAYOUT ---
dark_menu_styles = {
    "container": {"padding": "0!important", "background-color": "#0E1117"},
    "icon": {"color": "#00A1D6", "font-size": "20px"},
    "nav-link": {"font-size": "16px", "text-align": "center", "margin": "0px", "--hover-color": "#333"},
    "nav-link-selected": {"background-color": "#0366d6"},
}


selected = option_menu(
    menu_title=None,
    options=["Home", "Image & Video Analysis", "Questionnaire", "Final Diagnosis", "Autism Chatbot"],
    icons=["house-door-fill", "camera-reels-fill", "clipboard2-data-fill", "check-circle-fill", "robot"],
    menu_icon="cast",
    default_index=0,
    orientation="horizontal",
    styles=dark_menu_styles,
)


if selected == "Home":
    home_section()
elif selected == "Image & Video Analysis":
    image_and_video_analysis_section()
elif selected == "Questionnaire":
    questionnaire_section()
elif selected == "Final Diagnosis":
    final_diagnosis_section()
elif selected == "Autism Chatbot":
    chatbot_section()