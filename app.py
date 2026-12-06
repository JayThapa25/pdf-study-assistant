
import streamlit as st
import numpy as np
import faiss

from io import BytesIO
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai


# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="PDF Study Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 PDF Study Assistant")

st.write(
    "Upload your study PDF, ask questions, "
    "and generate AI-powered quizzes."
)

st.divider()


# =====================================
# 2. GEMINI API CONNECTION
# =====================================

try:
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
    client = genai.Client(api_key=GEMINI_API_KEY)

except Exception:
    st.error(
        "Gemini API key not found. "
        "Please configure .streamlit/secrets.toml"
    )
    st.stop()


# =====================================
# 3. LOAD EMBEDDING MODEL
# =====================================

@st.cache_resource
def load_embedding_model():

    model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    return model


with st.spinner("Loading AI embedding model..."):
    model = load_embedding_model()


# =====================================
# 4. TEXT CHUNKING FUNCTION
# =====================================

def split_text(text, chunk_size=500, overlap=100):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# =====================================
# 5. PDF UPLOAD
# =====================================

st.header("📄 Upload Study Material")

uploaded_file = st.file_uploader(
    "Choose your PDF file",
    type=["pdf"]
)


# =====================================
# 6. PROCESS PDF
# =====================================

if uploaded_file:

    st.info(f"Selected file: {uploaded_file.name}")

    if st.button("🚀 Process PDF", type="primary"):

        try:

            with st.spinner("Processing your PDF..."):

                reader = PdfReader(
                    BytesIO(uploaded_file.getvalue())
                )

                text = ""

                for page in reader.pages:

                    page_text = page.extract_text()

                    if page_text:
                        text += page_text + "\n"

                if not text.strip():

                    st.error(
                        "No readable text found in this PDF."
                    )

                    st.stop()

                # Divide text into chunks
                chunks = split_text(text)

                if not chunks:
                    st.error("No text chunks could be created.")
                    st.stop()

                # Generate embeddings
                embeddings = model.encode(
                    chunks,
                    convert_to_numpy=True
                ).astype("float32")

                # Create FAISS index
                dimension = embeddings.shape[1]

                index = faiss.IndexFlatL2(
                    dimension
                )

                index.add(embeddings)

                # Save processed data
                st.session_state.chunks = chunks
                st.session_state.index = index
                st.session_state.pdf_ready = True
                st.session_state.pdf_name = uploaded_file.name

                st.success("PDF processed successfully!")

                st.write("**Total pages:**", len(reader.pages))

                st.write("**Total text chunks:**", len(chunks))

        except Exception as e:

            st.error(f"Error processing PDF: {e}")


# =====================================
# 7. CHECK PDF STATUS
# =====================================

if st.session_state.get("pdf_ready", False):

    st.divider()

    st.success(
        f"PDF Ready: {st.session_state.pdf_name}"
    )


    # =====================================
    # 8. QUESTION ANSWERING
    # =====================================

    st.header("💬 Ask Questions")

    question = st.text_input(
        "Enter your question about the PDF:",
        placeholder="Example: What is Generative AI?"
    )

    if st.button("Get AI Answer"):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            try:

                with st.spinner("Generating your answer..."):

                    # Convert question into embeddings
                    question_embedding = model.encode(
                        [question],
                        convert_to_numpy=True
                    ).astype("float32")

                    # Retrieve relevant chunks
                    distances, indices = (
                        st.session_state.index.search(
                            question_embedding,
                            min(3, len(st.session_state.chunks))
                        )
                    )

                    # Prepare context
                    context = "\n\n".join(
                        st.session_state.chunks[i]
                        for i in indices[0]
                        if i != -1
                    )

                    # Create Gemini prompt
                    prompt = f"""
                    You are a helpful study assistant.

                    Answer the question using ONLY
                    the information in the PDF context.

                    If the answer is not available
                    in the context, say so clearly.

                    PDF CONTEXT:
                    {context}

                    QUESTION:
                    {question}

                    Give a clear and simple answer.
                    """

                    # Generate AI answer
                    response = client.models.generate_content(
                        model="gemini-3.8-flash",
                        contents=prompt
                    )

                    st.subheader("🤖 AI Generated Answer")

                    st.write(response.text)

            except Exception as e:

                st.error(f"Answer generation failed: {e}")


    # =====================================
    # 9. AI QUIZ GENERATOR
    # =====================================

    st.divider()

    st.header("📝 AI Quiz Generator")

    st.write(
        "Generate multiple-choice questions "
        "based on your uploaded PDF."
    )

    num_questions = st.selectbox(
        "Select number of questions:",
        [5, 10]
    )

    if st.button("Generate AI Quiz", type="primary"):

        try:

            with st.spinner("Creating your quiz..."):

                # Collect PDF content
                context = "\n\n".join(
                    st.session_state.chunks
                )[:12000]

                # Ask Gemini to return structured quiz data
                prompt = f"""
                You are an educational quiz generator.

                Generate exactly {num_questions} multiple-choice questions
                using ONLY the following PDF content.

                Return ONLY a valid JSON array. Do not use Markdown fences.
                Each array item must have this structure:
                {{
                    "question": "Question text",
                    "options": {{
                        "A": "Option A",
                        "B": "Option B",
                        "C": "Option C",
                        "D": "Option D"
                    }},
                    "correct_answer": "A",
                    "explanation": "Short explanation"
                }}

                The correct_answer must be exactly one of: A, B, C, D.
                Make the questions clear and educational.

                PDF CONTENT:
                {context}
                """

                response = client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=prompt
                )

                # Convert Gemini's JSON response into Python data
                import json
                import re

                quiz_text = response.text.strip()
                quiz_text = re.sub(r"^```(?:json)?\s*", "", quiz_text)
                quiz_text = re.sub(r"\s*```$", "", quiz_text)

                quiz_data = json.loads(quiz_text)

                if not isinstance(quiz_data, list) or not quiz_data:
                    raise ValueError("Gemini did not return a valid quiz list.")

                # Basic validation before displaying the quiz
                for item in quiz_data:
                    if not all(key in item for key in [
                        "question", "options", "correct_answer", "explanation"
                    ]):
                        raise ValueError("A quiz question is missing required information.")

                    if item["correct_answer"] not in ["A", "B", "C", "D"]:
                        raise ValueError("A quiz question has an invalid correct answer.")

                    if not all(option in item["options"] for option in ["A", "B", "C", "D"]):
                        raise ValueError("A quiz question does not have four options.")

                st.session_state.quiz_data = quiz_data
                st.session_state.quiz_submitted = False
                st.session_state.quiz_answers = {}

            st.success("Quiz generated successfully!")

        except Exception as e:

            st.error(f"Quiz generation failed: {e}")


    # Display interactive quiz
    if st.session_state.get("quiz_data"):

        st.subheader("🎯 Attempt Your Quiz")
        st.write("Choose one answer for each question, then submit to see your score.")

        quiz_data = st.session_state.quiz_data

        with st.form("interactive_quiz_form"):

            selected_answers = {}

            for question_number, item in enumerate(quiz_data, start=1):

                st.markdown(f"**Q{question_number}. {item['question']}**")

                option_labels = [
                    f"{letter}. {item['options'][letter]}"
                    for letter in ["A", "B", "C", "D"]
                ]

                selected_option = st.radio(
                    "Select your answer:",
                    option_labels,
                    key=f"quiz_question_{question_number}",
                    index=None
                )

                if selected_option:
                    selected_answers[question_number - 1] = selected_option[0]

                st.divider()

            submitted = st.form_submit_button("Submit Quiz", type="primary")

            if submitted:
                st.session_state.quiz_answers = selected_answers
                st.session_state.quiz_submitted = True

        # Show score and feedback only after submission
        if st.session_state.get("quiz_submitted", False):

            correct_count = 0

            for question_number, item in enumerate(quiz_data, start=1):
                user_answer = st.session_state.quiz_answers.get(question_number - 1)
                correct_answer = item["correct_answer"]

                if user_answer == correct_answer:
                    correct_count += 1

            total_questions = len(quiz_data)
            percentage = (correct_count / total_questions) * 100

            st.subheader("📊 Your Quiz Result")
            st.metric("Your Score", f"{correct_count} / {total_questions}")
            st.progress(int(percentage))
            st.write(f"**Percentage:** {percentage:.0f}%")

            for question_number, item in enumerate(quiz_data, start=1):

                user_answer = st.session_state.quiz_answers.get(question_number - 1)
                correct_answer = item["correct_answer"]

                st.markdown(f"**Q{question_number}. {item['question']}**")

                if user_answer == correct_answer:
                    st.success(f"Correct! Your answer: {user_answer}")
                else:
                    st.error(
                        f"Incorrect. Your answer: {user_answer or 'Not answered'}. "
                        f"Correct answer: {correct_answer}."
                    )

                st.caption(f"Explanation: {item['explanation']}")

            if st.button("Generate Another Quiz"):
                del st.session_state["quiz_data"]
                st.session_state.quiz_submitted = False
                st.session_state.quiz_answers = {}
                st.rerun()


# =====================================
# 10. FOOTER
# =====================================

st.divider()

st.caption(
    "PDF Study Assistant | Powered by Python, "
    "FAISS, Sentence Transformers and Gemini AI"
)
