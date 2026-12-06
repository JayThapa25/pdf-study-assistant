
# 📚 PDF Study Assistant

An AI-powered PDF Study Assistant that helps students understand study materials, ask questions, and generate interactive quizzes using Generative AI.

## 🚀 Features

- **PDF Upload:** Upload study material in PDF format.
- **Text Extraction:** Extract text from uploaded PDF documents.
- **Smart Search:** Uses Sentence Transformers and FAISS to retrieve relevant information.
- **AI Question Answering:** Ask questions about your PDF and receive answers powered by Google Gemini.
- **AI Quiz Generator:** Automatically generate multiple-choice questions from PDF content.
- **Interactive Quiz:** Attempt questions, submit answers, calculate scores, and view explanations.

## 🛠️ Technologies Used

- Python
- Streamlit
- Google Gemini API
- Sentence Transformers
- FAISS
- PyPDF
- NumPy

## ⚙️ Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/JayThapa25/pdf-study-assistant.git
   ```

2. Open the project folder:

   ```bash
   cd pdf-study-assistant
   ```

3. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

4. Create a folder named `.streamlit`.

5. Inside it, create `secrets.toml` and add your Gemini API key:

   ```toml
   GEMINI_API_KEY = "YOUR_API_KEY"
   ```

6. Run the application:

   ```bash
   streamlit run app.py
   ```

## 📖 How to Use

1. Open the application in your browser.
2. Upload a PDF document.
3. Click **Process PDF**.
4. Ask questions based on the uploaded document.
5. Generate an AI-powered quiz.
6. Select answers and submit the quiz to view your score.

## 🔐 Security

Keep your Gemini API key private. Never upload your `secrets.toml` file to GitHub.

## 👨‍💻 Developer

**Jay Singh Thapa**

B.Tech Computer Science and Engineering

## 🎓 Project

Generative AI Project – PDF-based Question Answering and Quiz Generator
