# Text to Math Problem Solver Using Google Gemma

A Streamlit app that solves math problems and answers data/search questions using LangChain, Groq, and Wikipedia tools. The app displays the model's reasoning process to the user for transparency.

## Features
- Enter any math or logic question and get a step-by-step solution
- See the model's thinking process (reasoning steps)
- Wikipedia search tool for data lookup
- Calculator tool for math expressions
- Modern, user-friendly Streamlit interface

## Setup
1. **Clone the repository**
2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
3. **Set your GROQ API key**:
   - Create a `.env` file in the project folder
   - Add:
     ```
     GROQ_API_KEY=your_groq_api_key_here
     ```
4. **Run the app**:
   ```powershell
   streamlit run app.py
   ```

## Usage
- Enter your math or logic question in the input box
- Click "Find My Answer"
- View the model's step-by-step reasoning and final answer

## Requirements
- Python 3.8+
- See `requirements.txt` for all dependencies

---
Made with LangChain, Groq, and Streamlit.
