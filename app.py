"""Streamlit UI: sends the user's question to the FastAPI server."""
import os
import subprocess
import sys
import time
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="HR Policy Assistant", page_icon="📄")
@st.cache_resource
def start_fastapi():
    # Pass the Gemini key securely to the FastAPI process.
    child_env = os.environ.copy()
    child_env["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]

    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        env=child_env,
    )

    # Wait until FastAPI is ready to receive requests.
    for _ in range(40):
        if process.poll() is not None:
            raise RuntimeError("FastAPI stopped during startup.")

        try:
            response = requests.get(
                "http://127.0.0.1:8000/health",
                timeout=1,
            )
            if response.status_code == 200:
                return process
        except requests.RequestException:
            pass

        time.sleep(1)

    process.terminate()
    raise RuntimeError("FastAPI did not start in time.")


try:
    run_fastapi_here = st.secrets.get("START_FASTAPI", False)
except FileNotFoundError:
    run_fastapi_here = False

if run_fastapi_here:
    # Streamlit and FastAPI are on the same server.
    API_URL = "http://127.0.0.1:8000"

    try:
        process = start_fastapi()

        if process.poll() is not None:
            start_fastapi.clear()
            st.error("FastAPI stopped. Please refresh the page.")
            st.stop()

    except Exception:
        st.error("Could not start FastAPI. Check the app logs and secrets.")
        st.stop()
st.title("📄 HR Policy Assistant")
st.write("Ask a question about the HR Policy document.")
st.caption("Answers are generated using the document. Please check the source context.")

with st.form("question_form"):
    question = st.text_input("Your question", placeholder="Can I work from home?")
    submitted = st.form_submit_button("Ask")

if submitted:
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Looking for the answer..."):
            try:
                response = requests.post(f"{API_URL}/ask", json={"question": question}, timeout=180)
                if response.ok:
                    result = response.json()
                    st.subheader("Answer")
                    st.write(result["answer"])
                    with st.expander("Show retrieved context"):
                        st.write(result["context"])
                else:
                    st.error(f"API error ({response.status_code}): {response.json().get('detail', 'Unknown error')}")
            except requests.exceptions.ConnectionError:
                st.error("Could not connect to FastAPI. Check that the API is running and API_URL is correct.")
            except requests.exceptions.Timeout:
                st.error("The request timed out. The model may still be loading; try again.")
            except (ValueError, KeyError):
                st.error("The API returned an unexpected response. Check its logs.")
