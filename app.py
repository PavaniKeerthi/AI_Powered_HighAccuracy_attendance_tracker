# app.py
import streamlit as st
import pandas as pd
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
import io
import os  # <-- ADDED for accessing environment variables
from dotenv import load_dotenv  # <-- ADDED for loading .env file
import google.generativeai as genai
from attendance_processor import AttendanceProcessor
from face_detector import FaceDetector

# The generate_attendance_summary function remains unchanged and is perfect as is
def generate_attendance_summary(api_key: str, results_df: pd.DataFrame) -> str:
    # ... (no changes here)
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-1.5-pro')
        
        present_count = len(results_df[results_df['Score'] > 0])
        absent_count = len(results_df[results_df['Score'] == 0])
        video_on_count = len(results_df[results_df['Score'] == 100])
        absent_students = results_df[results_df['Status'] == 'Absent']['Name'].tolist()
        absent_list = ", ".join(absent_students) if absent_students else "None"
        
        prompt = f"""
        As an AI Meeting Assistant, your task is to provide a professional summary of an attendance report.

        Here is the structured attendance data:
        - Total Roster Size: {len(results_df)}
        - Number of Attendees Present: {present_count}
        - Number of Attendees Absent: {absent_count}
        - Attendees with Video On: {video_on_count}
        - Full list of absentees: {absent_list}

        Based on this data, please generate a brief, professional summary.
        1. Start with the overall attendance count (e.g., "15 out of 18 attendees were present.").
        2. If there are any absentees, list them clearly.
        3. Comment on the general video participation as an indicator of engagement.
        4. The tone should be formal and informative.
        """
        
        response = model.generate_content(prompt)
        return response.text
        
    except Exception as e:
        st.error(f"Could not generate AI summary. Please check your API key. Error: {e}", icon="🤖")
        return ""


def main():
    # --- CHANGED: Load API Key from .env file at the start ---
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")

    st.set_page_config(page_title="AI Attendance Pro", layout="wide")
    st.title("🎓 AI Attendance Pro")
    st.markdown("This tool uses AI to analyze your meeting screenshot against a roster for maximum accuracy.")

    # --- CHANGED: Layout is now a simple vertical flow ---
    
    # Initialize session state
    if 'attendance_results' not in st.session_state:
        st.session_state.attendance_results = None
    if 'processed_image' not in st.session_state:
        st.session_state.processed_image = None

    # --- Section 1: Uploads ---
    st.header("1. Upload Files")
    uploaded_image = st.file_uploader("Choose a screenshot of the meeting", type=['png', 'jpg', 'jpeg'])
    uploaded_csv = st.file_uploader("Choose a CSV roster with a 'Name' column", type=['csv'])

    # --- Section 2: Processing ---
    st.header("2. Run Analysis")
    
    # Check if the API key was loaded successfully
    if not api_key:
        st.error("GEMINI_API_KEY not found. Please create a .env file with your key.", icon="🚨")
    
    df_students = None
    if uploaded_csv:
        try:
            df_students = pd.read_csv(uploaded_csv)
            if 'Name' not in df_students.columns:
                st.error("CSV must contain a 'Name' column.", icon="❗")
                df_students = None
        except Exception as e:
            st.error(f"Error reading CSV: {e}", icon="❗")
    
    # The button is active only when all conditions are met
    if uploaded_image and df_students is not None and api_key:
        if st.button("✅ Run Full AI Attendance Check", type="primary", use_container_width=True):
            with st.spinner("AI is analyzing the screenshot... This can take a moment."):
                try:
                    image_pil = Image.open(uploaded_image).convert('RGB')
                    student_names = df_students['Name'].dropna().astype(str).tolist()

                    processor = AttendanceProcessor()
                    # The api_key is now passed from the loaded environment variable
                    attendance_results = processor.process_attendance(student_names, image_pil, api_key)
                    
                    # Visualize face boxes
                    image_cv = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
                    visualizer = FaceDetector()
                    visualizer.draw_face_boxes(image_cv)

                    st.session_state.attendance_results = attendance_results
                    st.session_state.processed_image = image_cv
                    st.success("Analysis Complete!", icon="🎉")
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"An error occurred during analysis: {e}", icon="🚨")
    
    # --- Section 3: Results Display ---
    if st.session_state.attendance_results:
        st.header("3. Attendance Report")
        results_df = pd.DataFrame(st.session_state.attendance_results)
        
        # Metrics are calculated from the final, accurate data
        total = len(results_df)
        present = len(results_df[results_df['Score'] > 0])
        video_on = len(results_df[results_df['Score'] == 100])
        absent = total - present

        # Display metrics in columns for a clean look
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Roster", total)
        m2.metric("Present", present)
        m3.metric("Video On", video_on)
        m4.metric("Absent", absent)
        
        st.dataframe(results_df, use_container_width=True)
        st.download_button("⬇️ Download Report (CSV)", results_df.to_csv(index=False).encode('utf-8'), "attendance_report.csv", "text/csv")

        with st.expander("Show Visuals and Generate AI Summary"):
            st.image(cv2.cvtColor(st.session_state.processed_image, cv2.COLOR_BGR2RGB), caption="Blue boxes indicate detected faces (status determined by AI).")
            st.subheader("🤖 AI-Powered Narrative Summary")
            # The summary button can be used without re-entering the key
            if st.button("Generate Summary", use_container_width=True):
                summary = generate_attendance_summary(api_key, results_df)
                if summary: st.markdown(summary)

if __name__ == "__main__":
    main()