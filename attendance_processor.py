# attendance_processor.py
import pandas as pd
import google.generativeai as genai
from typing import List, Dict
from PIL import Image
import json # Using the JSON library is crucial for reliable data parsing

class AttendanceProcessor:
    def __init__(self):
        """Initialize the AI-powered attendance processor."""
        # All logic is now handled by the AI, so no internal state is needed.
        pass

    def process_attendance(self, student_names: List[str], image_pil: Image.Image, api_key: str) -> List[Dict]:
        """
        Processes attendance by asking Gemini to act as a complete attendance-taker,
        identifying students from a roster and their video status directly from the image.

        Args:
            student_names: The complete list of student names from the CSV roster.
            image_pil: The image in PIL format.
            api_key: The user's Google AI API key.

        Returns:
            A list of attendance records with the highest possible accuracy.
        """
        # --- Step 1: Initialize all students as Absent ---
        # This ensures every student from the roster is in the final report.
        attendance_records = {name: {'Name': name, 'Status': 'Absent', 'Score': 0, 'Video_On': False} for name in student_names}

        # --- Step 2: Engineer the definitive prompt for Gemini ---
        roster_string = ", ".join(student_names)

        try:
            genai.configure(api_key=api_key)
            # Use the powerful Gemini 1.5 Flash model for its multimodal understanding.
            model = genai.GenerativeModel("gemini-1.5-flash")

            # This is the most critical part of the entire application.
            # It gives the AI a role, context, all necessary data, and strict output instructions.
            prompt = f"""
            You are an expert AI attendance-taking assistant. Your task is to generate a complete attendance report from a video conference screenshot.

            Here is the official class roster of expected attendees:
            {roster_string}

            **Your Instructions:**
            1.  **Analyze the Screenshot:** Carefully examine the provided image of the video conference.
            2.  **Identify Present Students:** Compare the names of the people visible in the screenshot against the official class roster. A student is "present" if their name is visible.
            3.  **Determine Video Status for Each Present Student:**
                -   A student's video is **ON** if their tile shows a live camera feed (e.g., a real-time image of a person in a room).
                -   A student's video is **OFF** if their tile shows a static profile picture, an initial (like a letter 'J'), or a generic icon.
            4.  **Format Your Output:** You MUST return your response as a single, valid JSON object. Do not include any text, explanations, or markdown formatting outside of this JSON object.
            5.  **JSON Structure:** The JSON object must contain a single key called `"attendance_data"`. The value must be a list of JSON objects, where each object represents one PRESENT student. Each object in the list must have exactly two keys:
                -   `"name"`: The student's name from the official roster (string).
                -   `"video_on"`: A boolean value (`true` if their video is on, `false` if it is off).

            **Example of a perfect response:**
            ```json
            {{
              "attendance_data": [
                {{
                  "name": "John Doe",
                  "video_on": true
                }},
                {{
                  "name": "Jane Smith",
                  "video_on": false
                }}
              ]
            }}
            ```
            """

            # --- Step 3: Call the AI and get the structured data ---
            response = model.generate_content([prompt, image_pil])
            
            # --- Step 4: Clean and parse the JSON response ---
            # Models sometimes wrap JSON in markdown. This removes it for reliable parsing.
            cleaned_response = response.text.strip().replace("```json", "").replace("```", "").strip()
            
            # The AI's structured output is now our ground truth.
            present_data = json.loads(cleaned_response)
            present_students_data = present_data.get("attendance_data", [])

        except Exception as e:
            # Provide a detailed error for easier debugging by the user.
            error_message = f"An error occurred with the Gemini API. Error: {e}. "
            if "API key" in str(e):
                error_message += "Please check that your API key is correct and active."
            else:
                raw_response = locals().get('response', None)
                if raw_response:
                    error_message += f"The AI's response was not valid JSON. Raw response: '{raw_response.text}'"
                else:
                    error_message += "There was no response from the AI."
            raise RuntimeError(error_message)

        # --- Step 5: Update the final report using the high-accuracy data from the AI ---
        for student_data in present_students_data:
            student_name = student_data.get("name")
            is_video_on = student_data.get("video_on", False)
            
            # Check if the name returned by the AI is on our original roster.
            if student_name in attendance_records:
                attendance_records[student_name].update({
                    'Status': 'Present - Video On' if is_video_on else 'Present - Video Off',
                    'Score': 100 if is_video_on else 50,
                    'Video_On': is_video_on
                })

        return list(attendance_records.values())