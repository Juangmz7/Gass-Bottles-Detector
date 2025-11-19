from google import genai
import time
import os
# text = """--------------------------------------------------------------------
# Logged GasBottle Cam0_ID1:
# 15 , 9kg PRim, 15, P1SY rim, 9kg 195 PISY, P1SY 1965, @ PRiMAC, 75 LN P1SY 1965,, P4SY PRIMACA, (N 1965 PRIMAGAY, (N1955, {N1965 BRMAGAZ, 9 AMAGAZ, AGAZ, GAZ, GAZ, AZ, GAZ
# --------------------------------------------------------------------
# --------------------------------------------------------------------
# Logged GasBottle Cam1_ID1:
# PRIMAGAZ, 215 PRIMAGAZ, 215 PRIMAGAZ, PRIMAGAZ, 015 PRIMAGA, 015 RAGAZ PRI', 05 AGAZ, 05 GA, 05 RDMAGM
# --------------------------------------------------------------------
# --------------------------------------------------------------------
# Logged GasBottle Cam2_ID1:
# 9 UN1965 1 PROPAAN POPANE C15", UN1965 PANE PROS, 10 Un1965 8 3 PROPAAN PANE €15", 'UN1965 3 PANE, Un1965 { PROPAAN (615", 3 9 'UN1965 2 Propaat PANE 615", UN1965 8 PANE 615" 
# """
# client = genai.Client(api_key="AIzaSyAX7qMVGZlSxUPQzQc8BgnvhQ6nob1iPNY")
# response = client.models.generate_content(
#     model="gemini-2.5-flash",
#     contents=f"I'll give you text detected on a gasbottle label please give me only the date it was filled in YYYY format apart from this we need the terra weight of the bottle should look like this [number]kg, (example answer: 1990,11kg) Text:{text}",
# )

# print(response.text)


def gemini_worker(input_q, output_q, ready_evt):
    """
    Dedicated process for Gemini API calls.
    
    INPUT:  (request_id, numpy_image)
    OUTPUT: (request_id, result_text)
    """
    # --- 1. SETUP API (Run once on startup) ---
    # import google.generativeai as genai
    # genai.configure(api_key="YOUR_GOOGLE_API_KEY")
    # model = genai.GenerativeModel('gemini-pro-vision')

    print(f"[GEMINI WORKER] Process {os.getpid()} started. API initialized.")
    ready_evt.set() # Signal main process that we are ready

    while True:
        try:
            # Get item from queue (blocks until item is available)
            item = input_q.get()
            
            # Graceful shutdown check
            if item == "STOP":
                print("[GEMINI WORKER] Stopping...")
                break

            
            
            # <SIMULATION>
            time.sleep(1.5) # Simulate API network latency
            
            text = "HELLOOO GIMINI THIS IS A SIMULATED RESPONSE 1995, 11kg"
            # </SIMULATION>

            # --- 4. OUTPUT RESULT WITH ID ---
            # We MUST send the request_id back so the main loop knows 
            # which moving bottle this text belongs to.
            output_q.put((item, text))
            
        except Exception as e:
            print(f"[GEMINI ERROR] {e}")
            

