from google import genai
import time
import os
import queue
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
# client = genai.Client(api_key="")
# response = client.models.generate_content(
#     model="gemini-2.5-flash",
#     contents=f"I'll give you text detected on a gasbottle label please give me only the date it was filled in YYYY format apart from this we need the terra weight of the bottle should look like this [number]kg, (example answer: 1990,11kg) Text:{text}",
# )

# print(response.text)


def gemini_worker(input_q, output_q, ready_evt):
    print(f"[GEMINI WORKER] PID {os.getpid()} started")
    from config import Config

    # Only initialize API when NOT simulating
    if not Config.GEMINI_SIMULATE:
        # Load key from env or config
        client = genai.Client(api_key="AIzaSyAX7qMVGZlSxUPQzQc8BgnvhQ6nob1iPNY")
        model_name = "gemini-2.5-flash"
        print("[GEMINI] Real API initialized")
    else:
        print("[GEMINI] Simulation mode enabled (no API calls)")

    ready_evt.set()  # Signal main process

    while True:
        req = input_q.get()
        if req == "STOP":
            print("[GEMINI WORKER] STOP received")
            break

        req_id, text_blob = req
        print(f"[GEMINI WORKER] Processing request ID {req_id}")
        print(f"[GEMINI WORKER] Text blob: {text_blob}")

        try:
            if Config.GEMINI_SIMULATE:
                # ----------------------------------------------
                # SIMULATE LATENCY + RESPONSE
                # ----------------------------------------------
                time.sleep(5.2)
                result = "1995, 11kg (SIMULATED)"
                print(f"[GEMINI WORKER] Simulated response for req_id {req_id}")
            
            else:
                # ----------------------------------------------
                # REAL GEMINI API CALL
                # ----------------------------------------------
                
                response = client.models.generate_content(
                    model=model_name,
                    contents=(
                        "ROLE: You are an expert Industrial Data Extractor specialized in Gas Bottle OCR analysis.\n"
                        "TASK: Extract the 'Expire_year' and 'Tarra_Weight' from the provided raw OCR text.\n\n"
                        
                        "--- DOMAIN RULES (STRICT) ---\n"
                        "1. TARRA WEIGHT (Tare):\n"
                        "   - Standard gas bottles typically weigh between 5.0kg and 35.0kg (Tare).\n"
                        "   - LOGIC: If you see a number like '145' or '170', it is a missing decimal error. Convert it -> 14.5kg, 17.0kg.\n"
                        "   - LOGIC: If a number is > 40, it is likely incorrect or a missing decimal. Adjust it to fit the 5-35kg range if plausible, otherwise ignore it.\n"
                        "   - LOGIC: If a number is < 3, it is likely noise.\n"
                        "   - Format: Use a dot (.) for decimals (e.g., 12.5kg).\n\n"
                        
                        "2. EXPIRE YEAR:\n"
                        "   - Look for a future or recent year (e.g., 2023, 2024, 2025, 2026, 2030).\n"
                        "   - Ignore 4-digit numbers that look like serial numbers or weights (e.g., 1965 might be a standard reference, usually year is > 2020).\n\n"
                        
                        "--- OUTPUT FORMAT ---\n"
                        "Return ONLY valid JSON. If a value is not found, use null.\n"
                        "{\n"
                        '  "Expire_year": "YYYY" or null,\n'
                        '  "Tarra_Weight": "XX.Xkg" or null\n'
                        "}\n\n"
                        
                        f"INPUT TEXT: {text_blob}"
                    )
                )
                result = response.text.strip()
                print(f"[GEMINI - LIVEEEEEEEE - WORKER] Received response for req_id {req_id}: {result}")

            # Return correct format to main process
            output_q.put_nowait((req_id, result))
            time.sleep(0.5)  # avoid rate limits
        except queue.Full:
            print("[GEMINI WORKER] output queue full – result dropped")
        except Exception as e:
            print(f"[GEMINI WORKER ERROR] {e}")