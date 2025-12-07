import os
import time
import queue
import json


def gemini_worker(input_q, output_q, ready_evt):
    """
    Background worker for Gemini.

    Expects messages on input_q as:
        (req_id: str, text_blob: str)

    Puts results on output_q as:
        (req_id: str, result_text: str)

    Behavior is controlled by:
        - GEMINI_SIMULATE env var ("1" = simulate, else real call)
        - GEMINI_API_KEY env var when real mode
    """
    print(f"[GEMINI WORKER] PID {os.getpid()} started")

    # --- config from env so we don't import sync_video here ---
    simulate_flag = os.getenv("GEMINI_SIMULATE", "").strip()
    GEMINI_SIMULATE = simulate_flag == "1"

    if GEMINI_SIMULATE:
        print("[GEMINI] Simulation mode enabled (no real API calls)")
        client = None
        model_name = None
    else:
        # Lazy import so main process can run without google-genai installed
        try:
            from google import genai
        except ImportError as e:
            print("[GEMINI] google-genai not installed. Set GEMINI_SIMULATE=1 if you want to simulate.")
            # Signal ready so main process does not hang
            ready_evt.set()
            # Fail the worker gracefully
            while True:
                req = input_q.get()
                if req == "STOP":
                    print("[GEMINI WORKER] STOP received (no google-genai available)")
                    break
            return

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            print("[GEMINI] WARNING: GEMINI_API_KEY not set, worker will fail on requests.")
        client = genai.Client(api_key=api_key)
        model_name = "gemini-2.5-flash"
        print("[GEMINI] Real API initialized")

    # Let main process know we are ready
    ready_evt.set()

    while True:
        req = input_q.get()
        if req == "STOP":
            print("[GEMINI WORKER] STOP received")
            break

        req_id, text_blob = req
        print(f"[GEMINI WORKER] Processing request ID {req_id}")

        try:
            if GEMINI_SIMULATE:
                # --- Simulated latency + response ---
                time.sleep(5.2)
                result = json.dumps({
                    "Prod_Year": "1995",
                    "Tarra_Weight": "11kg",
                    "simulated": True
                })
                print(f"[GEMINI WORKER] Simulated response for req_id {req_id}")
            else:
                # --- Real Gemini call ---
                response = client.models.generate_content(
                    model=model_name,
                    contents=(
                        f"I'll give you text detected on a gasbottle label. "
                        f"Please give me only the date it was filled in YYYY format. "
                        f"The year should be in the past or present (current year is {time.strftime('%Y')}). "
                        f"Apart from this we need the tarra weight of the bottle in the format NNk g, "
                        f"e.g. 1990,11kg.\n"
                        f"Return STRICT JSON: {{\"Prod_Year\":\"YYYY\",\"Tarra_Weight\":\"NNkg\"}}\n"
                        f"Text: {text_blob}"
                    )
                )
                result = response.text.strip()
                print(f"[GEMINI WORKER] Received response for req_id {req_id}: {result}")

            # Return to main process
            try:
                output_q.put_nowait((req_id, result))
            except queue.Full:
                print("[GEMINI WORKER] output queue full – result dropped")

            # small delay to avoid hammering the API
            time.sleep(0.5)

        except Exception as e:
            print(f"[GEMINI WORKER ERROR] {e}")
