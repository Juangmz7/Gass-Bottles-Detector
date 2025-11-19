from google import genai
text = """--------------------------------------------------------------------
Logged GasBottle Cam0_ID1:
15 , 9kg PRim, 15, P1SY rim, 9kg 195 PISY, P1SY 1965, @ PRiMAC, 75 LN P1SY 1965,, P4SY PRIMACA, (N 1965 PRIMAGAY, (N1955, {N1965 BRMAGAZ, 9 AMAGAZ, AGAZ, GAZ, GAZ, AZ, GAZ
--------------------------------------------------------------------
--------------------------------------------------------------------
Logged GasBottle Cam1_ID1:
PRIMAGAZ, 215 PRIMAGAZ, 215 PRIMAGAZ, PRIMAGAZ, 015 PRIMAGA, 015 RAGAZ PRI', 05 AGAZ, 05 GA, 05 RDMAGM
--------------------------------------------------------------------
--------------------------------------------------------------------
Logged GasBottle Cam2_ID1:
9 UN1965 1 PROPAAN POPANE C15", UN1965 PANE PROS, 10 Un1965 8 3 PROPAAN PANE €15", 'UN1965 3 PANE, Un1965 { PROPAAN (615", 3 9 'UN1965 2 Propaat PANE 615", UN1965 8 PANE 615" 
"""
client = genai.Client(api_key="AIzaSyAX7qMVGZlSxUPQzQc8BgnvhQ6nob1iPNY")
response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=f"I'll give you text detected on a gasbottle label please give me only the date it was filled in YYYY format apart from this we need the terra weight of the bottle should look like this [number]kg, (example answer: 1990,11kg) Text:{text}",
)

print(response.text)


