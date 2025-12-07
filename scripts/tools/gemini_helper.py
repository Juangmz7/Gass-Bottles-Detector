#gemini_helper.py
from google import genai
text = """- Text: '75', Confidence: 0.1712
- Text: '(N 19655', Confidence: 0.6071
- Text: '(3', Confidence: 0.3754
- Text: '18', Confidence: 0.4682
- Text: 'DJ', Confidence: 0.0469
- Text: 'P4SY', Confidence: 0.7095
- Text: 'Bnag:', Confidence: 0.0039
"""
client = genai.Client(api_key="AIzaSyAX7qMVGZlSxUPQzQc8BgnvhQ6nob1iPNY")
response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=f"I'll give you text detected on a gasbottle label please give me only the date it was filled in YYYY format apart from this we need the terra weight of the bottle, Text:{text}",
)

print(response.text)


