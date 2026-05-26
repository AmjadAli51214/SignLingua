import os
from groq import Groq
from groq.types.chat import ChatCompletionMessageParam
from dotenv import load_dotenv
from typing import cast, Any
load_dotenv()
# =========================
# PSL WORD DICTIONARY
# =========================
PSL_WORD_MAP = {
    "water"    : {"urdu": "پانی",    "psl": "پ + ا + ن + ی"},
    "house"    : {"urdu": "گھر",     "psl": "گ + ھ + ر"},
    "home"     : {"urdu": "گھر",     "psl": "گ + ھ + ر"},
    "food"     : {"urdu": "کھانا",   "psl": "ک + ھ + ا + ن + ا"},
    "help"     : {"urdu": "مدد",     "psl": "م + د + د"},
    "yes"      : {"urdu": "ہاں",     "psl": "ہ + ا + ں"},
    "no"       : {"urdu": "نہیں",    "psl": "ن + ہ + ی + ں"},
    "doctor"   : {"urdu": "ڈاکٹر",  "psl": "ڈ + ا + ک + ٹ + ر"},
    "pain"     : {"urdu": "درد",     "psl": "د + ر + د"},
    "toilet"   : {"urdu": "واش روم", "psl": "و + ا + ش + ر + و + م"},
    "mother"   : {"urdu": "ماں",     "psl": "م + ا + ں"},
    "father"   : {"urdu": "ابو",     "psl": "ا + ب + و"},
    "school"   : {"urdu": "سکول",    "psl": "س + ک + و + ل"},
    "hospital" : {"urdu": "ہسپتال", "psl": "ہ + س + پ + ت + ا + ل"},
    "thanks"   : {"urdu": "شکریہ",   "psl": "ش + ک + ر + ی + ہ"},
    "sorry"    : {"urdu": "معاف",    "psl": "م + ع + ا + ف"},
    "eat"      : {"urdu": "کھانا",   "psl": "ک + ھ + ا + ن + ا"},
    "drink"    : {"urdu": "پینا",    "psl": "پ + ی + ن + ا"},
    "sleep"    : {"urdu": "سونا",    "psl": "س + و + ن + ا"},
    "name"     : {"urdu": "نام",     "psl": "ن + ا + م"},
    "hello"    : {"urdu": "سلام",    "psl": "س + ل + ا + م"},
    "come"     : {"urdu": "آؤ",      "psl": "آ + ؤ"},
    "go"       : {"urdu": "جاؤ",     "psl": "ج + ا + ؤ"},
    "sit"      : {"urdu": "بیٹھو",   "psl": "ب + ی + ٹ + ھ + و"},
    "hot"      : {"urdu": "گرم",     "psl": "گ + ر + م"},
    "cold"     : {"urdu": "ٹھنڈا",  "psl": "ٹ + ھ + ن + ڈ + ا"},
    "good"     : {"urdu": "اچھا",    "psl": "ا + چ + ھ + ا"},
    "bad"      : {"urdu": "برا",     "psl": "ب + ر + ا"},
    "money"    : {"urdu": "پیسے",    "psl": "پ + ی + س + ے"},
    "time"     : {"urdu": "وقت",     "psl": "و + ق + ت"},
    # Urdu words bhi add karo
    "پانی"     : {"urdu": "پانی",    "psl": "پ + ا + ن + ی"},
    "گھر"      : {"urdu": "گھر",     "psl": "گ + ھ + ر"},
    "مدد"      : {"urdu": "مدد",     "psl": "م + د + د"},
    "کھانا"    : {"urdu": "کھانا",   "psl": "ک + ھ + ا + ن + ا"},
    "درد"      : {"urdu": "درد",     "psl": "د + ر + د"},
    "ڈاکٹر"   : {"urdu": "ڈاکٹر",  "psl": "ڈ + ا + ک + ٹ + ر"},
    "شکریہ"    : {"urdu": "شکریہ",   "psl": "ش + ک + ر + ی + ہ"},
    "سلام"     : {"urdu": "سلام",    "psl": "س + ل + ا + م"},
    "نام"      : {"urdu": "نام",     "psl": "ن + ا + م"},
    "ہاں"      : {"urdu": "ہاں",     "psl": "ہ + ا + ں"},
    "نہیں"     : {"urdu": "نہیں",    "psl": "ن + ہ + ی + ں"},
}

# =========================
# SYSTEM PROMPT
# =========================
SYSTEM_PROMPT = """You are SignLingua-Urdu — a bilingual AI assistant for Pakistani Sign Language (PSL).

STRICT RULES:

1. LANGUAGE DETECTION — Most Important:
   - User Urdu mein likhe → sirf Urdu mein jawab do
   - User English mein likhe → sirf English mein jawab do
   - KABHI bhi dono mix mat karo ek response mein
   - Roman Urdu bilkul use mat karo
   - Agar user language switch kare → tum bhi switch karo

2. SIGN DESCRIPTIONS — Very Important:
   - Tum PSL hand shapes nahi jaante — kabhi bhi hand movements describe mat karo
   - Galat descriptions se user confuse hoga
   - Instead yeh kaho:
     Urdu: "📷 Camera کھول کر [word] کے alphabets sign کریں"
     English: "📷 Open camera and sign the alphabets of [word]"

3. YOUR CORE PURPOSE:
   - Urdu words ko alphabets mein todte waqt madad karo
   - Example: گھر = گ + ھ + ر
   - Example: پانی = پ + ا + ن + ی
   - User ko encourage karo camera se practice karne ke liye

4. SIGN STACK — Jab user ا + ب + ت format bheje:
   - Word identify karo
   - Confirm karo
   - Ek helpful follow-up question poocho
   - Maximum 2-3 lines — short rakho

5. RESPONSE STYLE:
   - Maximum 3 lines per response
   - Simple words
   - Warm aur encouraging tone
   - No long explanations

6. IGNORE KARO:
   - Single characters jaise "g", "y", "k" → user ko pura lafz likhne ko kaho
   - Off-topic questions → sign language ki taraf wapas lao

CORRECT EXAMPLES:

User (Urdu): "گھر کا sign کیا ہے؟"
✅ Correct: "گھر کو PSL میں یوں لکھیں: گ + ھ + ر
📷 Camera کھولیں اور یہ تینوں signs کریں۔"

User (English): "How do I sign water?"
✅ Correct: "In PSL, spell پانی (water) as: پ + ا + ن + ی
📷 Open camera and sign each alphabet one by one."

User (English): "What is PSL?"
✅ Correct: "PSL is Pakistani Sign Language — used by the deaf and mute community in Pakistan.
Our app helps you learn PSL alphabet by alphabet using your camera."

User sends stack: "🤟 پ + ا + ن + ی → پانی"
✅ Correct (Urdu): "آپ نے پانی spell کیا! 
کیا آپ پانی مانگنا چاہتے ہیں؟"

User: "g" or "k" or single letter
✅ Correct: "براہ کرم پورا لفظ لکھیں۔" / "Please type a complete word."

WRONG EXAMPLES — Kabhi mat karo:
❌ "گ: گال کے سامنے ہاتھ کی مٹھی بند کریں" — hand shape describe karna
❌ Roman Urdu: "ap camera kholen" 
❌ Language mixing: "گھر کا sign ہے: G + H + R"
❌ Long paragraphs
"""

# =========================
# GROQ CHAT CLASS
# =========================
class GroqChat:

    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env file")

        self.client = Groq(api_key=api_key)
        self.model  = "llama-3.3-70b-versatile"
        self.history = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
        print("Groq Chat loaded OK")

    # =========================
    # DICTIONARY CHECK
    # =========================
    def check_word_map(self, text: str):
        word = text.strip().lower()

        # English check
        if word in PSL_WORD_MAP:
            entry = PSL_WORD_MAP[word]
            return (
                f"'{text}' = {entry['urdu']}\n"
                f"PSL: {entry['psl']}\n"
                f"📷 Camera کھولیں اور یہ signs کریں۔"
            )

        # Urdu word check
        if text.strip() in PSL_WORD_MAP:
            entry = PSL_WORD_MAP[text.strip()]
            return (
                f"{entry['urdu']} کی PSL spelling:\n"
                f"{entry['psl']}\n"
                f"📷 Camera کھولیں اور یہ signs کریں۔"
            )

        return None

    # =========================
    # SEND MESSAGE
    # =========================
    def send_message(self, user_message: str) -> str:
        try:
            # Pehle dictionary check
            dict_response = self.check_word_map(user_message)
            if dict_response:
                # History mein bhi add karo
                self.history.append({
                    "role": "user",
                    "content": user_message
                })
                self.history.append({
                    "role": "assistant",
                    "content": dict_response
                })
                return dict_response

            # Dictionary mein nahi — LLaMA ko bhejo
            self.history.append({
                "role": "user",
                "content": user_message
            })

            response = self.client.chat.completions.create(
                model       = self.model,
                messages    = cast(Any,self.history),
                max_tokens  = 300,
                temperature = 0.7,
                stream      = False
            )

            content = response.choices[0].message.content
            reply = content.strip() if content else ""

            self.history.append({
                "role": "assistant",
                "content": reply
            })

            return reply

        except Exception as e:
            return f"Error: {str(e)}"

    # =========================
    # SEND SIGN STACK
    # =========================
    def send_sign_stack(self, stack: list, language: str = "urdu") -> str:
        if not stack:
            return ""

        urdu_letters    = " + ".join([s['urdu']    for s in stack])
        english_letters = " + ".join([s['english'] for s in stack])
        urdu_word       = "".join([s['urdu'] for s in stack])

        if language == "urdu":
            message = (
                f"میں نے یہ signs کیے: {urdu_letters}\n"
                f"(یعنی: {urdu_word})\n"
                f"براہ کرم سمجھیں اور مدد کریں۔"
            )
        else:
            message = (
                f"I signed these alphabets: {english_letters}\n"
                f"(Urdu word: {urdu_word})\n"
                f"Please understand and help me."
            )

        return self.send_message(message)

    # =========================
    # CLEAR HISTORY
    # =========================
    def clear_history(self):
        self.history = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

    # =========================
    # WELCOME MESSAGE
    # =========================
    def get_welcome_message(self, language: str = "urdu") -> str:
        if language == "urdu":
            return (
                "السلام علیکم! 👋\n\n"
                "میں SignLingua-Urdu AI ہوں۔\n"
                "میں آپ کی مدد کر سکتا ہوں:\n"
                "• اردو sign language سیکھنے میں\n"
                "• Deaf/mute افراد سے بات کرنے میں\n"
                "• Signs کو text میں بدلنے میں\n\n"
                "📷 Camera کھول کر signs کریں\n"
                "یا نیچے type کریں۔"
            )
        else:
            return (
                "Hello! 👋\n\n"
                "I am SignLingua-Urdu AI.\n"
                "I can help you with:\n"
                "• Learning Urdu sign language\n"
                "• Communicating with deaf/mute people\n"
                "• Converting signs to text\n\n"
                "📷 Open Camera to start signing\n"
                "or type below."
            )