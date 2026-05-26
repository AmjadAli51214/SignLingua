import tkinter as tk
from tkinter import scrolledtext
import threading
from groq_chat import GroqChat

COLORS = {
    "bg_dark"      : "#1a1a2e",
    "bg_medium"    : "#16213e",
    "bg_light"     : "#0f3460",
    "accent"       : "#e94560",
    "accent_green" : "#00b4d8",
    "text_white"   : "#ffffff",
    "text_gray"    : "#a8a8b3",
    "text_yellow"  : "#ffd60a",
    "bot_bubble"   : "#1e3a5f",
    "user_bubble"  : "#2d6a4f",
    "success"      : "#52b788",
    "warning"      : "#f77f00",
}

FONTS = {
    "title"   : ("Arial", 18, "bold"),
    "heading" : ("Arial", 14, "bold"),
    "normal"  : ("Arial", 12),
    "small"   : ("Arial", 10),
}

class SignLinguaApp:
    def __init__(self, root):
        self.root      = root
        self.language  = "urdu"
        self.groq_chat = None
        self.chat_history_msgs = []

        self.root.title("🤟 SignLingua-Urdu")
        self.root.geometry("1000x700")
        self.root.minsize(800, 600)
        self.root.configure(bg=COLORS["bg_dark"])
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        print("Building UI...")
        self._build_topbar()
        self._build_chatbot()
        print("UI built!")

        print("Loading Groq...")
        self._load_groq()

    def _build_topbar(self):
        topbar = tk.Frame(
            self.root,
            bg=COLORS["bg_medium"],
            height=55
        )
        topbar.pack(fill=tk.X)
        topbar.pack_propagate(False)

        tk.Label(
            topbar,
            text="🤟 SignLingua-Urdu",
            font=FONTS["title"],
            bg=COLORS["bg_medium"],
            fg=COLORS["accent"]
        ).pack(side=tk.LEFT, padx=15, pady=10)

        right = tk.Frame(topbar, bg=COLORS["bg_medium"])
        right.pack(side=tk.RIGHT, padx=10)

        self.lang_var = tk.StringVar(value="اردو")
        tk.Button(
            right,
            textvariable=self.lang_var,
            font=FONTS["normal"],
            bg=COLORS["bg_light"],
            fg=COLORS["text_white"],
            relief=tk.FLAT,
            padx=12, pady=4,
            cursor="hand2",
            command=self._toggle_language
        ).pack(side=tk.LEFT, padx=5)

        self.status_label = tk.Label(
            right,
            text="● Loading AI...",
            font=FONTS["small"],
            bg=COLORS["bg_medium"],
            fg=COLORS["warning"]
        )
        self.status_label.pack(side=tk.LEFT, padx=10)

    def _build_chatbot(self):
        # Chat display
        self.chat_display = scrolledtext.ScrolledText(
            self.root,
            font=FONTS["normal"],
            bg=COLORS["bg_medium"],
            fg=COLORS["text_white"],
            relief=tk.FLAT,
            padx=15, pady=10,
            wrap=tk.WORD,
            state=tk.DISABLED
        )
        self.chat_display.pack(
            fill=tk.BOTH, expand=True,
            padx=10, pady=(5, 0)
        )

        self.chat_display.tag_config(
            "bot",
            foreground=COLORS["accent_green"],
            font=FONTS["normal"],
            spacing1=5, spacing3=5,
            lmargin1=10, lmargin2=10
        )
        self.chat_display.tag_config(
            "user",
            foreground=COLORS["text_yellow"],
            font=FONTS["normal"],
            spacing1=5, spacing3=5,
            lmargin1=100
        )
        self.chat_display.tag_config(
            "system",
            foreground=COLORS["text_gray"],
            font=FONTS["small"],
            spacing1=3, spacing3=3,
        )

        # Bottom bar
        bottom = tk.Frame(
            self.root,
            bg=COLORS["bg_medium"],
            pady=8
        )
        bottom.pack(fill=tk.X, padx=10, pady=5)

        # Camera button
        tk.Button(
            bottom,
            text="📷 Camera",
            font=FONTS["normal"],
            bg=COLORS["accent"],
            fg=COLORS["text_white"],
            relief=tk.FLAT,
            padx=14, pady=8,
            cursor="hand2",
            command=self._open_camera
        ).pack(side=tk.LEFT, padx=(0, 5))

        # Text input
        self.text_input = tk.Entry(
            bottom,
            font=FONTS["normal"],
            bg=COLORS["bg_light"],
            fg=COLORS["text_white"],
            relief=tk.FLAT,
            insertbackground=COLORS["text_white"]
        )
        self.text_input.pack(
            side=tk.LEFT, fill=tk.X,
            expand=True, padx=5, ipady=8
        )
        self.text_input.bind("<Return>", self._send_text)

        tk.Button(
            bottom,
            text="Send ➤",
            font=FONTS["normal"],
            bg=COLORS["accent_green"],
            fg=COLORS["text_white"],
            relief=tk.FLAT,
            padx=14, pady=8,
            cursor="hand2",
            command=self._send_text
        ).pack(side=tk.LEFT, padx=(5, 0))

    def _add_bubble(self, text, tag):
        self.chat_display.configure(state=tk.NORMAL)
        self.chat_display.insert(tk.END, f"\n{text}\n", tag)
        self.chat_display.configure(state=tk.DISABLED)
        self.chat_display.see(tk.END)

    def _send_text(self, event=None):
        text = self.text_input.get().strip()
        if not text:
            return
        self.text_input.delete(0, tk.END)
        self._add_bubble(f"👤 {text}", "user")

        if self.groq_chat:
            self._add_bubble("⟳ Thinking...", "system")
            threading.Thread(
                target=self._get_groq_response,
                args=(text,),
                daemon=True
            ).start()

    def _get_groq_response(self, text):
        try:
            reply = self.groq_chat.send_message(text)
            self.root.after(0, self._show_response, reply)
        except Exception as e:
            self.root.after(
                0, self._show_response, f"Error: {str(e)}"
            )

    def _show_response(self, reply):
        # Remove thinking
        self.chat_display.configure(state=tk.NORMAL)
        content = self.chat_display.get("1.0", tk.END)
        lines = [
            l for l in content.split("\n")
            if "⟳ Thinking..." not in l
        ]
        self.chat_display.delete("1.0", tk.END)
        self.chat_display.insert("1.0", "\n".join(lines))
        self.chat_display.configure(state=tk.DISABLED)
        self._add_bubble(f"🤖 {reply}", "bot")

    def _load_groq(self):
        def load():
            try:
                self.groq_chat = GroqChat()
                self.root.after(0, self._groq_ready)
                print("Groq loaded!")
            except Exception as e:
                print(f"Groq error: {e}")
                self.root.after(
                    0,
                    self._add_bubble,
                    f"⚠️ AI Error: {str(e)}",
                    "system"
                )
        threading.Thread(target=load, daemon=True).start()

    def _groq_ready(self):
        self.status_label.config(
            text="● AI Ready",
            fg=COLORS["success"]
        )
        welcome = self.groq_chat.get_welcome_message(self.language)
        self._add_bubble(f"🤖 {welcome}", "bot")

    def _toggle_language(self):
        if self.language == "urdu":
            self.language = "english"
            self.lang_var.set("EN")
        else:
            self.language = "urdu"
            self.lang_var.set("اردو")

    def _open_camera(self):
        # Camera window — alag se khulega
        self._add_bubble(
            "🤖 📷 Camera window kholne ki koshish kar raha hoon...",
            "bot"
        )
        threading.Thread(
            target=self._launch_camera,
            daemon=True
        ).start()

    def _launch_camera(self):
        try:
            import cv2
            import numpy as np
            import mediapipe as mp
            from predictor import SignPredictor
            from PIL import Image, ImageTk
            import arabic_reshaper
            from bidi.algorithm import get_display
            from PIL import ImageFont

            predictor = SignPredictor()
            cap = cv2.VideoCapture(0)

            # Camera window
            cam_win = tk.Toplevel(self.root)
            cam_win.title("📷 Camera — SignLingua")
            cam_win.geometry("800x600")
            cam_win.configure(bg=COLORS["bg_dark"])

            # Controls
            ctrl = tk.Frame(cam_win, bg=COLORS["bg_dark"])
            ctrl.pack(fill=tk.X, pady=5)

            stack = []
            stack_var = tk.StringVar(value="Stack: —")

            tk.Label(
                ctrl,
                textvariable=stack_var,
                font=FONTS["heading"],
                bg=COLORS["bg_dark"],
                fg=COLORS["text_yellow"]
            ).pack(side=tk.LEFT, padx=10)

            def add_sign():
                if predictor.buffer:
                    from collections import Counter
                    name = Counter(predictor.buffer).most_common(1)[0][0]
                    from predictor import CLASS_NAMES
                    label = next(
                        c for c in CLASS_NAMES
                        if c['english'] == name
                    )
                    stack.append(label)
                    urdu = " + ".join([s['urdu'] for s in stack])
                    stack_var.set(f"Stack: {urdu}")

            def clear_sign():
                stack.clear()
                stack_var.set("Stack: —")

            def send_to_chat():
                if not stack:
                    return
                urdu_word = "".join([s['urdu'] for s in stack])
                urdu_letters = " + ".join([s['urdu'] for s in stack])
                msg = f"🤟 {urdu_letters} → {urdu_word}"
                self.root.after(
                    0, self._add_bubble, msg, "user"
                )
                if self.groq_chat:
                    reply = self.groq_chat.send_sign_stack(
                        stack, self.language
                    )
                    self.root.after(
                        0, self._add_bubble, f"🤖 {reply}", "bot"
                    )
                stack.clear()
                stack_var.set("Stack: —")

            tk.Button(
                ctrl, text="➕ Add Sign",
                font=FONTS["small"],
                bg=COLORS["accent_green"],
                fg=COLORS["text_white"],
                relief=tk.FLAT, padx=8, pady=3,
                cursor="hand2",
                command=add_sign
            ).pack(side=tk.LEFT, padx=3)

            tk.Button(
                ctrl, text="✓ Send",
                font=FONTS["small"],
                bg=COLORS["success"],
                fg=COLORS["text_white"],
                relief=tk.FLAT, padx=8, pady=3,
                cursor="hand2",
                command=send_to_chat
            ).pack(side=tk.LEFT, padx=3)

            tk.Button(
                ctrl, text="🗑 Clear",
                font=FONTS["small"],
                bg=COLORS["warning"],
                fg=COLORS["text_white"],
                relief=tk.FLAT, padx=8, pady=3,
                cursor="hand2",
                command=clear_sign
            ).pack(side=tk.LEFT, padx=3)

            # Camera feed label
            cam_label = tk.Label(cam_win, bg=COLORS["bg_dark"])
            cam_label.pack(fill=tk.BOTH, expand=True)

            running = [True]

            def update_frame():
                if not running[0]:
                    return
                ret, frame = cap.read()
                if ret:
                    frame = cv2.flip(frame, 1)
                    result = predictor.predict(frame)

                    if result:
                        for (x, y) in result['landmarks']:
                            cv2.circle(
                                frame, (x, y), 5, (0, 255, 0), -1
                            )
                        for (x1,y1,x2,y2) in result['boxes']:
                            cv2.rectangle(
                                frame,
                                (x1,y1),(x2,y2),
                                (0,255,0), 2
                            )
                        cv2.putText(
                            frame,
                            f"{result['english']} ({result['confidence']:.2f})",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0,255,0), 2
                        )

                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(frame_rgb)
                    img = img.resize((780, 520), Image.LANCZOS)
                    photo = ImageTk.PhotoImage(img)
                    cam_label.configure(image=photo)
                    cam_label.image = photo

                cam_win.after(33, update_frame)

            def on_cam_close():
                running[0] = False
                cap.release()
                cam_win.destroy()

            cam_win.protocol("WM_DELETE_WINDOW", on_cam_close)
            cam_win.after(100, update_frame)

        except Exception as e:
            print(f"Camera error: {e}")
            self.root.after(
                0, self._add_bubble,
                f"⚠️ Camera Error: {str(e)}", "system"
            )

    def _on_close(self):
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = SignLinguaApp(root)
    root.mainloop()