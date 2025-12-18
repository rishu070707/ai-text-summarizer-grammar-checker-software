"""
AI Text Summarizer + Grammar Checker Desktop App (Tkinter)

- Summarization (local) using Hugging Face transformers (t5-small by default)
- Grammar checking using language_tool_python (runs Local LanguageTool -> requires Java)
- Simple Tkinter GUI with buttons for Summarize, Check Grammar, Load/Save, Copy outputs.
"""

import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
import os
import queue

# NLP imports (lazy load model/tokenizer to avoid slow start on GUI)
from transformers import T5ForConditionalGeneration, T5TokenizerFast
import language_tool_python

# ---------------------------
# Configuration / Globals
# ---------------------------
MODEL_NAME = "t5-small"  # small for speed; replace with "t5-base" for better quality
DEVICE = "cpu"           # change to "cuda" if CUDA is available and torch installed accordingly

# We'll lazy-load to avoid blocking GUI startup
nlp_model = None
nlp_tokenizer = None
lang_tool = None

# Thread-safe queue for status messages from worker threads
status_q = queue.Queue()

# ---------------------------
# Helper functions
# ---------------------------
def load_summarization_model():
    global nlp_model, nlp_tokenizer
    if nlp_model is None or nlp_tokenizer is None:
        status_q.put("Loading summarization model (this will take a bit)...")
        nlp_tokenizer = T5TokenizerFast.from_pretrained(MODEL_NAME)
        nlp_model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)
        # move model to device if GPU available - omitted here for simplicity
        status_q.put("Summarization model loaded.")

def summarize_text(text, max_length=100):
    """
    Summarize using T5: we provide text prefixed with "summarize: "
    max_length is the maximum length of the generated summary (tokens).
    """
    load_summarization_model()
    if not text.strip():
        return ""
    input_text = "summarize: " + text.strip().replace("\n", " ")
    inputs = nlp_tokenizer.encode(input_text, return_tensors="pt", truncation=True, max_length=512)
    # Generate summary
    summary_ids = nlp_model.generate(inputs,
                                     max_length=max_length,
                                     min_length=15,
                                     length_penalty=2.0,
                                     num_beams=4,
                                     early_stopping=True)
    summary = nlp_tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary

def load_language_tool():
    global lang_tool
    if lang_tool is None:
        status_q.put("Starting LanguageTool (requires Java) — first run may take a moment...")
        # language_tool_python will auto-download LanguageTool if needed and spawn it
        lang_tool = language_tool_python.LanguageTool('en-US')
        status_q.put("LanguageTool ready.")

def check_grammar(text):
    """Return a tuple (corrected_text, list_of_matches)."""
    load_language_tool()
    if not text.strip():
        return ("", [])
    matches = lang_tool.check(text)
    corrected = language_tool_python.utils.correct(text, matches)
    return (corrected, matches)

# ---------------------------
# GUI
# ---------------------------
class App:
    def __init__(self, master):
        self.master = master
        master.title("AI Text Summarizer & Grammar Checker")
        master.geometry("900x700")

        # Menu
        menubar = tk.Menu(master)
        filemenu = tk.Menu(menubar, tearoff=0)
        filemenu.add_command(label="Open...", command=self.open_file)
        filemenu.add_command(label="Save Output...", command=self.save_output)
        filemenu.add_separator()
        filemenu.add_command(label="Exit", command=master.quit)
        menubar.add_cascade(label="File", menu=filemenu)
        master.config(menu=menubar)

        # Source text
        self.input_label = tk.Label(master, text="Input Text")
        self.input_label.pack(anchor='w', padx=8, pady=(8,0))
        self.input_text = scrolledtext.ScrolledText(master, height=12, wrap=tk.WORD)
        self.input_text.pack(fill=tk.BOTH, expand=False, padx=8)

        # Controls frame
        controls = tk.Frame(master)
        controls.pack(fill=tk.X, padx=8, pady=6)

        tk.Label(controls, text="Summary length (max tokens):").pack(side=tk.LEFT)
        self.summary_length_var = tk.IntVar(value=100)
        tk.Spinbox(controls, from_=20, to=400, textvariable=self.summary_length_var, width=6).pack(side=tk.LEFT, padx=(6,12))

        self.summarize_btn = tk.Button(controls, text="Summarize", command=self.on_summarize)
        self.summarize_btn.pack(side=tk.LEFT)

        self.grammar_btn = tk.Button(controls, text="Check Grammar", command=self.on_grammar)
        self.grammar_btn.pack(side=tk.LEFT, padx=6)

        self.copy_input_btn = tk.Button(controls, text="Copy Input", command=self.copy_input)
        self.copy_input_btn.pack(side=tk.LEFT, padx=6)

        # Output notebook-like frames
        out_frame = tk.Frame(master)
        out_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0,8))

        # Summary pane
        summary_label = tk.Label(out_frame, text="Summary")
        summary_label.pack(anchor='w')
        self.summary_text = scrolledtext.ScrolledText(out_frame, height=8, wrap=tk.WORD, bg="#f6f8fa")
        self.summary_text.pack(fill=tk.BOTH, expand=False)
        summary_btns = tk.Frame(out_frame)
        summary_btns.pack(fill=tk.X, pady=(4,8))
        tk.Button(summary_btns, text="Copy Summary", command=self.copy_summary).pack(side=tk.LEFT)
        tk.Button(summary_btns, text="Use Summary as Input", command=self.use_summary_as_input).pack(side=tk.LEFT, padx=6)

        # Grammar results pane
        grammar_label = tk.Label(out_frame, text="Grammar Check (corrected text)")
        grammar_label.pack(anchor='w')
        self.grammar_text = scrolledtext.ScrolledText(out_frame, height=8, wrap=tk.WORD, bg="#fffaf0")
        self.grammar_text.pack(fill=tk.BOTH, expand=True)
        grammar_btns = tk.Frame(out_frame)
        grammar_btns.pack(fill=tk.X, pady=(4,0))
        tk.Button(grammar_btns, text="Copy Corrected", command=self.copy_corrected).pack(side=tk.LEFT)
        tk.Button(grammar_btns, text="Show Matches", command=self.show_matches).pack(side=tk.LEFT, padx=6)

        # Status bar
        self.status_var = tk.StringVar(value="Ready.")
        status_frame = tk.Frame(master)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        self.status_label = tk.Label(status_frame, textvariable=self.status_var, anchor='w')
        self.status_label.pack(fill=tk.X, padx=8, pady=4)

        # Poll status queue
        self.master.after(200, self.poll_status_queue)

    # ---------------------------
    # GUI actions
    # ---------------------------
    def open_file(self):
        path = filedialog.askopenfilename(filetypes=[("Text files","*.txt"), ("All files","*.*")])
        if not path:
            return
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read()
        self.input_text.delete("1.0", tk.END)
        self.input_text.insert(tk.END, txt)
        self.set_status(f"Loaded {os.path.basename(path)}")

    def save_output(self):
        out = self.summary_text.get("1.0", tk.END).strip()
        if not out:
            out = self.grammar_text.get("1.0", tk.END).strip()
        if not out:
            messagebox.showinfo("Nothing to save", "No summary or corrected text to save.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text", "*.txt")])
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            f.write(out)
        self.set_status(f"Saved output to {path}")

    def copy_input(self):
        txt = self.input_text.get("1.0", tk.END).strip()
        self.master.clipboard_clear()
        self.master.clipboard_append(txt)
        self.set_status("Input copied to clipboard.")

    def copy_summary(self):
        txt = self.summary_text.get("1.0", tk.END).strip()
        self.master.clipboard_clear()
        self.master.clipboard_append(txt)
        self.set_status("Summary copied to clipboard.")

    def copy_corrected(self):
        txt = self.grammar_text.get("1.0", tk.END).strip()
        self.master.clipboard_clear()
        self.master.clipboard_append(txt)
        self.set_status("Corrected text copied to clipboard.")

    def use_summary_as_input(self):
        s = self.summary_text.get("1.0", tk.END)
        self.input_text.delete(
            "1.0", tk.END)
        self.input_text.insert(tk.END, s)
        self.set_status("Summary moved to input.")

    def show_matches(self):
        # show grammar matches in a simple dialog
        text = self.input_text.get("1.0", tk.END)
        if not text.strip():
            messagebox.showinfo("No input", "No input text to check.")
            return
        # run grammar check synchronously (quick)
        corrected, matches = check_grammar(text)
        if not matches:
            messagebox.showinfo("No issues", "No grammar issues found.")
            return
        # build message with first N matches
        msg_lines = []
        for m in matches[:30]:
            msg_lines.append(f"- {m.ruleId}: {m.message} (at {m.offset}..{m.offset + m.errorLength})")
        msg = "\n".join(msg_lines)
        top = tk.Toplevel(self.master)
        top.title("Grammar Matches (first 30)")
        st = scrolledtext.ScrolledText(top, width=80, height=20)
        st.pack(fill=tk.BOTH, expand=True)
        st.insert(tk.END, msg)
        st.configure(state=tk.DISABLED)

    def set_status(self, txt):
        self.status_var.set(txt)

    # Worker wrappers (run heavy work in background threads)
    def on_summarize(self):
        txt = self.input_text.get("1.0", tk.END)
        if not txt.strip():
            messagebox.showinfo("No input", "Please paste or type text to summarize.")
            return
        max_len = int(self.summary_length_var.get())
        self.summarize_btn.config(state=tk.DISABLED)
        t = threading.Thread(target=self._summarize_worker, args=(txt, max_len), daemon=True)
        t.start()

    def _summarize_worker(self, text, max_length):
        try:
            self.set_status("Summarizing...")
            summary = summarize_text(text, max_length=max_length)
            self.summary_text.delete("1.0", tk.END)
            self.summary_text.insert(tk.END, summary)
            self.set_status("Summarization complete.")
        except Exception as e:
            self.set_status(f"Summarization failed: {e}")
        finally:
            self.summarize_btn.config(state=tk.NORMAL)

    def on_grammar(self):
        txt = self.input_text.get("1.0", tk.END)
        if not txt.strip():
            messagebox.showinfo("No input", "Please paste or type text to check.")
            return
        self.grammar_btn.config(state=tk.DISABLED)
        t = threading.Thread(target=self._grammar_worker, args=(txt,), daemon=True)
        t.start()

    def _grammar_worker(self, text):
        try:
            self.set_status("Checking grammar...")
            corrected, matches = check_grammar(text)
            self.grammar_text.delete("1.0", tk.END)
            self.grammar_text.insert(tk.END, corrected)
            self.set_status(f"Grammar check complete — {len(matches)} issues found.")
        except Exception as e:
            self.set_status(f"Grammar check failed: {e}")
        finally:
            self.grammar_btn.config(state=tk.NORMAL)

    def poll_status_queue(self):
        try:
            while True:
                msg = status_q.get_nowait()
                self.set_status(msg)
        except queue.Empty:
            pass
        self.master.after(200, self.poll_status_queue)

# ---------------------------
# Run
# ---------------------------
def main():
    root = tk.Tk()
    app = App(root)
    root.mainloop()

if __name__ == "__main__":
    main()
