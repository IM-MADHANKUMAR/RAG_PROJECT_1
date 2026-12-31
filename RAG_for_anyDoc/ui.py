import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, ttk
from tkinter.scrolledtext import ScrolledText

from main import (
    create_chunks,
    generate_answer,
    get_chunk_vectors,
    read_document,
    retrieve,
)


# Create the window.
window = tk.Tk()
window.title("Ask My Documents")
window.geometry("760x540")
window.minsize(520, 380)

# Run Ollama in the background so the window stays responsive.
worker = ThreadPoolExecutor(max_workers=1)

chunks = []
chunk_vectors = []
busy = False


def show_text(text):
    output.config(state="normal")
    output.insert("end", text + "\n\n")
    output.see("end")
    output.config(state="disabled")


def set_busy(value):
    global busy
    busy = value

    file_button.config(state="disabled" if busy else "normal")

    if busy or not chunks:
        ask_button.config(state="disabled")
        question_box.config(state="disabled")
    else:
        ask_button.config(state="normal")
        question_box.config(state="normal")
        question_box.focus_set()


def check_result(future, on_success):
    # Check again shortly if the background task is still running.
    if not future.done():
        window.after(100, check_result, future, on_success)
        return

    try:
        result = future.result()
    except Exception as error:
        status.set("Something went wrong. See the message below.")
        show_text(f"Error: {error}")
    else:
        on_success(result)
    finally:
        set_busy(False)


def load_document(path):
    pages = read_document(path)
    new_chunks = create_chunks(path, pages)
    new_vectors = get_chunk_vectors(new_chunks)
    return new_chunks, new_vectors


def select_file():
    filename = filedialog.askopenfilename(
        parent=window,
        title="Choose a source document",
        filetypes=[
            ("Supported documents", "*.txt *.md *.pdf"),
            ("Text files", "*.txt"),
            ("Markdown files", "*.md"),
            ("PDF files", "*.pdf"),
        ],
    )

    if not filename:
        return

    path = Path(filename)
    status.set(f"Preparing {path.name}...")
    set_busy(True)

    def document_ready(result):
        global chunks, chunk_vectors
        chunks, chunk_vectors = result

        file_label.set(path.name)
        status.set(f"Ready. Loaded {len(chunks)} chunks.")

        output.config(state="normal")
        output.delete("1.0", "end")
        output.config(state="disabled")

    future = worker.submit(load_document, path)
    check_result(future, document_ready)


def answer_question(question):
    top_results = retrieve(question, chunks, chunk_vectors)

    passages = []
    for score, source, text in top_results:
        passages.append(f"{source} {text}")

    context = "\n\n".join(passages)
    return generate_answer(question, context)


def ask_question():
    if busy or not chunks:
        return

    question = question_box.get().strip()

    if not question:
        status.set("Please type a question.")
        return

    show_text(f"You: {question}")
    question_box.delete(0, "end")
    status.set("Searching the document and writing an answer...")
    set_busy(True)

    def answer_ready(answer):
        show_text(f"Assistant: {answer}")
        status.set("Ready for your next question.")

    future = worker.submit(answer_question, question)
    check_result(future, answer_ready)


# Arrange the controls inside the window.
frame = ttk.Frame(window, padding=18)
frame.pack(fill="both", expand=True)

ttk.Label(
    frame,
    text="Ask My Documents",
    font=("Segoe UI", 18, "bold"),
).pack(anchor="w", pady=(0, 14))

file_row = ttk.Frame(frame)
file_row.pack(fill="x")

file_button = ttk.Button(file_row, text="Choose file", command=select_file)
file_button.pack(side="left")

file_label = tk.StringVar(value="No file selected")
ttk.Label(file_row, textvariable=file_label).pack(side="left", padx=12)

status = tk.StringVar(value="Choose a document to get started.")
ttk.Label(frame, textvariable=status).pack(anchor="w", pady=10)

output = ScrolledText(
    frame,
    wrap="word",
    font=("Segoe UI", 11),
    padx=12,
    pady=12,
    state="disabled",
)
output.pack(fill="both", expand=True)

question_row = ttk.Frame(frame)
question_row.pack(fill="x", pady=(14, 0))

question_box = ttk.Entry(question_row, font=("Segoe UI", 11))
question_box.pack(side="left", fill="x", expand=True)
question_box.bind("<Return>", lambda event: ask_question())

ask_button = ttk.Button(question_row, text="Ask", command=ask_question)
ask_button.pack(side="left", padx=(10, 0))

set_busy(False)
window.mainloop()
worker.shutdown(wait=False, cancel_futures=True)