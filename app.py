# app.py - Final version compatible with Gradio 6.0+
# app.py - FINAL WORKING VERSION
import gradio as gr
from rag import run_rag_query

selected_text = ""

custom_js = """
() => {
    let selected = "";
    document.addEventListener('mouseup', () => {
        const text = window.getSelection().toString().trim();
        if (text && text.length > 10) {
            selected = text;
            gradioAPI.set_global('selected_text', text);

            const textbox = document.querySelector('textarea');
            if (textbox) {
                const current = textbox.value.trim().toLowerCase();
                if (current === '' || current === 'explain this') {
                    textbox.value = 'explain this';
                    textbox.dispatchEvent(new Event('input', { bubbles: true }));
                }
            }

            const toast = document.createElement('div');
            toast.innerText = '📝 Text captured! Ask "explain this"';
            toast.style.cssText = `
                position: fixed;
                top: 20px;
                right: 20px;
                background: #10b981;
                color: white;
                padding: 12px 20px;
                border-radius: 12px;
                font-size: 15px;
                z-index: 10000;
                box-shadow: 0 4px 20px rgba(0,0,0,0.2);
                animation: slideIn 0.4s ease-out;
            `;
            document.body.appendChild(toast);
            setTimeout(() => toast.remove(), 4000);
        }
    });

    const style = document.createElement('style');
    style.innerHTML = `
        @keyframes slideIn {
            from { transform: translateX(100%); opacity: 0; }
            to { transform: translateX(0); opacity: 1; }
        }
    `;
    document.head.appendChild(style);
}
"""

def chat(message, history):
    global selected_text
    response = run_rag_query(message, selected_text)
    selected_text = ""

    # Append user message in new dictionary format
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": ""})  # Placeholder for bot response

    partial = ""
    for char in response:
        partial += char
        history[-1]["content"] = partial
        yield history, ""

    yield history, ""

with gr.Blocks() as demo:
    gr.Markdown("# 🤖 Physical AI Book Assistant")
    gr.Markdown("""
    - Ask any question → I search the full book and answer.  
    - **Highlight text** → type **"explain this"** → I explain it using your selection.
    """)

    chatbot = gr.Chatbot(height=620, show_label=False)

    with gr.Row():
        msg = gr.Textbox(
            label="Your Question",
            placeholder="Type your question or 'explain this'",
            lines=3,
            scale=5
        )
        send_btn = gr.Button("Send 🚀", variant="primary", scale=1)

    with gr.Row():
        clear_btn = gr.Button("Clear Chat 🗑️", variant="secondary")

    msg.submit(chat, [msg, chatbot], [chatbot, msg])
    send_btn.click(chat, [msg, chatbot], [chatbot, msg])
    clear_btn.click(lambda: ([], ""), None, [chatbot, msg])

demo.queue()
demo.launch(
    server_name="0.0.0.0",
    server_port=8000,
    share=False,
    js=custom_js,
    theme=gr.themes.Soft(),
    css="""
        .gradio-container { max-width: 900px !important; margin: auto !important; }
        footer { display: none !important; }
    """
)