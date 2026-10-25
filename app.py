"""Gradio demo (milestone M9). Tabs: "Real desk" (photo -> corners -> twin -> tidy) and "Random desk".

Usage: python app.py
"""
import gradio as gr

with gr.Blocks(title="TidyBot-Gemma") as demo:
    gr.Markdown("# TidyBot-Gemma\nReal desk photo → digital twin → Gemma 4 tidies it. *(UI is a placeholder until M9.)*")
    with gr.Tab("Real desk"):
        gr.Markdown("TODO (M9): upload photo, click 4 corners, build twin, enter instruction, tidy.")
    with gr.Tab("Random desk"):
        gr.Markdown("TODO (M9): seed + slip probability, run episode, show points / log / GIF.")

if __name__ == "__main__":
    demo.launch()
