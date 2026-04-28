# Gemini RAG System

This repository contains a Retrieval-Augmented Generation (RAG) implementation using Google's Gemini models and the LangChain framework. It allows users to perform semantic searches and ask questions against a collection of PDF documents via a Gradio web interface.

## Features

- **Language Model:** Gemini 1.5 Flash (via `ChatGoogleGenerativeAI`).
- **Embeddings:** Gemini Embedding 001.
- **Vector Database:** ChromaDB for persistent storage of document embeddings.
- **Retrieval Strategy:** Maximal Marginal Relevance (MMR) for balancing relevance and diversity in search results.
- **Interface:** User-friendly web UI built with Gradio.

## Project Structure

- `app_google_ai.py`: The main application script that initializes the RAG chain and launches the Gradio interface.
- `list.py`: A utility script to list available Google AI models and their supported methods.
- `requirements.txt`: List of Python dependencies required for the project.
- `/data`: Directory where source PDF documents (e.g., AST1, AST2) should be placed.
- `/db_google_ai`: Directory where the persistent ChromaDB collection is stored.

## Setup Instructions

1. **Environment Configuration:**
   Create a `.env` file in the root directory and add your Google API key:
   ```text
   GOOGLE_API_KEY=your_actual_api_key_here
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Application:**
   Ensure your PDF files are in the `data/` folder, then execute:
   ```bash
   python app_google_ai.py
   ```
