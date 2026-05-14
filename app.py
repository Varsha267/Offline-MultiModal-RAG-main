"""
Streamlit UI for Multimodal RAG System
"""
import streamlit as st
import logging
from pathlib import Path
import json
import base64
from datetime import datetime
from typing import List, Dict, Any
import time

from rag import RAGPipeline
from config import (
    OLLAMA_MODELS, DEFAULT_LLM,
    SUPPORTED_DOCUMENT_FORMATS, SUPPORTED_IMAGE_FORMATS, SUPPORTED_AUDIO_FORMATS,
    CHAT_HISTORY_DIR
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Multimodal RAG System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = None
if "processing_status" not in st.session_state:
    st.session_state.processing_status = None
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "response_times" not in st.session_state:
    st.session_state.response_times = []
if "selected_page" not in st.session_state:
    st.session_state.selected_page = "Dashboard"


def initialize_rag_pipeline(model_name: str = DEFAULT_LLM):
    """Initialize or reinitialize RAG pipeline"""
    try:
        if st.session_state.rag_pipeline is None:
            with st.spinner("Initializing RAG pipeline..."):
                st.session_state.rag_pipeline = RAGPipeline(llm_model=model_name)
        else:
            st.session_state.rag_pipeline.set_llm_model(model_name)
        return True
    except Exception as e:
        st.error(f"Error initializing RAG pipeline: {e}")
        logger.error(f"Error initializing RAG pipeline: {e}")
        return False


def save_chat_history():
    """Save current chat history to file"""
    try:
        if not st.session_state.chat_history:
            st.warning("No chat history to save")
            return False
        
        # Create chat history directory if it doesn't exist
        CHAT_HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        
        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"chat_{timestamp}.json"
        filepath = CHAT_HISTORY_DIR / filename
        
        # Save chat history
        chat_data = {
            "chat_id": st.session_state.current_chat_id or timestamp,
            "timestamp": timestamp,
            "model": st.session_state.rag_pipeline.llm.model_name if st.session_state.rag_pipeline else DEFAULT_LLM,
            "messages": st.session_state.chat_history
        }
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(chat_data, f, indent=2, ensure_ascii=False)
        
        st.success(f"Chat history saved to {filename}")
        logger.info(f"Chat history saved to {filepath}")
        return True
        
    except Exception as e:
        st.error(f"Error saving chat history: {e}")
        logger.error(f"Error saving chat history: {e}")
        return False


def load_chat_history(filepath: Path):
    """Load chat history from file"""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            chat_data = json.load(f)
        
        st.session_state.chat_history = chat_data.get("messages", [])
        st.session_state.current_chat_id = chat_data.get("chat_id")
        
        st.success(f"Chat history loaded from {filepath.name}")
        return True
        
    except Exception as e:
        st.error(f"Error loading chat history: {e}")
        logger.error(f"Error loading chat history: {e}")
        return False


def process_uploaded_file(uploaded_file, file_type: str):
    """Process an uploaded file"""
    try:
        # Save uploaded file temporarily
        temp_dir = Path("temp_uploads")
        temp_dir.mkdir(exist_ok=True)
        temp_path = temp_dir / uploaded_file.name
        
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Update processing status
        st.session_state.processing_status = {
            "file_name": uploaded_file.name,
            "status": "processing",
            "stage": "uploading"
        }
        
        # Ingest file
        result = st.session_state.rag_pipeline.ingest_file(str(temp_path), file_type)
        
        # Clean up temp file
        if temp_path.exists():
            temp_path.unlink()
        
        # Update status
        if result.get("success"):
            st.session_state.processing_status = {
                "file_name": uploaded_file.name,
                "status": "completed",
                "chunks_added": result.get("chunks_added", 0)
            }
            # Refresh indexed files
            st.session_state.indexed_files = st.session_state.rag_pipeline.get_indexed_files()
            return True
        else:
            st.session_state.processing_status = {
                "file_name": uploaded_file.name,
                "status": "error",
                "error": result.get("error", "Unknown error")
            }
            return False
            
    except Exception as e:
        st.session_state.processing_status = {
            "file_name": uploaded_file.name,
            "status": "error",
            "error": str(e)
        }
        logger.error(f"Error processing file: {e}")
        return False


def image_to_base64(image_path):
    """Return a base64 data URI for a local image, or empty string if missing."""
    try:
        path = Path(image_path)
        if not path.exists():
            return ""
        encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
        return f"data:image/png;base64,{encoded}"
    except Exception as e:
        logger.warning(f"Could not load dashboard image: {e}")
        return ""


def inject_dashboard_css():
    """Dashboard-only CSS; does not style Streamlit app/sidebar globally."""
    st.markdown(
        """
        <style>
        .dashboard-hero,
        .dashboard-card,
        .dashboard-panel,
        .dashboard-footer {
            background: linear-gradient(145deg, rgba(125,125,125,0.10), rgba(125,125,125,0.04));
            border: 1px solid rgba(125,125,125,0.18);
            border-radius: 18px;
            box-shadow: 0 14px 36px rgba(0,0,0,0.14);
            color: inherit;
        }
        .dashboard-hero {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 24px;
            min-height: 220px;
            padding: 30px 34px;
            overflow: hidden;
            background:
                linear-gradient(110deg, rgba(23,32,70,0.90), rgba(45,36,105,0.82), rgba(93,34,150,0.72)),
                radial-gradient(circle at 82% 35%, rgba(154,92,255,0.35), transparent 32%);
        }
        .dashboard-hero h1 {
            margin: 0;
            font-size: 2.65rem;
            line-height: 1.08;
            color: #f8fafc;
        }
        .dashboard-hero p {
            color: #eef2ff;
            font-size: 1.05rem;
            margin: 14px 0 20px;
        }
        .dashboard-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
        }
        .dashboard-badge {
            border-radius: 10px;
            padding: 8px 12px;
            color: #f8fafc;
            background: rgba(30,41,59,0.44);
            border: 1px solid rgba(191,219,254,0.45);
            font-weight: 700;
            font-size: 0.88rem;
        }
        .dashboard-robot {
            width: min(28vw, 300px);
            min-width: 180px;
            filter: drop-shadow(0 0 30px rgba(132,92,255,0.45));
        }
        .dashboard-card {
            min-height: 126px;
            padding: 18px;
        }
        .dashboard-metric-label {
            opacity: 0.78;
            font-size: 0.92rem;
        }
        .dashboard-metric-value {
            font-size: 1.45rem;
            font-weight: 800;
            margin-top: 6px;
        }
        .dashboard-metric-subtitle {
            opacity: 0.70;
            font-size: 0.82rem;
            margin-top: 6px;
        }
        .dashboard-panel {
            min-height: 300px;
            padding: 20px;
        }
        .dashboard-row {
            padding: 10px 0;
            border-top: 1px solid rgba(125,125,125,0.18);
        }
        .dashboard-green {
            color: #22c55e;
            font-weight: 800;
        }
        .dashboard-mini-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
            margin-bottom: 14px;
        }
        .dashboard-mini {
            background: rgba(125,125,125,0.08);
            border: 1px solid rgba(125,125,125,0.18);
            border-radius: 12px;
            padding: 10px;
            text-align: center;
        }
        .dashboard-mini span {
            display: block;
            opacity: 0.72;
            font-size: 0.78rem;
        }
        .dashboard-mini strong {
            color: #3b82f6;
            font-size: 1.15rem;
        }
        .dashboard-footer {
            margin-top: 12px;
            padding: 16px;
            text-align: center;
            font-weight: 750;
        }
        @media (max-width: 900px) {
            .dashboard-hero {
                flex-direction: column;
                align-items: flex-start;
            }
            .dashboard-hero h1 {
                font-size: 2.1rem;
            }
            .dashboard-mini-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        </style>
        """,
        unsafe_allow_html=True
    )


def dashboard_file_category(file_info):
    """Safely classify indexed files for dashboard metrics."""
    if isinstance(file_info, dict):
        raw = " ".join(str(file_info.get(key, "")).lower() for key in ["file_type", "source", "file_name", "modality"])
    else:
        raw = str(file_info).lower()

    if any(token in raw for token in ["mp3", "wav", "m4a", "flac", "ogg", "audio"]):
        return "audio"
    if any(token in raw for token in ["jpg", "jpeg", "png", "bmp", "gif", "tiff", "image"]):
        return "image"
    if any(token in raw for token in ["pdf", "docx", "txt", "document"]):
        return "document"
    return "unknown"


def render_metric_card(label, value, subtitle):
    st.markdown(
        f"""
        <div class="dashboard-card">
            <div class="dashboard-metric-label">{label}</div>
            <div class="dashboard-metric-value">{value}</div>
            <div class="dashboard-metric-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_dashboard_page(selected_model):
    """Render dashboard without changing the old Upload & Chat flow."""
    inject_dashboard_css()

    indexed_files = st.session_state.get("indexed_files", [])
    response_times = st.session_state.get("response_times", [])
    messages = st.session_state.get("chat_history", [])
    doc_count = sum(1 for item in indexed_files if dashboard_file_category(item) == "document")
    image_count = sum(1 for item in indexed_files if dashboard_file_category(item) == "image")
    audio_count = sum(1 for item in indexed_files if dashboard_file_category(item) == "audio")

    robot_src = image_to_base64(Path("assets") / "dashboard_robot.png")
    robot_html = f'<img class="dashboard-robot" src="{robot_src}" alt="Offline RAG robot">' if robot_src else ""

    st.markdown(
        f"""
        <div class="dashboard-hero">
            <div>
                <h1>Offline Multimodal<br>RAG Dashboard</h1>
                <p>Local AI assistant for documents, images, and audio.</p>
                <div class="dashboard-badges">
                    <span class="dashboard-badge">Fully Offline</span>
                    <span class="dashboard-badge">Local Storage</span>
                    <span class="dashboard-badge">Low-End Ready</span>
                    <span class="dashboard-badge">Ollama Powered</span>
                </div>
            </div>
            {robot_html}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")
    metric_cols = st.columns(4)
    metrics = [
        ("📁 Total Indexed Files", len(indexed_files), "All modalities"),
        ("📄 Documents", doc_count, "PDF, DOCX, TXT"),
        ("🖼️ Images", image_count, "JPG, PNG, etc."),
        ("🎵 Audio Files", audio_count, "MP3, WAV, etc."),
        ("🧠 Selected LLM Model", selected_model, "Ollama Local"),
        ("⚡ Performance Mode", "Default", "Balanced"),
        ("💬 Chat Messages", len(messages), "Current chat"),
        ("💾 Storage Mode", "Local", "On this device"),
    ]
    for index, metric in enumerate(metrics):
        with metric_cols[index % 4]:
            render_metric_card(*metric)
        if index == 3:
            st.write("")
            metric_cols = st.columns(4)

    st.write("")
    status_col, activity_col, analytics_col = st.columns([1.05, 1.35, 1.8])

    with status_col:
        st.markdown(
            """
            <div class="dashboard-panel">
                <h3>🟢 Offline System Status</h3>
                <div class="dashboard-row">LLM Engine<br><span class="dashboard-green">Ollama Local</span></div>
                <div class="dashboard-row">Vector Store<br><span class="dashboard-green">ChromaDB Local</span></div>
                <div class="dashboard-row">Internet Required<br><span class="dashboard-green">No</span></div>
                <div class="dashboard-row">Privacy<br><span class="dashboard-green">Files stay on device</span></div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with activity_col:
        activity_html = '<div class="dashboard-panel"><h3>🕘 Recent Activity</h3>'
        if indexed_files:
            for file_info in indexed_files[-3:][::-1]:
                file_name = file_info.get("file_name", "Unknown") if isinstance(file_info, dict) else str(file_info)
                category = dashboard_file_category(file_info)
                label = "Image File" if category == "image" else "Audio File" if category == "audio" else "Document"
                activity_html += f'<div class="dashboard-row"><b>{file_name}</b><br>{label} · Local</div>'
        else:
            activity_html += '<div class="dashboard-row">No recent activity yet.</div>'
        activity_html += "</div>"
        st.markdown(activity_html, unsafe_allow_html=True)

    with analytics_col:
        with st.container(border=True):
            st.markdown("### ⏱️ Response Time Analytics")
            times = [float(item.get("time", 0)) for item in response_times if isinstance(item, dict)]
            if not times:
                st.info("No response-time data yet. Ask a question to generate analytics.")
            else:
                last_time = times[-1]
                avg_time = round(sum(times) / len(times), 2)
                fastest = min(times)
                slowest = max(times)
                st.markdown(
                    f"""
                    <div class="dashboard-mini-grid">
                        <div class="dashboard-mini"><span>Last Response</span><strong>{last_time}s</strong></div>
                        <div class="dashboard-mini"><span>Average Time</span><strong>{avg_time}s</strong></div>
                        <div class="dashboard-mini"><span>Fastest</span><strong>{fastest}s</strong></div>
                        <div class="dashboard-mini"><span>Slowest</span><strong>{slowest}s</strong></div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                if len(times) == 1:
                    st.info("Ask at least 2 questions to view the response-time graph.")
                else:
                    recent_times = times[-20:]
                    chart_rows = [{"Query": f"Query {index + 1}", "Seconds": value} for index, value in enumerate(recent_times)]
                    st.line_chart(chart_rows, x="Query", y="Seconds", height=280)

    st.markdown(
        '<div class="dashboard-footer">100% Offline • Private • Secure • Built for Local AI</div>',
        unsafe_allow_html=True
    )


def get_citation_key(citation: Dict[str, Any]):
    """Build a stable display key so repeated chunks from one source show once."""
    file_name = citation.get("file_name", "Unknown")
    source = citation.get("source")
    modality = citation.get("modality", "text")
    if source:
        return f"{file_name}|{source}|{modality}"
    return f"{file_name}|{modality}"


def get_display_modality(citation: Dict[str, Any]):
    """Show audio transcript chunks clearly without changing backend metadata."""
    if citation.get("file_type") == "audio" and citation.get("modality") == "text":
        return "audio_transcript"
    return citation.get("modality", "text")


def deduplicate_citations(citations: List[Dict[str, Any]]):
    """Keep first citation per source/modality and count repeated chunks."""
    deduped = []
    seen = {}

    for citation in citations:
        key = get_citation_key(citation)
        if key in seen:
            seen[key]["_chunk_count"] += 1
            continue

        display_citation = citation.copy()
        display_citation["_chunk_count"] = 1
        seen[key] = display_citation
        deduped.append(display_citation)

    return deduped


def render_citation_rows(citations: List[Dict[str, Any]], show_images: bool = False):
    """Render deduplicated citations with sequential display numbering."""
    for display_number, citation in enumerate(deduplicate_citations(citations), 1):
        if show_images:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.write(f"**[{display_number}]** {citation.get('file_name', 'Unknown')}")
                st.caption(
                    f"Type: {citation.get('file_type', 'unknown')} | "
                    f"Modality: {get_display_modality(citation)}"
                )
                if citation.get("_chunk_count", 1) > 1:
                    st.caption("Multiple relevant chunks from this file were used.")

            with col2:
                if citation.get("image_path") and Path(citation["image_path"]).exists():
                    st.image(citation["image_path"], width=100)
        else:
            st.write(f"**[{display_number}]** {citation.get('file_name', 'Unknown')}")
            st.caption(
                f"Type: {citation.get('file_type', 'unknown')} | "
                f"Modality: {get_display_modality(citation)}"
            )
            if citation.get("_chunk_count", 1) > 1:
                st.caption("Multiple relevant chunks from this file were used.")


def main():
    """Main application"""
    
    
    with st.sidebar:
        st.title("⚙️ Settings")
        
        if st.button("📊 Dashboard", use_container_width=True):
            st.session_state.selected_page = "Dashboard"

        if st.button("💬 Upload & Chat", use_container_width=True):
            st.session_state.selected_page = "Upload & Chat"

        page = st.session_state.selected_page
        st.divider()

        # LLM Model Selection
        st.subheader("LLM Model")
        selected_model = st.selectbox(
            "Select LLM Model",
            options=list(OLLAMA_MODELS.keys()),
            index=list(OLLAMA_MODELS.keys()).index(DEFAULT_LLM) if DEFAULT_LLM in OLLAMA_MODELS else 0,
            help="Choose the language model for generating responses"
        )
        
        # Initialize RAG pipeline
        if st.button("Initialize/Update Pipeline", type="primary"):
            if initialize_rag_pipeline(selected_model):
                st.success("Pipeline initialized successfully!")
                st.session_state.indexed_files = st.session_state.rag_pipeline.get_indexed_files()
        
        st.divider()
        
        # File Management
        st.subheader("📁 File Management")
        
        if st.button("Refresh File List"):
            if st.session_state.rag_pipeline:
                st.session_state.indexed_files = st.session_state.rag_pipeline.get_indexed_files()
                st.rerun()
        
        # Show indexed files
        if st.session_state.indexed_files:
            st.write(f"**Indexed Files ({len(st.session_state.indexed_files)}):**")
            
            for file_info in st.session_state.indexed_files:
                with st.expander(f"📄 {file_info.get('file_name', 'Unknown')}"):
                    st.write(f"**Type:** {file_info.get('file_type', 'unknown')}")
                    st.write(f"**Size:** {file_info.get('size_mb', 0)} MB")
                    st.write(f"**Source:** {file_info.get('source', 'Unknown')}")
                    
                    if st.button(f"Delete {file_info.get('file_name')}", key=f"delete_{file_info.get('file_name')}"):
                        if st.session_state.rag_pipeline:
                            result = st.session_state.rag_pipeline.delete_file(file_info.get('source'))
                            if result.get("success"):
                                st.success(f"Deleted {result.get('vectors_deleted', 0)} vectors")
                                st.session_state.indexed_files = st.session_state.rag_pipeline.get_indexed_files()
                                st.rerun()
                            else:
                                st.error(f"Error: {result.get('error', 'Unknown error')}")
        else:
            st.info("No files indexed yet")
        
        st.divider()
        
        # Chat Management
        st.subheader("💬 Chat Management")
        
        if st.button("🆕 New Chat"):
            st.session_state.chat_history = []
            st.session_state.current_chat_id = None
            st.rerun()
        
        if st.button("💾 Save Chat"):
            save_chat_history()
        
        # Load chat history
        st.write("**Saved Chats:**")
        saved_chat_files = sorted(CHAT_HISTORY_DIR.glob("*.json"), reverse=True) if CHAT_HISTORY_DIR.exists() else []
        if saved_chat_files:
            for chat_file in saved_chat_files:
                display_name = chat_file.name
                if len(display_name) > 24:
                    display_name = f"{display_name[:21]}..."

                col1, col2 = st.columns([0.84, 0.16], gap="small")
                with col1:
                    chat_label = f"📄 {display_name}"
                    if st.button(chat_label, key=f"load_chat_{chat_file.stem}", use_container_width=True):
                        load_chat_history(chat_file)
                        logger.info(f"Loaded chat history: {chat_file.name}")
                        st.rerun()
                with col2:
                    if st.button("🗑️", key=f"select_delete_chat_{chat_file.stem}", use_container_width=True):
                        st.session_state.chat_to_delete = str(chat_file)
                        st.rerun()

            chat_to_delete = st.session_state.get("chat_to_delete")
            if chat_to_delete:
                delete_path = Path(chat_to_delete)
                if delete_path.exists():
                    confirm_name = delete_path.name
                    if len(confirm_name) > 24:
                        confirm_name = f"{confirm_name[:21]}..."

                    st.warning(f"Delete {confirm_name}?")
                    cancel_col, confirm_col = st.columns([0.45, 0.55])
                    with cancel_col:
                        if st.button("Cancel", key="cancel_delete_chat", use_container_width=True):
                            st.session_state.chat_to_delete = None
                            st.rerun()
                    with confirm_col:
                        if st.button("Confirm Delete", key="confirm_delete_chat", use_container_width=True):
                            try:
                                deleted_name = delete_path.name
                                delete_path.unlink()
                                logger.info(f"Deleted chat history: {deleted_name}")
                                if (
                                    st.session_state.current_chat_id
                                    and deleted_name.startswith(f"chat_{st.session_state.current_chat_id}")
                                ):
                                    st.session_state.chat_history = []
                                    st.session_state.current_chat_id = None
                                st.session_state.chat_to_delete = None
                                st.success(f"Deleted {deleted_name}")
                                st.rerun()
                            except Exception as e:
                                logger.error(f"Error deleting chat history {delete_path.name}: {e}")
                                st.error(f"Error deleting {delete_path.name}: {e}")
                else:
                    st.session_state.chat_to_delete = None
        else:
            st.info("No saved chats found")

        chat_files = []
        if chat_files:
            for chat_file in chat_files:
                load_key = f"load_chat_{chat_file.stem}"
                delete_confirm_key = f"confirm_delete_chat_{chat_file.stem}"
                delete_key = f"delete_chat_{chat_file.stem}"

                if st.button(f"📄 {chat_file.name}", key=load_key):
                    load_chat_history(chat_file)
                    logger.info(f"Loaded chat history: {chat_file.name}")
                    st.rerun()

                confirm_delete = st.checkbox(
                    f"Confirm delete {chat_file.name}",
                    key=delete_confirm_key
                )
                if st.button(f"Delete {chat_file.name}", key=delete_key, disabled=not confirm_delete):
                    try:
                        chat_file.unlink()
                        logger.info(f"Deleted chat history: {chat_file.name}")
                        st.success(f"Deleted {chat_file.name}")
                        st.rerun()
                    except Exception as e:
                        logger.error(f"Error deleting chat history {chat_file.name}: {e}")
                        st.error(f"Error deleting {chat_file.name}: {e}")
        else:
            pass

    if page == "Dashboard":
        render_dashboard_page(selected_model)
        return
    
    # Main content area
    st.title("🤖 Multimodal RAG System")
    st.markdown("**Offline Retrieval-Augmented Generation with Multimodal Support**")
    
    # Check if pipeline is initialized
    if st.session_state.rag_pipeline is None:
        st.warning("⚠️ Please initialize the RAG pipeline from the sidebar first!")
        st.info("Click 'Initialize/Update Pipeline' in the sidebar to get started.")
        return
    
    # File Upload Section
    st.header("📤 Upload Files")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("📄 Documents")
        doc_files = st.file_uploader(
            "Upload PDF or DOCX files",
            type=["pdf", "docx"],
            accept_multiple_files=True,
            key="doc_uploader"
        )
    
    with col2:
        st.subheader("🖼️ Images")
        image_files = st.file_uploader(
            "Upload image files",
            type=["jpg", "jpeg", "png", "bmp", "gif", "tiff"],
            accept_multiple_files=True,
            key="image_uploader"
        )
    
    with col3:
        st.subheader("🎤 Audio")
        audio_files = st.file_uploader(
            "Upload audio files",
            type=["mp3", "wav", "m4a", "flac", "ogg"],
            accept_multiple_files=True,
            key="audio_uploader"
        )
    
    
    if doc_files or image_files or audio_files:
        if st.button("🚀 Process All Files", type="primary"):
            all_files = []
            
            for file in (doc_files or []):
                file_ext = Path(file.name).suffix.lower()
                if file_ext == ".pdf":
                    all_files.append(("pdf", file))
                elif file_ext == ".docx":
                    all_files.append(("docx", file))
            
            for file in (image_files or []):
                all_files.append(("image", file))
            
            for file in (audio_files or []):
                all_files.append(("audio", file))
            
            # Process files with progress
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i, (file_type, file) in enumerate(all_files):
                status_text.text(f"Processing {file.name} ({i+1}/{len(all_files)})...")
                process_uploaded_file(file, file_type)
                progress_bar.progress((i + 1) / len(all_files))
            
            status_text.text("✅ All files processed!")
            time.sleep(1)
            progress_bar.empty()
            status_text.empty()
            st.rerun()
    
    # Processing Status
    if st.session_state.processing_status:
        status = st.session_state.processing_status
        if status["status"] == "processing":
            st.info(f"⏳ Processing: {status['file_name']} - {status.get('stage', 'processing')}")
        elif status["status"] == "completed":
            st.success(f"✅ Completed: {status['file_name']} - {status.get('chunks_added', 0)} chunks added")
        elif status["status"] == "error":
            st.error(f"❌ Error processing {status['file_name']}: {status.get('error', 'Unknown error')}")
    
    st.divider()
   
    st.header("💬 Chat Interface")
    
    # Display chat history
    chat_container = st.container()
    with chat_container:
        for message in st.session_state.chat_history:
            if message["role"] == "user":
                with st.chat_message("user"):
                    st.write(message["content"])
            else:
                with st.chat_message("assistant"):
                    st.write(message["content"])

                    answer_source = message.get("answer_source")
                    if answer_source == "documents":
                        st.markdown("📚 **Answer Source: Uploaded Documents**")
                    elif answer_source == "general":
                        st.markdown("🤖 **Answer Source: General Offline Model**")
                        st.info("No citations available because this answer was generated from the local offline model.")
                    
                    # Display citations if available
                    if answer_source == "documents" and "citations" in message and message["citations"]:
                        with st.expander("📚 Citations"):
                            render_citation_rows(message["citations"])
    
    
    user_query = st.chat_input("Ask a question about your documents...")
    
    if user_query:
       
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_query,
            "timestamp": datetime.now().isoformat()
        })
        
       
        with st.chat_message("user"):
            st.write(user_query)
        
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    
                    start_time = time.time()
                    result = st.session_state.rag_pipeline.query(user_query)
                    response_time = round(time.time() - start_time, 2)
                    
                    
                    response_text = result["response"]
                    st.write(response_text)

                    answer_source = result.get("answer_source", "documents")
                    if answer_source == "documents":
                        st.markdown("📚 **Answer Source: Uploaded Documents**")
                    elif answer_source == "general":
                        st.markdown("🤖 **Answer Source: General Offline Model**")
                        st.info("No citations available because this answer was generated from the local offline model.")
                    
                    
                    if answer_source == "documents" and result.get("citations"):
                        with st.expander("📚 Sources & Citations"):
                            render_citation_rows(result["citations"], show_images=True)
                    
                    
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response_text,
                        "citations": result.get("citations", []),
                        "answer_source": answer_source,
                        "timestamp": datetime.now().isoformat()
                    })

                    st.session_state.response_times.append({
                        "query": user_query,
                        "time": response_time,
                        "model": selected_model,
                        "answer_source": answer_source
                    })
                    st.session_state.response_times = st.session_state.response_times[-20:]
                    
                except Exception as e:
                    error_msg = f"Error generating response: {e}"
                    st.error(error_msg)
                    logger.error(error_msg)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": error_msg,
                        "error": True,
                        "timestamp": datetime.now().isoformat()
                    })


if __name__ == "__main__":
    main()
